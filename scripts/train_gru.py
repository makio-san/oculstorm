"""Train the small GRU and compare it with persistence and the XGBoost baseline.

Usage: python scripts/train_gru.py [--horizon H] [--storm-weight K] [--ring-current] [--driver-memory]
       [--sw-noise-aug LEVEL] [--sw-noise-copies K] [--sw-noise-seed S]
       [--gap-aug K] [--gap-aug-rate R] [--gap-aug-seed S]
       [--validation-only] [--backtest-shift S] [--fixed-epochs N [--lr-drops E ...]] [--seeds S ...]
       [--validation-only --dst-newest-flag 1 [--fine-tune] [--val-predictions PATH]]
       [--loss {huber3,mse,huber10}] [--validation-only --prune-frac auto|F] [--validation-only --dense-weight ALPHA]
Writes: models/gru_dst_{H}h{_swK}{_rc}{_mem}_seed*.pt, models/gru_channels{_rc}{_mem}.json,
reports/gru_baseline{_Hh}{_swK}{_rc}{_mem}.json, reports/gru_test_predictions{_Hh}{_swK}{_rc}{_mem}.parquet
(the 1 hour reports keep their names without the suffix; _swK only when K is not 1;
--ring-current adds the Dst* and Burton step channels and the tag _rc to every file name;
_mem only with --driver-memory, which adds decaying means of VBs and Newell;
--sw-noise-aug LEVEL (off at 0, the default) adds K real-time like perturbed copies of the
training years, see oculstorm/augment.py, and the tag _swnLEVEL after the other tags;
--gap-aug K (off at 0, the default) adds K copies of the training years with IMF and plasma
spans blanked like the real-time feed (oculstorm.augment.gap_copies, issue 46) and the tag
_gapK (_gapK_rR when the rate R is not 1) last;
scaling statistics, validation and test stay those of the clean table;
--validation-only, --backtest-shift S and --fixed-epochs N [--lr-drops E ...] write nothing and
never read the test years: the refit backtest of issue 44 fits up to S years before validation
and early stops on those S years, or trains all train years N epochs with a replayed schedule;
--dst-newest-flag 1 (experiment, issue 156, validation only, off at 0) adds a flag channel and
trains on mixed batches: half clean, half with the issue 30 quick-look error on the newest Dst
hour and the flag set on that timestep; --fine-tune starts from the production seeds instead;
--val-predictions writes the clean and issue 30 copy validation forecasts of every seed;
--loss (experiment, issue 172) trains the change model on plain squared error (mse) or Huber
delta 10 (huber10) in place of Huber delta 3 (huber3, the default) and adds the tag _mse or
_hub10 to every file name;
--prune-frac auto|F (experiment, issue 177, validation only, off by default) prunes the train
hours with PARIS representer theorem deletion effects against the storm hours of 2013 to 2016
(oculstorm/pruning.py) and trains the seeds from scratch on the kept hours;
--dense-weight ALPHA (experiment, issue 177, validation only, off at 0) weights the train hours
by DenseWeight on the target change)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oculstorm.augment import gap_copies, newest_hour_error, train_copies  # noqa: E402
from oculstorm.data import TEST_START, VAL_START, backtest_split, backtest_start, load_hourly, split  # noqa: E402
from oculstorm.features import HORIZON, HORIZONS, MEMORY_TAUS, suffix, weight_tag  # noqa: E402
from oculstorm.gru import DstGRU  # noqa: E402
from oculstorm.metrics import evaluate, rmse, storm_weights  # noqa: E402
from oculstorm.pruning import MAX_FRAC, dense_weights, kept_share_by_bin, paris_prune, penultimate_features, pruning_set  # noqa: E402
from oculstorm.sequences import WINDOW, build_windows, channel_stats, concat_windows  # noqa: E402

SEEDS = [0, 1, 2]
HIDDEN = 64
BATCH = 512
LR = 2e-3
MAX_EPOCHS = 40
PATIENCE = 6
FINE_TUNE_EPOCHS = 3  # variant F of issue 156: epochs from the production weights at LR / 10
FLAG_TRAIN_SEED = 0  # seed of the newest hour error drawn over the training hours (issue 156)
FLAG_VALIDATION_SEED = 12345  # the issue 30 validation copy of scripts/compare_models.py
# Loss of the change model on the scaled change (issue 172); huber3 is production.
LOSSES = {"huber3": ("", 3.0), "mse": ("_mse", None), "huber10": ("_hub10", 10.0)}


def loss_function(name: str = "huber3") -> nn.Module:
    """Per row loss on the scaled change: Huber with the delta of LOSSES, or squared error."""
    delta = LOSSES[name][1]
    if delta is None:
        return nn.MSELoss(reduction="none")
    return nn.HuberLoss(delta=delta, reduction="none")


def loss_tag(name: str = "huber3") -> str:
    """File name tag of a loss, empty for production."""
    return LOSSES[name][0]


def batch_inputs(windows: np.ndarray, rows: np.ndarray, flag: bool = False, newest_shift: np.ndarray | None = None) -> torch.Tensor:
    """Windows of `rows` as a tensor; with `flag` one more channel, 0 everywhere (issue 156).

    With `newest_shift` (scaled Dst units, one per row) the Dst channel of the newest timestep
    is moved by it and the flag of that timestep is set to 1: the input a forecast sees when its
    newest quick-look hour is not settled. Older timesteps stay clean. `windows` is never changed.
    """
    x = windows[rows]  # fancy indexing copies, so the shared sliding window view stays clean
    if flag:
        x = np.concatenate([x, np.zeros(x.shape[:2] + (1,), dtype=x.dtype)], axis=2)
        if newest_shift is not None:
            x[:, -1, 0] += newest_shift.astype(x.dtype)
            x[:, -1, -1] = 1.0
    elif newest_shift is not None:
        raise ValueError("newest_shift needs the flag channel")
    return torch.from_numpy(np.ascontiguousarray(x))


def predict(model: nn.Module, windows: np.ndarray, rows: np.ndarray, flag: bool = False, newest_shift: np.ndarray | None = None) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), 4096):
            shift = None if newest_shift is None else newest_shift[start : start + 4096]
            out.append(model(batch_inputs(windows, rows[start : start + 4096], flag, shift)).numpy())
    return np.concatenate(out)


def widen_state(state: dict) -> dict:
    """Production GRU weights with a zero input weight column for the flag channel (variant F, issue 156).

    The flag enters only through gru.weight_ih_l0, so with the flag 0 the widened model gives
    exactly the production forecast.
    """
    out = {k: v.clone() for k, v in state.items()}
    w = out["gru.weight_ih_l0"]
    out["gru.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], 1, dtype=w.dtype)], dim=1)
    return out


def train_one(
    seed: int, windows: np.ndarray, parts: dict[str, pd.DataFrame], scale: float, peak: float = 1.0,
    fixed_epochs: int | None = None, lr_drops: tuple[int, ...] = (),
    newest_error: np.ndarray | None = None, init_state: dict | None = None, lr: float = LR,
    loss: str = "huber3", sample_weight: np.ndarray | None = None,
) -> tuple[nn.Module, dict]:
    """Train one seed with early stopping on validation RMSE. Targets are delta / scale.

    With `peak` > 1 storm hours weigh more, in the loss and in the validation RMSE used for
    early stopping alike. The result records the best epoch and `lr_drops`, the epochs after
    which ReduceLROnPlateau halved the learning rate.
    With `fixed_epochs` N (issue 44) the model trains exactly N epochs without looking at
    parts["val"] (which may be absent), halves the learning rate after each epoch in `lr_drops`
    (the schedule replayed from an early stopped run) and keeps the last state.
    With `newest_error` (issue 156; scaled Dst units, one per train row) the model gets a flag
    channel and every batch is, with probability one half, shifted on its newest Dst hour by the
    row's error with the flag set; targets and validation stay clean (flag 0). `init_state`
    starts from given weights, `lr` sets the learning rate. `loss` names the training loss of
    LOSSES (issue 172); early stopping stays on validation RMSE whatever the loss.
    `sample_weight` (issue 177, one per train row) multiplies the loss weights of the train
    rows; early stopping does not see it.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    flag = newest_error is not None
    model = DstGRU(windows.shape[2] + flag, HIDDEN)
    if init_state is not None:
        model.load_state_dict(init_state)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=2)
    loss_fn = loss_function(loss)  # default Huber delta 3, robust to the rare, very large storm-time jumps

    tr = parts["train"]
    tr_rows = tr["row"].to_numpy()
    tr_target = ((tr["dst_target"] - tr["dst_lag0"]) / scale).to_numpy("float32")
    tr_weight = storm_weights(tr["dst_target"], peak).astype("float32")
    if sample_weight is not None:
        tr_weight = tr_weight * np.asarray(sample_weight, dtype="float32")

    best, best_state, bad, history, best_epoch, drops = np.inf, None, 0, [], 0, []
    for epoch in range(1, (fixed_epochs or MAX_EPOCHS) + 1):
        model.train()
        order = rng.permutation(len(tr_rows))
        for start in range(0, len(order), BATCH):
            idx = order[start : start + BATCH]
            shift = newest_error[idx] if flag and rng.random() < 0.5 else None
            x = batch_inputs(windows, tr_rows[idx], flag, shift)
            w = torch.from_numpy(tr_weight[idx])
            loss = (loss_fn(model(x), torch.from_numpy(tr_target[idx])) * w).sum() / w.sum()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        if fixed_epochs:
            if epoch in lr_drops:
                for group in optimiser.param_groups:
                    group["lr"] *= 0.5
            continue
        va = parts["val"]
        va_weight = storm_weights(va["dst_target"], peak)
        val_error = (va["dst_target"] - va["dst_lag0"]).to_numpy() - predict(model, windows, va["row"].to_numpy(), flag) * scale
        val_rmse = float(np.sqrt(np.average(val_error**2, weights=va_weight)))
        lr = optimiser.param_groups[0]["lr"]
        scheduler.step(val_rmse)
        if optimiser.param_groups[0]["lr"] < lr:
            drops.append(epoch)
        history.append(round(val_rmse, 4))
        if val_rmse < best - 1e-4:
            best, bad, best_epoch = val_rmse, 0, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if fixed_epochs:
        return model, {"seed": seed, "epochs": epoch, "lr_drops": [e for e in lr_drops if e < epoch]}
    model.load_state_dict(best_state)
    return model, {"seed": seed, "epochs": epoch, "best_epoch": best_epoch, "lr_drops": drops,
                   "best_val_rmse": round(best, 4), "val_rmse_history": history}


def add_train_copies(
    windows: np.ndarray, meta: pd.DataFrame, copies: list[pd.DataFrame], stats: dict, horizon: int = HORIZON,
    ring_current: bool = False, memory: tuple[float, ...] = (),
) -> tuple[np.ndarray, dict[str, pd.DataFrame]]:
    """Return the joined windows and the train / val / test parts, with `copies` added to train only.

    `copies` are perturbed tables of the training years (oculstorm.augment.train_copies or
    gap_copies). They are scaled with the clean training statistics `stats`, like live data
    would be. Validation and test rows come from the clean table alone. Without copies nothing
    changes.
    """
    pieces = [(windows, meta)]
    for copy in copies:
        copy_windows, copy_meta = build_windows(copy, stats, horizon=horizon, ring_current=ring_current, memory=memory)
        pieces.append((copy_windows, split(copy_meta)[0]))  # training hours only, whatever the table holds
    if copies:
        windows, meta = concat_windows(pieces)
    return windows, dict(zip(["train", "val", "test"], split(meta)))


def backtest_parts(
    df: pd.DataFrame, horizon: int = HORIZON, shift: int = 0, ring_current: bool = False, memory: tuple[float, ...] = (),
) -> tuple[np.ndarray, dict[str, pd.DataFrame]]:
    """Windows and parts of a validation only run: train, val (early stopping) and score.

    The table is cut at TEST_START, whose Dst is only the target of the last validation hour,
    so no test year is read. Without `shift` train is the train years, val and score are the
    validation years, as in production. With `shift` S (issue 44) the fit ends S years before
    VAL_START, val is those S years, score is the validation years, and the scaling statistics
    come from the fit years alone.
    """
    df = df[df.index <= pd.Timestamp(TEST_START)]
    end = backtest_start(shift) if shift else VAL_START
    stats = channel_stats(df, ring_current, memory, end=end)
    windows, meta = build_windows(df, stats, horizon=horizon, ring_current=ring_current, memory=memory)
    if shift:
        train, val, score = backtest_split(meta, shift)
    else:
        train, val, _ = split(meta)
        score = val
    return windows, {"train": train, "val": val, "score": score}


def prune_train(
    windows: np.ndarray, parts: dict[str, pd.DataFrame], scale: float, peak: float = 1.0,
    frac: float | None = None, loss: str = "huber3",
) -> tuple[pd.DataFrame, dict]:
    """PARIS pruning of the train hours (issue 177); returns the kept train rows and a summary.

    The pruning set (storm hours of 2013 to 2016, oculstorm.pruning.pruning_set) is held out:
    a seed 0 GRU is fitted without it (same early stopping as production), its penultimate
    features of the other train hours feed the closed form ridge deletion effects, and the
    candidates are pruned in steps (`frac` None = auto). The kept train rows are the kept
    candidates plus the pruning set, which is never removed. Validation hours only early stop.
    """
    tr = parts["train"]
    held = pruning_set(tr)
    cand = tr[~held]
    model, info = train_one(0, windows, {**parts, "train": cand}, scale, peak, loss=loss)
    change = lambda frame: ((frame["dst_target"] - frame["dst_lag0"]) / scale).to_numpy("float64")  # noqa: E731
    phi = penultimate_features(model, windows, cand["row"].to_numpy())
    q = penultimate_features(model, windows, tr[held]["row"].to_numpy())
    result = paris_prune(phi, change(cand), q, change(tr[held]), frac)
    kept = pd.concat([cand[result["keep"]], tr[held]]).sort_index()
    summary = {
        "feature_model": {k: v for k, v in info.items() if k != "val_rmse_history"},
        "n_candidates": int(len(cand)), "n_pruning_set": int(held.sum()),
        "removed_frac": result["removed_frac"], "kept_train_hours": int(len(kept)),
        "kept_share_by_dst_bin": kept_share_by_bin(cand["dst_target"].to_numpy(), result["keep"]),
        "path": result["path"],
    }
    return kept, summary


def validation_run(args: argparse.Namespace, df: pd.DataFrame) -> list[np.ndarray]:
    """Train the seeds without writing anything and print validation scores; never sees the test years."""
    h, peak = args.horizon, args.storm_weight
    memory = MEMORY_TAUS if args.driver_memory else ()
    windows, parts = backtest_parts(df, h, args.backtest_shift, args.ring_current, memory)
    scale = float((parts["train"]["dst_target"] - parts["train"]["dst_lag0"]).std())
    sc = parts["score"]
    sc_rows, sc_lag0 = sc["row"].to_numpy(), sc["dst_lag0"].to_numpy()
    print(f"validation only: fit {parts['train'].index.min():%Y-%m-%d} .. {parts['train'].index.max():%Y-%m-%d}, "
          + ("no early stopping" if args.fixed_epochs else f"early stopping {parts['val'].index.min():%Y-%m-%d} .. {parts['val'].index.max():%Y-%m-%d}")
          + f", scored {sc.index.min():%Y-%m-%d} .. {sc.index.max():%Y-%m-%d}")
    flag = bool(args.dst_newest_flag)
    train_error = copy_error = copy_shift = None
    if flag:
        train_error, copy_error, copy_shift = newest_flag_errors(df, parts, memory)
    weight = None
    if args.prune_frac is not None:
        frac = None if args.prune_frac == "auto" else float(args.prune_frac)
        kept, summary = prune_train(windows, parts, scale, peak, frac, args.loss)
        print(f"PARIS pruning: removed {summary['removed_frac']:.0%} of {summary['n_candidates']:,} candidate hours, "
              f"{summary['n_pruning_set']:,} pruning set hours kept, {summary['kept_train_hours']:,} train hours")
        print({k: v for k, v in summary.items() if k != "path"})
        parts = {**parts, "train": kept}
    if args.dense_weight:
        weight = dense_weights(((parts["train"]["dst_target"] - parts["train"]["dst_lag0"]) / scale).to_numpy(), args.dense_weight)
    preds, copy_preds, saved = [], [], {}
    for seed in args.seeds:
        started = time.time()
        init, lr, epochs, seed_scale = None, LR, args.fixed_epochs or None, scale
        if args.fine_tune:
            checkpoint = torch.load(ROOT / "models" / f"gru_dst_{h}h_seed{seed}.pt", weights_only=True)
            init, lr, epochs, seed_scale = widen_state(checkpoint["state_dict"]), LR / 10, FINE_TUNE_EPOCHS, checkpoint["scale"]
        model, info = train_one(seed, windows, parts, seed_scale, peak, epochs, tuple(args.lr_drops),
                                newest_error=train_error,
                                init_state=init, lr=lr, loss=args.loss, sample_weight=weight)
        preds.append(sc_lag0 + predict(model, windows, sc_rows, flag) * seed_scale)
        saved[f"seed{seed} clean"] = preds[-1]
        if flag:
            copy_preds.append(sc_lag0 + copy_error + predict(model, windows, sc_rows, flag, copy_shift) * seed_scale)
            saved[f"seed{seed} copy"] = copy_preds[-1]
        info["seconds"] = round(time.time() - started)
        print({k: v for k, v in info.items() if k != "val_rmse_history"})
    scores = evaluate(sc["dst_target"], {"persistence": sc_lag0, f"gru (mean of {len(preds)} seeds)": np.mean(preds, axis=0)})
    print("\nValidation:")
    print(scores.round(4).to_string(index=False))
    if flag:
        copy_scores = evaluate(sc["dst_target"], {"persistence": sc_lag0 + copy_error, f"gru (mean of {len(preds)} seeds)": np.mean(copy_preds, axis=0)})
        print("\nValidation, issue 30 copy (newest hour unsettled, flag 1):")
        print(copy_scores.round(4).to_string(index=False))
    if args.val_predictions:
        frame = pd.DataFrame({"observed": sc["dst_target"], "dst_lag0": sc_lag0, **saved}, index=sc.index)
        if flag:
            frame["newest_error"] = copy_error
        args.val_predictions.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(args.val_predictions)
    return preds


def newest_flag_errors(df: pd.DataFrame, parts: dict[str, pd.DataFrame], memory: tuple[float, ...] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Newest hour errors of issue 156: train rows (scaled), scored rows in nT and scaled.

    The train error is the issue 30 AR(1) draw (seed FLAG_TRAIN_SEED) over the hourly grid of the
    fit years only; the scored error is the issue 30 validation copy (seed FLAG_VALIDATION_SEED)
    over the hours of 2017 to 2020, as in compare_models.py --anchor-correct. Both are divided
    by the standard deviation of the Dst channel, the training scaling.
    """
    end = parts["train"].index.max() + pd.Timedelta(hours=1)
    std = channel_stats(df, memory=memory, end=end)["std"]["dst"]
    fit_hours = pd.date_range(df.index.min(), end, freq="h", inclusive="left")
    train = newest_hour_error(fit_hours, FLAG_TRAIN_SEED).reindex(parts["train"].index).to_numpy()
    val_hours = pd.date_range(VAL_START, TEST_START, freq="h", inclusive="left")
    copy = newest_hour_error(val_hours, FLAG_VALIDATION_SEED).reindex(parts["score"].index).to_numpy()
    return (train / std).astype("float32"), copy, (copy / std).astype("float32")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizon", type=int, default=HORIZON, choices=HORIZONS, help="hours ahead")
    parser.add_argument("--storm-weight", type=float, default=1.0, help="loss weight at Dst <= -100 nT relative to quiet time")
    parser.add_argument("--ring-current", action="store_true", help="add the O'Brien and McPherron (2000) Dst* and Burton step channels")
    parser.add_argument("--driver-memory", action="store_true",
                        help=f"add decaying means of VBs and Newell with time constants {MEMORY_TAUS} h as channels")
    parser.add_argument("--sw-noise-aug", type=float, default=0.0, metavar="LEVEL",
                        help="add real-time like perturbed copies of the training years; 1 is the recipe of issue 24, 0 (default) is off")
    parser.add_argument("--sw-noise-copies", type=int, default=1, help="perturbed copies of the training years added with --sw-noise-aug")
    parser.add_argument("--sw-noise-seed", type=int, default=0, help="seed of the first perturbed copy")
    parser.add_argument("--gap-aug", type=int, default=0, metavar="K",
                        help="add K copies of the training years with real-time like IMF and plasma gaps (issue 46); 0 (default) is off")
    parser.add_argument("--gap-aug-rate", type=float, default=1.0, metavar="R",
                        help="gap rate of the copies: 1 is the measured real-time rate of issue 31, 0.5 half of it")
    parser.add_argument("--gap-aug-seed", type=int, default=0, metavar="S", help="seed of the first gap copy")
    parser.add_argument("--validation-only", action="store_true", help="print validation scores only, write nothing, never read the test years")
    parser.add_argument("--backtest-shift", type=int, default=0, metavar="S",
                        help="fit up to S years before validation and early stop on those S years (0 = off); implies --validation-only")
    parser.add_argument("--fixed-epochs", type=int, default=0, metavar="N",
                        help="train all train years exactly N epochs, no early stopping (0 = off); implies --validation-only")
    parser.add_argument("--lr-drops", type=int, nargs="*", default=[], metavar="E",
                        help="with --fixed-epochs: halve the learning rate after these epochs")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="seeds of a validation only run")
    parser.add_argument("--dst-newest-flag", type=int, default=0, choices=[0, 1],
                        help="experiment, issue 156, with --validation-only: flag channel and half the batches with an unsettled newest Dst hour; 0 (default) is off")
    parser.add_argument("--fine-tune", action="store_true",
                        help=f"with --dst-newest-flag 1: start from the production seeds, flag weights 0, {FINE_TUNE_EPOCHS} epochs at LR / 10 (variant F)")
    parser.add_argument("--loss", choices=list(LOSSES), default="huber3",
                        help="experiment, issue 172: loss of the change model, huber3 (default, Huber delta 3), mse or huber10")
    parser.add_argument("--prune-frac", metavar="auto|F",
                        help="experiment, issue 177, with --validation-only: PARIS pruning of the train hours, auto or a removed fraction; off by default")
    parser.add_argument("--dense-weight", type=float, default=0.0, metavar="ALPHA",
                        help="experiment, issue 177, with --validation-only: DenseWeight on the target change; 0 (default) is off")
    parser.add_argument("--val-predictions", type=Path, metavar="PATH", help="validation only: write the validation forecasts of every seed here")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.backtest_shift and args.fixed_epochs:
        parser.error("--backtest-shift and --fixed-epochs are separate runs")
    if args.lr_drops and not args.fixed_epochs:
        parser.error("--lr-drops needs --fixed-epochs")
    if args.dst_newest_flag and (args.backtest_shift or args.fixed_epochs or args.ring_current or not args.validation_only):
        parser.error("--dst-newest-flag is a plain --validation-only run (no shift, fixed epochs or ring current channels)")
    if args.fine_tune and (not args.dst_newest_flag or args.driver_memory or args.storm_weight != 1):
        parser.error("--fine-tune needs --dst-newest-flag 1 and the production configuration")
    if args.prune_frac is not None:
        if args.prune_frac != "auto":
            try:
                if not 0 <= float(args.prune_frac) <= MAX_FRAC:
                    raise ValueError
            except ValueError:
                parser.error(f"--prune-frac is auto or a fraction from 0 to {MAX_FRAC}")
    if (args.prune_frac is not None or args.dense_weight) and (
            not args.validation_only or args.backtest_shift or args.fixed_epochs or args.dst_newest_flag):
        parser.error("--prune-frac and --dense-weight are plain --validation-only runs")
    if args.backtest_shift or args.fixed_epochs or args.validation_only:
        if args.sw_noise_aug or args.gap_aug:
            parser.error("a validation only run takes no augmentation")
        if args.backtest_shift:
            backtest_start(args.backtest_shift)  # raises on a shift that leaves no fit years
        torch.set_num_threads(4)
        validation_run(args, load_hourly())
        return
    h, peak = args.horizon, args.storm_weight
    noise = args.sw_noise_aug if args.sw_noise_copies > 0 else 0.0
    noise_tag = f"_swn{noise:g}" if noise > 0 else ""
    rc = "_rc" if args.ring_current else ""
    memory = MEMORY_TAUS if args.driver_memory else ()
    mem_tag = "_mem" if memory else ""
    gaps = args.gap_aug if args.gap_aug_rate > 0 else 0
    gap_tag = (f"_gap{gaps}" + (f"_r{args.gap_aug_rate:g}" if args.gap_aug_rate != 1 else "")) if gaps > 0 else ""
    aug_tag = noise_tag + gap_tag
    aug_tag += loss_tag(args.loss)
    tag = suffix(h) + weight_tag(peak) + rc + mem_tag + aug_tag
    torch.set_num_threads(4)
    df = load_hourly()
    windows, meta = build_windows(df, horizon=h, ring_current=args.ring_current, memory=memory)
    stats = channel_stats(df, args.ring_current, memory)
    copies = train_copies(df, noise, args.sw_noise_copies, args.sw_noise_seed)
    blanked = gap_copies(df, gaps, args.gap_aug_rate, args.gap_aug_seed)
    copies = copies + blanked
    windows, parts = add_train_copies(windows, meta, copies, stats, h, args.ring_current, memory)
    scale = float((parts["train"]["dst_target"] - parts["train"]["dst_lag0"]).std())
    n_params = sum(p.numel() for p in DstGRU(windows.shape[2], HIDDEN).parameters())
    print(f"horizon: {h}h  storm weight: {peak:g}  channels: {windows.shape[2]}  window: {WINDOW}h  params: {n_params:,}  "
          + "  ".join(f"{k}: {len(v):,}" for k, v in parts.items()))
    if copies:
        print(f"training copies: {len(copies) - len(blanked)} solar wind noise (level {noise:g}), "
              f"{len(blanked)} gap blanked (rate {args.gap_aug_rate:g})")

    te = parts["test"]
    te_rows, lag0 = te["row"].to_numpy(), te["dst_lag0"].to_numpy()
    va = parts["val"]
    va_rows, va_lag0 = va["row"].to_numpy(), va["dst_lag0"].to_numpy()
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    # Scaling statistics the live pipeline needs to prepare inputs without the training data.
    (ROOT / "models" / f"gru_channels{rc}{mem_tag}{aug_tag}.json").write_text(json.dumps(stats, indent=2) + "\n")

    runs, seed_preds, val_preds = [], {}, []
    for seed in SEEDS:
        started = time.time()
        model, info = train_one(seed, windows, parts, scale, peak, loss=args.loss)
        seed_preds[seed] = lag0 + predict(model, windows, te_rows) * scale
        val_preds.append(va_lag0 + predict(model, windows, va_rows) * scale)
        info["test_rmse"] = round(rmse(te["dst_target"].to_numpy(), seed_preds[seed]), 4)
        info["seconds"] = round(time.time() - started)
        runs.append(info)
        torch.save({"state_dict": model.state_dict(), "scale": scale, "hidden": HIDDEN, "window": WINDOW},
                   ROOT / "models" / f"gru_dst_{h}h{weight_tag(peak)}{rc}{mem_tag}{aug_tag}_seed{seed}.pt")
        print({k: v for k, v in info.items() if k != "val_rmse_history"})

    predictions = {"persistence": lag0}
    xgb_path = ROOT / "reports" / f"xgb_test_predictions{tag}.parquet"
    if xgb_path.exists():
        xgb = pd.read_parquet(xgb_path)["xgboost (solar wind + Dst)"]
        if xgb.index.equals(te.index):
            predictions["xgboost (solar wind + Dst)"] = xgb.to_numpy()
    # Single-seed numbers are in `runs`; the headline GRU is the mean of the seeds.
    predictions["gru (single seed, median)"] = seed_preds[sorted(runs, key=lambda r: r["test_rmse"])[len(runs) // 2]["seed"]]
    predictions[f"gru (mean of {len(SEEDS)} seeds)"] = np.mean(list(seed_preds.values()), axis=0)
    if "xgboost (solar wind + Dst)" in predictions:
        predictions["xgboost + gru average"] = (
            predictions["xgboost (solar wind + Dst)"] + predictions[f"gru (mean of {len(SEEDS)} seeds)"]
        ) / 2

    scores = evaluate(te["dst_target"], predictions)
    pd.set_option("display.width", 200)
    print(scores.round(3).to_string(index=False))
    # Choices such as the storm weight are made on these validation scores, never on test.
    val_scores = evaluate(va["dst_target"], {"persistence": va_lag0, f"gru (mean of {len(SEEDS)} seeds)": np.mean(val_preds, axis=0)})
    print("\nValidation:")
    print(val_scores.round(3).to_string(index=False))

    pd.DataFrame({"dst_observed": te["dst_target"], **predictions}).to_parquet(ROOT / "reports" / f"gru_test_predictions{tag}.parquet")
    report = {
        "horizon_hours": h,
        "storm_weight": peak,
        "ring_current": args.ring_current,
        "driver_memory_taus": list(memory),
        "sw_noise_aug": {"level": noise, "copies": len(copies) - len(blanked), "seed": args.sw_noise_seed},
        "gap_aug": {"copies": len(blanked), "rate": args.gap_aug_rate, "seed": args.gap_aug_seed},
        "loss": args.loss,
        "window_hours": WINDOW,
        "train": f"1995-01-01 .. {VAL_START} (exclusive)",
        "validation": f"{VAL_START} .. {TEST_START} (exclusive)",
        "test": f"{TEST_START} .. {te.index.max()}",
        "n_channels": int(windows.shape[2]),
        "n_parameters": int(n_params),
        "hyperparameters": {"hidden": HIDDEN, "batch": BATCH, "lr": LR, "max_epochs": MAX_EPOCHS, "patience": PATIENCE},
        "runs": runs,
        "scores": json.loads(scores.round(4).to_json(orient="records")),
        "validation_scores": json.loads(val_scores.round(4).to_json(orient="records")),
    }
    (ROOT / "reports" / f"gru_baseline{tag}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
