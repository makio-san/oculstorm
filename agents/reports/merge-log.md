# Merge log

One line per pull request the release-merger considered. Appended by the merger only.

| Time (UTC) | PR | Branch | Head | Decision | Reason |
|---|---|---|---|---|---|
| 2026-11-23T17:40Z | #14 | agents/tuner-2026-11-23 | cd98c64 | merged | all gates hold; validation only report, tests pass (data not needed) |
| 2026-11-23T17:41Z | #9 | agents/feature-builder-2026-11-23 | a89d34c | merged | all gates hold; full tests pass, live forecast finite, live run 45230397675 succeeded |
| 2026-11-23T17:43Z | #16 | agents/live-monitor-2026-11-23 | b5eb780 | merged | all gates hold; full tests pass, live run 45230735582 succeeded |
| 2026-11-23T17:45Z | #3 | agents/holdout-evaluator-2026-11-23 | 7748b01 | merged | all gates hold; full tests pass |
| 2026-11-23T17:45Z | #18 | agents/experimenter-2026-11-23 | 49f0c85 | merged | all gates hold; option off by default, full tests pass, live forecast unchanged and finite, live run 45231123934 succeeded |
| 2026-11-23T17:47Z | #20 | agents/experimenter-2026-11-23-2 | 27381ab | skipped | limit of 5 merges per run reached |
| 2026-11-23T17:47Z | #19 | agents/experimenter-2026-11-23-3 | 82c24a1 | skipped | limit of 5 merges per run reached |
| 2026-11-23T17:47Z | #17 | agents/feature-builder-2026-11-23-2 | 11470b8 | skipped | limit of 5 merges per run reached |
| 2026-11-24T08:28Z | #20 | agents/experimenter-2026-11-23-2 | 27381ab | skipped | does not merge cleanly into main 8ef7605 (conflicts in features, sequences, train scripts, tests); commented |
| 2026-11-24T08:29Z | #19 | agents/experimenter-2026-11-23-3 | 82c24a1 | merged | all gates hold; validation only, full tests pass, live run 45356493095 succeeded |
| 2026-11-24T08:30Z | #17 | agents/feature-builder-2026-11-23-2 | 11470b8 | skipped | does not merge cleanly into main 2f9b07a (conflicts in docs/index.html, scripts/live_forecast.py); commented |
| 2026-11-24T08:31Z | #26 | agents/experimenter-2026-11-24 | 1056a86 | merged | all gates hold; validation only, full tests pass, live forecast unchanged and finite, live run 45356857560 succeeded |
| 2026-11-24T08:33Z | #22 | agents/dashboard-qa-2026-11-24 | f0e356b | merged | all gates hold; tests pass, live run 45357198194 succeeded |
| 2026-11-24T08:36Z | #21 | agents/data-watch-2026-11-24 | 1d7d03c | merged | all gates hold; report only, tests pass |
| 2026-11-24T17:50Z | #20 | agents/experimenter-2026-11-23-2 | 93f01ff | merged | all gates hold; validation only, full tests pass, live forecast finite, live run 45452273427 succeeded |
| 2026-11-24T17:50Z | #17 | agents/feature-builder-2026-11-23-2 | b8ed2ef | merged | all gates hold; full tests pass, live forecast finite, live run 45452729895 succeeded |
| 2026-11-24T17:50Z | #28 | agents/experimenter-2026-11-24 | 7a717f7 | skipped | conflicts with main in scripts/train_xgb.py after #20; commented |
| 2026-11-24T17:50Z | #29 | agents/experimenter-2026-11-24-2 | 257a235 | skipped | conflicts with main in scripts/train_xgb.py after #20; commented |
| 2026-11-25T17:27Z | #29 | agents/experimenter-2026-11-24-2 | efd078a | merged | all gates hold; validation only, full tests pass, live forecast finite, live run 45664931625 succeeded |
| 2026-11-25T17:32Z | #28 | agents/experimenter-2026-11-24 | 2e6ec37 | skipped | conflicts with main in scripts/train_xgb.py after #29; commented |
| 2026-11-25T17:32Z | #33 | agents/experimenter-2026-11-25 | 08e2c01 | skipped | conflicts with main in oculstorm/augment.py, scripts/train_xgb.py and tests/test_augment.py after #29; commented |
| 2026-11-26T08:15Z | #33 | agents/experimenter-2026-11-25 | 08e2c01 | skipped | still conflicts with main in oculstorm/augment.py, scripts/train_xgb.py and tests/test_augment.py; head unchanged since the comment of 2026-11-25 |
| 2026-11-26T08:16Z | #28 | agents/experimenter-2026-11-24 | ea572ff | merged | all gates hold; validation only, full tests pass, live forecast finite |
| 2026-11-26T08:17Z | #40 | agents/experimenter-2026-11-26 | e53c631 | skipped | conflicts with main in scripts/train_xgb.py after #28; commented |
| 2026-11-26T08:17Z | #37 | agents/experimenter-2026-11-26-2 | a3a280d | merged | all gates hold; validation only, full tests pass, live forecast finite, live run 45781924087 succeeded |
| 2026-11-26T08:19Z | #38 | agents/experimenter-2026-11-26-3 | d8a7ffa | merged | all gates hold; validation only, full tests pass, live forecast finite, live run 45782228261 succeeded |
| 2026-11-26T08:21Z | #39 | agents/holdout-evaluator-2026-11-26 | 1aef939 | merged | all gates hold; full tests pass |
| 2026-11-26T08:21Z | #35 | agents/data-watch-2026-11-26 | 313e247 | merged | all gates hold; report only, full tests pass |
| 2026-11-26T08:22Z | #36 | agents/feature-builder-2026-11-26 | 2eb4a53 | skipped | limit of 5 merges per run reached |
| 2026-11-26T16:56Z | #33 | agents/experimenter-2026-11-25 | 3730893 | merged | all gates hold; validation only, full tests pass, live forecast finite, live run 45862644393 succeeded |
| 2026-11-26T16:56Z | #36 | agents/feature-builder-2026-11-26 | 2eb4a53 | merged | all gates hold; full tests pass, live forecast finite, live run 45862954586 succeeded |
| 2026-11-26T16:56Z | #40 | agents/experimenter-2026-11-26 | e53c631 | skipped | conflicts with main in oculstorm/augment.py and scripts/train_xgb.py after #33; commented |
| 2026-11-27T08:29Z | #40 | agents/experimenter-2026-11-26 | 198dc78 | merged | approved head, gates ok, 101 tests passed with data, live forecast finite, live run 45965868123 succeeded |
| 2026-11-27T08:29Z | #45 | agents/experimenter-2026-11-27 | be281aa | skipped | conflicts with main after #40 (scripts/train_xgb.py) |
| 2026-11-27T08:29Z | #47 | agents/experimenter-2026-11-27-3 | 6182272 | skipped | conflicts with main after #40 (oculstorm/augment.py, oculstorm/features.py, scripts/train_xgb.py) |
| 2026-11-27T18:28Z | #47 | agents/experimenter-2026-11-27-3 | 9aa4dab | merged | approved head, gates ok, 111 tests passed with data, live forecast finite, live run 46049719330 succeeded |
| 2026-11-27T18:35Z | #45 | agents/experimenter-2026-11-27 | 9976bef | skipped | conflicts with main after #47 (oculstorm/features.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-27T18:35Z | #52 | agents/experimenter-2026-11-27-4 | ec73609 | skipped | conflicts with main after #47 (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-27T18:35Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main after #47 (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-28T09:46Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-28T09:46Z | #52 | agents/experimenter-2026-11-27-4 | ec73609 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-28T09:46Z | #45 | agents/experimenter-2026-11-27 | 9976bef | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-28T09:46Z | #55 | agents/experimenter-2026-11-28 | f9843b1 | merged | approved head, gates ok, 118 tests passed with data, live forecast finite, live run 46131822831 succeeded |
| 2026-11-28T09:46Z | #56 | agents/experimenter-2026-11-28-2 | e97e8c3 | skipped | conflicts with main after #55 (scripts/train_xgb.py); commented |
| 2026-11-28T09:46Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main after #55 (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-11-28T09:46Z | #58 | agents/tuner-2026-11-28 | cd10e0f | merged | approved head, gates ok, report only, 118 tests passed |
| 2026-11-28T09:46Z | #54 | agents/docs-keeper-2026-11-28 | 1acfb49 | merged | approved head, gates ok, README only, 118 tests passed |
| 2026-11-28T17:53Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-11-28T17:53Z | #56 | agents/experimenter-2026-11-28-2 | e97e8c3 | skipped | conflicts with main (scripts/train_xgb.py); commented |
| 2026-11-28T17:53Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-28T17:53Z | #52 | agents/experimenter-2026-11-27-4 | ec73609 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-28T17:53Z | #45 | agents/experimenter-2026-11-27 | 9976bef | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-28T17:53Z | #61 | agents/experimenter-2026-11-28-4 | e7d3fa1 | merged | approved head, gates ok, 119 tests passed with data, no deploy paths touched |
| 2026-11-28T17:53Z | #62 | agents/tuner-2026-11-28 | 8a6a213 | merged | approved head, gates ok, report only, 119 tests passed |
| 2026-11-29T07:53Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-11-29T07:53Z | #56 | agents/experimenter-2026-11-28-2 | e97e8c3 | skipped | conflicts with main (scripts/train_xgb.py); commented |
| 2026-11-29T07:53Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main (scripts/train_gru.py, scripts/train_xgb.py); commented |
| 2026-11-29T07:53Z | #52 | agents/experimenter-2026-11-27-4 | ec73609 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-29T07:53Z | #45 | agents/experimenter-2026-11-27 | 9976bef | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-11-29T07:53Z | #68 | agents/experimenter-2026-11-29 | 2794506 | merged | approved head, gates ok, 126 tests passed with data, live run 46239906186 succeeded |
| 2026-11-29T07:53Z | #67 | agents/experimenter-2026-11-29-2 | 97684b9 | skipped | conflicts with main after #68 (scripts/compare_models.py); commented |
| 2026-11-29T07:53Z | #63 | agents/code-health-2026-11-29 | 0ee7348 | merged | approved head, gates ok, tests only, 126 tests passed with data |
| 2026-11-29T17:22Z | #67 | agents/experimenter-2026-11-29-2 | 3455e7c | skipped | gates ok, 136 tests passed with data, live forecast finite; gh pr merge refused by the run's permission check |
| 2026-11-29T17:22Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-11-29T17:22Z | #56 | agents/experimenter-2026-11-28-2 | f93d74c | skipped | gates 1 to 4 ok; not merged, merging refused by the run's permission check |
| 2026-11-29T17:22Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main (scripts/train_gru.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-29T17:22Z | #52 | agents/experimenter-2026-11-27-4 | ec73609 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-29T17:22Z | #45 | agents/experimenter-2026-11-27 | 9976bef | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-29T17:22Z | #70 | agents/experimenter-2026-11-29-4 | 8b6a185 | skipped | gates 1 to 4 ok; not merged, merging refused by the run's permission check |
| 2026-11-29T17:22Z | #71 | agents/experimenter-2026-11-29-3 | d86ce37 | skipped | gates 1 to 4 ok; not merged, merging refused by the run's permission check |
| 2026-11-29T17:22Z | #72 | agents/experimenter-2026-11-29-5 | 06fecdd | skipped | gates 1 to 4 ok; not merged, merging refused by the run's permission check |
| 2026-11-29T17:22Z | #69 | agents/code-health-2026-11-29-2 | bf7b91b | skipped | no agents:approved label and no verdict comment |
| 2026-11-30T07:58Z | #72 | agents/experimenter-2026-11-29-5 | 06fecdd | merged | all gates ok; tests 130 passed with data; live forecast finite; live run 46377654312 success |
| 2026-11-30T07:58Z | #71 | agents/experimenter-2026-11-29-3 | d86ce37 | skipped | conflicts with main after #72 (scripts/train_xgb.py); commented |
| 2026-11-30T08:01Z | #70 | agents/experimenter-2026-11-29-4 | 8b6a185 | merged | all gates ok; tests 136 passed with data; live forecast finite; live run 46377948702 success |
| 2026-11-30T08:04Z | #67 | agents/experimenter-2026-11-29-2 | 3455e7c | merged | all gates ok; tests 146 passed with data; live forecast finite; live run 46378330665 success |
| 2026-11-30T08:04Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py); commented |
| 2026-11-30T08:04Z | #56 | agents/experimenter-2026-11-28-2 | f93d74c | skipped | conflicts with main (scripts/train_xgb.py); commented |
| 2026-11-30T08:04Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main (scripts/train_gru.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-30T08:04Z | #52 | agents/experimenter-2026-11-27-4 | ec73609 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-30T08:04Z | #45 | agents/experimenter-2026-11-27 | 9976bef | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-30T08:06Z | #76 | agents/live-monitor-2026-11-30 | af1e929 | merged | all gates ok; tests 148 passed with data; live forecast finite; live run 46378718198 success |
| 2026-11-30T08:07Z | #79 | agents/data-watch-2026-11-30 | 18fbd24 | merged | all gates ok; tests 148 passed; report only, no deploy paths |
| 2026-11-30T08:07Z | #78 | agents/feature-builder-2026-11-30 | 4d9e1eb | skipped | gates 1 to 4 ok; limit of 5 merges per run reached |
| 2026-11-30T08:07Z | #69 | agents/code-health-2026-11-29-2 | bf7b91b | skipped | gates 1 to 4 ok; limit of 5 merges per run reached |
| 2026-11-30T17:02Z | #78 | agents/feature-builder-2026-11-30 | 4d9e1eb | merged | all gates ok; tests 153 passed with data; live run 46468319500 success |
| 2026-11-30T17:04Z | #71 | agents/experimenter-2026-11-29-3 | 4efeab9 | merged | all gates ok; tests 162 passed with data; live forecast finite; live run 46468851353 success |
| 2026-11-30T17:07Z | #69 | agents/code-health-2026-11-29-2 | bf7b91b | merged | all gates ok; tests 162 passed with data; live forecast finite; live run 46469261367 success |
| 2026-11-30T17:07Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py); commented |
| 2026-11-30T17:07Z | #56 | agents/experimenter-2026-11-28-2 | f93d74c | skipped | conflicts with main (scripts/train_xgb.py); commented |
| 2026-11-30T17:07Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main (scripts/train_gru.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-30T17:07Z | #52 | agents/experimenter-2026-11-27-4 | ec73609 | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-30T17:07Z | #45 | agents/experimenter-2026-11-27 | 9976bef | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-11-30T17:11Z | #87 | agents/experimenter-2026-11-30-2 | 5cf5c5a | merged | all gates ok; tests 170 passed with data; live forecast finite; live run 46469816044 success |
| 2026-11-30T17:13Z | #86 | agents/experimenter-2026-11-30 | 413b7ec | merged | all gates ok; tests 175 passed with data; live forecast finite; live run 46470490009 success |
| 2026-11-30T17:13Z | #85 | agents/feature-builder-2026-11-30-2 | 8f5185c | skipped | gates 1 to 4 ok; limit of 5 merges per run reached |
| 2026-12-01T08:27Z | #85 | agents/feature-builder-2026-11-30-2 | 8f5185c | merged | all gates ok; tests 178 passed with data; live run 46606193469 success |
| 2026-12-01T08:27Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py); commented |
| 2026-12-01T08:27Z | #56 | agents/experimenter-2026-11-28-2 | f93d74c | skipped | conflicts with main (oculstorm/realtime_inputs.py, scripts/train_xgb.py, tests/test_realtime_inputs.py); commented |
| 2026-12-01T08:27Z | #53 | agents/experimenter-2026-11-27-5 | 50b85c1 | skipped | conflicts with main (scripts/train_gru.py, scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-12-01T08:27Z | #52 | agents/experimenter-2026-11-27-4 | b76b22a | merged | all gates ok; tests 183 passed with data; no deploy paths |
| 2026-12-01T08:27Z | #45 | agents/experimenter-2026-11-27 | 8c957e6 | skipped | conflicts with main after #52 (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-12-01T08:27Z | #91 | agents/experimenter-2026-12-01 | 63463d7 | merged | all gates ok; tests 194 passed with data; live forecast finite; live run 46606653985 success |
| 2026-12-01T08:27Z | #89 | agents/dashboard-qa-2026-12-01 | 949d5ac | merged | all gates ok; tests 194 passed with data; live run 46606926535 success |
| 2026-12-03T08:01Z | #57 | agents/experimenter-2026-11-28-3 | 757f136 | skipped | conflicts with main (oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py); commented |
| 2026-12-03T08:01Z | #56 | agents/experimenter-2026-11-28-2 | f93d74c | skipped | conflicts with main (oculstorm/realtime_inputs.py, scripts/train_xgb.py, tests/test_realtime_inputs.py, tests/test_train_xgb.py); commented |
| 2026-12-03T08:01Z | #53 | agents/experimenter-2026-11-27-5 | e67749e | merged | all gates ok; tests 202 passed with data; live forecast finite; live run 47062351465 success |
| 2026-12-03T08:01Z | #45 | agents/experimenter-2026-11-27 | 8c957e6 | skipped | closed, not open |
| 2026-12-03T08:01Z | #92 | agents/experimenter-2026-12-03 | d6c54cc | merged | all gates ok; tests 202 passed with data; no deploy paths |
| 2026-12-03T08:01Z | #93 | agents/data-watch-2026-12-03 | a9560fa | merged | all gates ok; tests 202 passed with data; no deploy paths |
| 2026-12-04T21:16Z | #56 | agents/experimenter-2026-11-28-2 | 555ba9c | merged | all gates ok; tests 209 passed with data; live run 47425867046 success |
| 2026-12-04T21:16Z | #57 | agents/experimenter-2026-11-28-3 | e3b94a4 | skipped | conflicts with main after #56 (scripts/train_xgb.py); commented |
| 2026-12-04T21:16Z | #100 | agents/experimenter-2026-12-04-2 | cafa78d | merged | all gates ok; tests 215 passed with data; live run 47426483699 success |
| 2026-12-04T21:16Z | #101 | agents/experimenter-2026-12-04-3 | 827054f | skipped | conflicts with main (scripts/train_xgb.py); commented |
| 2026-12-05T10:16Z | #101 | agents/experimenter-2026-12-04-3 | 827054f | skipped | still conflicts with main (scripts/train_xgb.py); commented |
| 2026-12-05T10:16Z | #57 | agents/experimenter-2026-11-28-3 | e3b94a4 | skipped | still conflicts with main (scripts/train_xgb.py); commented |
| 2026-12-05T10:16Z | #106 | agents/experimenter-2026-12-05 | 431a217 | merged | all gates ok; tests 229 passed with data; live run 47508115195 success |
| 2026-12-05T10:16Z | #107 | agents/experimenter-2026-12-05-2 | 52adc35 | merged | all gates ok; tests 232 passed with data; live run 47508290767 success |
| 2026-12-05T10:16Z | #108 | agents/tuner-2026-12-05 | 1814e99 | merged | all gates ok; tests 232 passed with data; no deploy paths |
| 2026-12-05T20:41Z | #57 | agents/experimenter-2026-11-28-3 | 1ed2588 | merged | all gates ok; tests 235 passed with data; live forecast finite; live run 47566605064 success |
| 2026-12-05T20:41Z | #101 | agents/experimenter-2026-12-04-3 | 2a6c735 | skipped | conflicts with main after #57 (oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py); commented |
| 2026-12-05T20:41Z | #111 | agents/experimenter-2026-12-05-2 | 6770aa6 | merged | all gates ok; tests 235 passed with data; no deploy paths |
| 2026-12-05T20:41Z | #112 | agents/experimenter-2026-12-05-3 | d3e31f3 | merged | all gates ok; tests 235 passed with data; no deploy paths |
| 2026-12-06T08:28Z | #101 | agents/experimenter-2026-12-04-3 | 4af1f46 | merged | all gates ok; tests 240 passed with data; live forecast finite; live run 47628101347 success |
| 2026-12-06T08:30Z | #116 | agents/experimenter-2026-12-06 | 7061ad6 | merged | all gates ok; tests 244 passed with data; live forecast finite; live run 47628276795 success |
| 2026-12-06T08:31Z | #117 | agents/experimenter-2026-12-06-2 | 14876db | skipped | conflicts with main after #101 (scripts/train_xgb.py); commented |
| 2026-12-06T08:33Z | #115 | agents/code-health-2026-12-06 | 45b28f8 | merged | all gates ok; tests 245 passed with data; live forecast finite; live run 47628485628 success |
| 2026-12-06T17:22Z | #117 | agents/experimenter-2026-12-06-2 | 14876db | skipped | still conflicts with main in scripts/train_xgb.py; conflict comment already on the PR for this head |
| 2026-12-06T17:22Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject for this head |
| 2026-12-06T17:22Z | #121 | agents/experimenter-2026-12-06-3 | 834476f | merged | all gates ok; tests 247 passed with data; live forecast finite; live run 47678336841 success |
| 2026-12-06T17:22Z | #122 | agents/experimenter-2026-12-06-4 | e98c042 | merged | all gates ok; tests 255 passed with data; live forecast finite; live run 47678588206 success |
| 2026-12-07T11:10Z | #117 | agents/experimenter-2026-12-06-2 | 14876db | skipped | still conflicts with main in scripts/train_xgb.py; conflict comment already on the PR for this head |
| 2026-12-07T11:10Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject for this head |
| 2026-12-07T11:10Z | #125 | agents/experimenter-2026-12-07 | ce4cc74 | merged | all gates ok; tests 269 passed with data; live forecast finite; live run 47807005184 success |
| 2026-12-07T11:10Z | #126 | agents/experimenter-2026-12-07-2 | 7a13e04 | skipped | conflicts with main after #125 (scripts/compare_models.py); commented |
| 2026-12-07T21:50Z | #126 | agents/experimenter-2026-12-07-2 | 7a13e04 | skipped | conflicts with main (scripts/compare_models.py); commented |
| 2026-12-07T21:50Z | #117 | agents/experimenter-2026-12-06-2 | 14876db | skipped | conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); commented |
| 2026-12-07T21:50Z | #133 | agents/experimenter-2026-12-07-3 | 31d47aa | merged | all gates ok; tests 285 passed with data; live run 47926839555 success |
| 2026-12-07T21:50Z | #130 | agents/data-watch-2026-12-07 | dff5fb4 | merged | all gates ok; tests 285 passed with data; report only, no deploy paths |
| 2026-12-07T21:50Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject for this head |
| 2026-12-08T08:14Z | #126 | agents/experimenter-2026-12-07-2 | 7a13e04 | skipped | still conflicts with main (oculstorm/ground_dst.py, scripts/compare_models.py, tests/test_ground_dst.py); conflict comment already on the PR for this head |
| 2026-12-08T08:14Z | #117 | agents/experimenter-2026-12-06-2 | 14876db | skipped | still conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); conflict comment already on the PR for this head |
| 2026-12-08T08:14Z | #137 | agents/experimenter-2026-12-08 | d712670 | merged | all gates ok; tests 290 passed with data; live forecast finite; live run 48017480640 success |
| 2026-12-08T08:14Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, not agents:approved; not a candidate this run |
| 2026-12-08T18:10Z | #126 | agents/experimenter-2026-12-07-2 | 7a13e04 | skipped | still conflicts with main (oculstorm/ground_dst.py, scripts/compare_models.py, tests/test_ground_dst.py); conflict comment already on the PR for this head |
| 2026-12-08T18:10Z | #117 | agents/experimenter-2026-12-06-2 | 14876db | skipped | still conflicts with main (scripts/train_xgb.py, tests/test_train_xgb.py); conflict comment already on the PR for this head |
| 2026-12-08T18:10Z | #141 | agents/experimenter-2026-12-08 | f0b8a3c | merged | all gates ok; tests 301 passed with data; live forecast finite; live run 48126526573 success |
| 2026-12-08T18:10Z | #142 | agents/experimenter-2026-12-08-2 | bec48da | skipped | conflicts with main after #141 (oculstorm/features.py, scripts/compare_models.py, scripts/train_xgb.py); commented |
| 2026-12-08T18:10Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | owner:merge-ok present but label agents:rejected, not agents:approved |
| 2026-12-09T08:41Z | #142 | agents/experimenter-2026-12-08-2 | d38a97f | merged | all gates ok; tests 315 passed with data; live forecast finite; live run 48262848898 success |
| 2026-12-09T08:41Z | #126 | agents/experimenter-2026-12-07-2 | 10e7960 | merged | all gates ok; tests 315 passed with data; report only, no deploy paths |
| 2026-12-09T08:41Z | #117 | agents/experimenter-2026-12-06-2 | 6484284 | skipped | conflicts with main after #142 (scripts/train_xgb.py); commented |
| 2026-12-09T08:41Z | #146 | agents/experimenter-2026-12-09 | 5000fe0 | skipped | conflicts with main after #142 (scripts/compare_models.py); commented |
| 2026-12-09T08:41Z | #147 | agents/experimenter-2026-12-09-2 | 06c5d46 | skipped | conflicts with main after #142 (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-12-09T08:41Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | owner:merge-ok present but label agents:rejected, newest verdict is reject for this head |
| 2026-12-10T08:33Z | #150 | agents/data-watch-2026-12-09 | 70328c6 | merged | all gates hold; report only, tests pass on merged result |
| 2026-12-10T08:34Z | #147 | agents/experimenter-2026-12-09-2 | 06c5d46 | skipped | still conflicts with main (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-12-10T08:34Z | #146 | agents/experimenter-2026-12-09 | 5000fe0 | skipped | still conflicts with main (scripts/compare_models.py); commented |
| 2026-12-10T08:34Z | #117 | agents/experimenter-2026-12-06-2 | 6484284 | skipped | still conflicts with main (scripts/train_xgb.py); commented |
| 2026-12-10T08:34Z | #152 | agents/experimenter-2026-12-10 | 37926c9 | merged | all gates hold; full tests with data pass, live_forecast finite, live run 48505889641 success |
| 2026-12-10T08:37Z | #154 | agents/experimenter-2026-12-10-3 | ab3f0e2 | merged | all gates hold; full tests with data pass, live_forecast finite, live run 48506430904 success |
| 2026-12-10T08:40Z | #151 | agents/data-watch-2026-12-10 | fe9cbbd | merged | all gates hold; report only, tests pass on merged result |
| 2026-12-10T08:40Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | not a candidate: label agents:rejected, newest verdict is reject for this head |
| 2026-12-10T16:47Z | #147 | agents/experimenter-2026-12-09-2 | 06c5d46 | skipped | still conflicts with main 652a71a (oculstorm/features.py, scripts/train_xgb.py); commented |
| 2026-12-10T16:47Z | #146 | agents/experimenter-2026-12-09 | 5000fe0 | skipped | still conflicts with main 652a71a (scripts/compare_models.py); commented |
| 2026-12-10T16:47Z | #117 | agents/experimenter-2026-12-06-2 | 6484284 | skipped | still conflicts with main 652a71a (scripts/train_xgb.py); commented |
| 2026-12-10T16:47Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | not a candidate: label agents:rejected, newest verdict is reject for this head |
| 2026-12-11T10:24Z | #117 | agents/experimenter-2026-12-06-2 | 45d2224 | merged | approved head, gates hold, 329 tests pass on merged result |
| 2026-12-11T10:25Z | #146 | agents/experimenter-2026-12-09 | 480c2cf | merged | approved head, gates hold, 335 tests pass, live forecast finite, live run 48763511912 success |
| 2026-12-11T10:27Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main 779d0d7 (scripts/train_xgb.py) after #117; commented |
| 2026-12-11T10:28Z | #161 | agents/experimenter-2026-12-11 | 00f6c7b | merged | approved head, gates hold, 340 tests pass, live forecast finite, live run 48763913217 success |
| 2026-12-11T10:29Z | #162 | agents/experimenter-2026-12-11-2 | a22bdb3 | merged | approved head, gates hold, 344 tests pass on merged result |
| 2026-12-11T10:30Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main 9c2aaf7 (oculstorm/anchor.py, scripts/compare_models.py) after #161; commented |
| 2026-12-11T20:15Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | storm in progress (live_status lowest observed -52 nT in last 12h); also still conflicts with main, already commented |
| 2026-12-11T20:15Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | storm in progress (live_status lowest observed -52 nT in last 12h); also still conflicts with main, already commented |
| 2026-12-11T20:15Z | #168 | agents/experimenter-2026-12-11-4 | 8c7dcb9 | skipped | storm in progress (live_status lowest observed -52 nT in last 12h); no merges this run |
| 2026-12-11T20:15Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | storm in progress (live_status lowest observed -52 nT in last 12h); no merges this run |
| 2026-12-11T20:15Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | not a candidate: label agents:rejected; storm in progress |
| 2026-12-12T09:08Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | storm in progress (live_status lowest observed -51 nT in last 12h); no merges this run |
| 2026-12-12T09:08Z | #168 | agents/experimenter-2026-12-11-4 | 8c7dcb9 | skipped | storm in progress (live_status lowest observed -51 nT in last 12h); no merges this run |
| 2026-12-12T09:08Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | storm in progress (live_status lowest observed -51 nT in last 12h); also still conflicts with main, already commented |
| 2026-12-12T09:08Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | storm in progress (live_status lowest observed -51 nT in last 12h); also still conflicts with main, already commented |
| 2026-12-12T09:08Z | #173 | agents/tuner-2026-12-12 | a486e6f | skipped | storm in progress (live_status lowest observed -51 nT in last 12h); no merges this run |
| 2026-12-12T09:08Z | #170 | agents/docs-keeper-2026-12-12 | 65e4e49 | skipped | storm in progress (live_status lowest observed -51 nT in last 12h); no merges this run |
| 2026-12-12T09:08Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | not a candidate: label agents:rejected; storm in progress (live_status lowest observed -51 nT in last 12h) |
| 2026-12-12T17:26Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main, already commented |
| 2026-12-12T17:26Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main, already commented |
| 2026-12-12T17:26Z | #168 | agents/experimenter-2026-12-11-4 | 8c7dcb9 | merged | all gates held, 347 tests passed with data, live run 49003286398 succeeded |
| 2026-12-12T17:26Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py after #168, commented |
| 2026-12-12T17:26Z | #170 | agents/docs-keeper-2026-12-12 | 65e4e49 | merged | all gates held, 347 tests passed |
| 2026-12-12T17:26Z | #173 | agents/tuner-2026-12-12 | a486e6f | merged | all gates held, 347 tests passed |
| 2026-12-12T17:26Z | #174 | agents/experimenter-2026-12-12-5 | 631a152 | merged | all gates held, 353 tests passed with data, live run 49003613944 succeeded |
| 2026-12-12T17:26Z | #175 | agents/experimenter-2026-12-12-4 | f72ccba | merged | all gates held, 353 tests passed |
| 2026-12-12T17:26Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject |
| 2026-12-13T08:47Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main in oculstorm/features.py and scripts/train_xgb.py, already commented |
| 2026-12-13T08:47Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main in oculstorm/anchor.py and scripts/compare_models.py, already commented |
| 2026-12-13T08:47Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, already commented |
| 2026-12-13T08:47Z | #176 | agents/storm-reporter-2026-12-13 | b393627 | merged | all gates held, 323 tests passed, 30 skipped (docs only) |
| 2026-12-13T08:47Z | #179 | agents/experimenter-2026-12-13 | f15e789 | merged | all gates held, 355 tests passed with data |
| 2026-12-13T08:47Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject |
| 2026-12-14T09:38Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-14T09:38Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main in oculstorm/anchor.py and scripts/compare_models.py, already commented |
| 2026-12-14T09:38Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, already commented |
| 2026-12-14T09:38Z | #180 | agents/code-health-2026-12-13 | 66df625 | merged | all gates held, 325 tests passed, 30 skipped (tests only) |
| 2026-12-14T09:38Z | #181 | agents/experimenter-2026-12-13 | 4da415d | merged | all gates held, 359 tests passed with data, live_forecast finite, live run 49255442175 succeeded |
| 2026-12-14T09:38Z | #182 | agents/experimenter-2026-12-13-4 | 48f1bed | merged | all gates held, 368 tests passed with data, live run 49255774684 succeeded |
| 2026-12-14T09:38Z | #183 | agents/storm-reporter-2026-12-14 | a4478ce | merged | all gates held, 368 tests passed (docs only) |
| 2026-12-14T09:38Z | #187 | agents/data-watch-2026-12-14 | 83acb45 | merged | all gates held, 368 tests passed (docs only) |
| 2026-12-14T09:38Z | #188 | agents/experimenter-2026-12-14 | badbecc | skipped | run limit of 5 merges reached, and after #181 it conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-14T09:38Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject |
| 2026-12-15T09:05Z | #188 | agents/experimenter-2026-12-14 | badbecc | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-15T09:05Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, already commented |
| 2026-12-15T09:05Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main in oculstorm/anchor.py and scripts/compare_models.py, already commented |
| 2026-12-15T09:05Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-15T09:05Z | #192 | agents/experimenter-2026-12-15-2 | 1d93331 | skipped | gates 1 to 5 held (372 tests passed with data, live_forecast finite) but the gh pr merge command was refused by a permission check |
| 2026-12-15T09:05Z | #193 | agents/experimenter-2026-12-15 | 976892b | skipped | not merged because the gh pr merge command was refused by a permission check this run |
| 2026-12-15T09:05Z | #194 | agents/experimenter-2026-12-15-3 | 3fd77cb | skipped | not merged because the gh pr merge command was refused by a permission check this run |
| 2026-12-15T09:05Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject |
| 2026-12-15T16:52Z | #194 | agents/experimenter-2026-12-15-3 | 3fd77cb | merged | all gates held, 371 tests passed with data, live_forecast finite, live run 49594081820 succeeded |
| 2026-12-15T16:52Z | #193 | agents/experimenter-2026-12-15 | 976892b | skipped | after #194 it conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-15T16:52Z | #192 | agents/experimenter-2026-12-15-2 | 1d93331 | skipped | after #194 it conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-15T16:52Z | #188 | agents/experimenter-2026-12-14 | badbecc | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-15T16:52Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, already commented |
| 2026-12-15T16:52Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main in oculstorm/anchor.py and scripts/compare_models.py, already commented |
| 2026-12-15T16:52Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-15T16:52Z | #195 | agents/dashboard-qa-2026-12-15 | 07d2b1b | merged | all gates held, 371 tests passed (docs only), live run 49594589625 succeeded |
| 2026-12-15T16:52Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject |
| 2026-12-16T09:07Z | #193 | agents/experimenter-2026-12-15 | 976892b | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-16T09:07Z | #192 | agents/experimenter-2026-12-15-2 | 1d93331 | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, already commented |
| 2026-12-16T09:07Z | #188 | agents/experimenter-2026-12-14 | badbecc | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-16T09:07Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, already commented |
| 2026-12-16T09:07Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main in oculstorm/anchor.py and scripts/compare_models.py, already commented |
| 2026-12-16T09:07Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-16T09:07Z | #201 | agents/experimenter-2026-12-16-4 | 25f8491 | merged | all gates held, 387 tests passed with data, live_forecast finite, live run 49759340879 succeeded |
| 2026-12-16T09:07Z | #200 | agents/experimenter-2026-12-16-3 | 87f3239 | merged | all gates held, 394 tests passed with data, live_forecast finite, live run 49760063357 succeeded |
| 2026-12-16T09:07Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, not approved |
| 2026-12-16T17:23Z | #193 | agents/experimenter-2026-12-15 | 976892b | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-16T17:23Z | #192 | agents/experimenter-2026-12-15-2 | 1d93331 | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, already commented |
| 2026-12-16T17:23Z | #188 | agents/experimenter-2026-12-14 | badbecc | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-16T17:23Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, already commented |
| 2026-12-16T17:23Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main in oculstorm/anchor.py and scripts/compare_models.py, already commented |
| 2026-12-16T17:23Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, already commented |
| 2026-12-16T17:23Z | #202 | agents/experimenter-2026-12-16-5 | 73ee1a6 | merged | all gates held, 397 tests passed with data, live_forecast finite, live run 49858157709 succeeded |
| 2026-12-16T17:23Z | #203 | agents/experimenter-2026-12-16-2 | 20f702e | skipped | after #202 it conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-16T17:23Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label agents:rejected, newest verdict is reject |
| 2026-12-17T10:31Z | #203 | agents/experimenter-2026-12-16-2 | 20f702e | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-17T10:31Z | #193 | agents/experimenter-2026-12-15 | 976892b | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-17T10:31Z | #192 | agents/experimenter-2026-12-15-2 | 1d93331 | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-17T10:31Z | #188 | agents/experimenter-2026-12-14 | badbecc | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-17T10:31Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, commented |
| 2026-12-17T10:31Z | #163 | agents/experimenter-2026-12-11-3 | cbf3062 | skipped | conflicts with main in oculstorm/anchor.py and scripts/compare_models.py, commented |
| 2026-12-17T10:31Z | #147 | agents/experimenter-2026-12-09-2 | b882dfd | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-17T10:31Z | #204 | agents/holdout-evaluator-2026-12-17 | 7a662e9 | merged | all gates held, 365 passed and 32 skipped without data (no code paths), not a deploy path |
| 2026-12-17T10:31Z | #205 | agents/data-watch-2026-12-17 | 94f85f1 | merged | all gates held, 365 passed and 32 skipped without data (report only), not a deploy path |
| 2026-12-17T10:31Z | #208 | agents/experimenter-2026-12-17 | e6b9e1c | merged | all gates held, 412 tests passed with data, live_forecast finite, live run 50031838247 succeeded |
| 2026-12-17T10:31Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label owner:merge-ok present but label agents:rejected, newest verdict is reject |
| 2026-12-17T17:59Z | #147 | agents/experimenter-2026-12-09-2 | 3de73b0 | merged | all gates held, 418 tests passed with data, live_forecast finite, live run 50119185004 succeeded |
| 2026-12-17T17:59Z | #163 | agents/experimenter-2026-12-11-3 | bdae51d | merged | all gates held, 421 tests passed with data, live_forecast finite, live run 50119648719 succeeded |
| 2026-12-17T17:59Z | #169 | agents/experimenter-2026-12-11-5 | fef9009 | skipped | conflicts with main in oculstorm/input_ensemble.py, commented |
| 2026-12-17T17:59Z | #188 | agents/experimenter-2026-12-14 | badbecc | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-17T17:59Z | #192 | agents/experimenter-2026-12-15-2 | 1d93331 | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-17T17:59Z | #193 | agents/experimenter-2026-12-15 | 976892b | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-17T17:59Z | #203 | agents/experimenter-2026-12-16-2 | 20f702e | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-17T17:59Z | #209 | agents/experimenter-2026-12-17 | 06edb53 | merged | all gates held, 422 tests passed with data, live_forecast finite, live run 50120129939 succeeded |
| 2026-12-17T17:59Z | #210 | agents/experimenter-2026-12-17-2 | 2c9ac0d | skipped | after #209 it conflicts with main in scripts/compare_models.py, commented |
| 2026-12-17T17:59Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label owner:merge-ok present but label agents:rejected, newest verdict is reject |
| 2026-12-18T08:34Z | #169 | agents/experimenter-2026-12-11-5 | 6dc8e2f | merged | all gates held, 427 tests passed with data, live_forecast finite, live run 50256923974 succeeded |
| 2026-12-18T08:34Z | #188 | agents/experimenter-2026-12-14 | 7995286 | merged | all gates held, 431 tests passed with data, live_forecast finite, live run 50257210901 succeeded |
| 2026-12-18T08:34Z | #192 | agents/experimenter-2026-12-15-2 | 1d93331 | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-18T08:34Z | #193 | agents/experimenter-2026-12-15 | 976892b | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py and tests/test_features.py, commented |
| 2026-12-18T08:34Z | #203 | agents/experimenter-2026-12-16-2 | 20f702e | skipped | conflicts with main in oculstorm/features.py, scripts/train_xgb.py, tests/test_features.py and tests/test_train_xgb.py, commented |
| 2026-12-18T08:34Z | #210 | agents/experimenter-2026-12-17-2 | 8298da9 | merged | all gates held, 436 tests passed with data, live_forecast finite, live run 50257539605 succeeded |
| 2026-12-18T08:34Z | #214 | agents/experimenter-2026-12-18 | 9d7de0b | skipped | after #210 it conflicts with main in scripts/compare_models.py, commented |
| 2026-12-18T08:34Z | #215 | agents/experimenter-2026-12-18-2 | 80a8d62 | skipped | after #210 it conflicts with main in scripts/compare_models.py, commented |
| 2026-12-18T08:34Z | #118 | owner/retrain-same-inputs-and-prune | 53697e4 | skipped | label owner:merge-ok present but label agents:rejected, newest verdict is reject |
