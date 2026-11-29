"""Shared pytest setup.

Tests marked ``requires_data`` read the training parquet. It is not in the repository, so
they are skipped with a clear reason when the file is missing and run as usual when it is
present (``bash agents/bin/data.sh fetch``).
"""
import pytest

from oculstorm.data import PARQUET


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_data: needs data/kaggle/omni2_hourly.parquet; skipped when it is missing"
    )


def pytest_collection_modifyitems(config, items):
    if PARQUET.is_file():
        return
    skip = pytest.mark.skip(
        reason="needs data/kaggle/omni2_hourly.parquet (fetch it with bash agents/bin/data.sh fetch)"
    )
    for item in items:
        if "requires_data" in item.keywords:
            item.add_marker(skip)
