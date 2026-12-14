"""Shared fixtures. Tests never touch the real data directory or the network: every session generates a small
synthetic dataset in a temporary data root."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("apex_data")
    os.environ["APEX_DATA__ROOT"] = str(root)
    os.environ["APEX_DATA__MODE"] = "demo"
    os.environ["APEX_RAG__EMBEDDING_MODEL"] = "does-not-exist/offline-test"  # force the LSA fallback in tests
    os.environ["HF_HUB_OFFLINE"] = "1"  # no Hugging Face Hub lookups (they can hang for minutes when the hub is slow)
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from apex.config import reset_settings

    reset_settings()
    from apex.data.catalog import get_catalog

    get_catalog.cache_clear()
    return root


@pytest.fixture(scope="session")
def synthetic(data_root: Path):  # type: ignore[no-untyped-def]
    from apex.data.catalog import get_catalog
    from apex.data.synthetic.generator import generate_synthetic_dataset

    summary = generate_synthetic_dataset(seed=11, n_seasons=3, rounds=7)
    get_catalog.cache_clear()
    cat = get_catalog("synthetic")
    assert cat.available()
    return {"catalog": cat, "summary": summary}


@pytest.fixture(scope="session")
def trained_lap_models(synthetic):  # type: ignore[no-untyped-def]
    """Lap/degradation models are needed by strategy & simulation tests (trained once per session)."""
    from apex.config import get_settings

    s = get_settings()
    os.environ["APEX_MODELS__LAP_TIME__MAX_EPOCHS"] = "2"
    from apex.config import reset_settings

    reset_settings()
    from apex.models.lap_time.trainer import train_lap_models

    res = train_lap_models(synthetic["catalog"])
    _ = s
    return res
