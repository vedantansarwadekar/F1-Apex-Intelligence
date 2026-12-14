"""Canonical filesystem locations. All paths derive from ``data.root`` in the settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from apex.config import get_settings

DATASETS = ("real", "synthetic")


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "raw"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def external(self) -> Path:
        return self.root / "external"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def rag(self) -> Path:
        return self.root / "rag"

    @property
    def fastf1_cache(self) -> Path:
        return self.raw / "fastf1_cache"

    @property
    def http_cache(self) -> Path:
        return self.raw / "http_cache"

    @property
    def radio_audio(self) -> Path:
        return self.raw / "radio_audio"

    @property
    def metadata_db(self) -> Path:
        return self.root / "apex_metadata.sqlite"

    def dataset_dir(self, dataset: str) -> Path:
        if dataset not in DATASETS:
            raise ValueError(f"unknown dataset {dataset!r}; expected one of {DATASETS}")
        return self.processed / dataset

    def model_dir(self, dataset: str) -> Path:
        if dataset not in DATASETS:
            raise ValueError(f"unknown dataset {dataset!r}")
        return self.models / dataset

    def ensure(self) -> DataPaths:
        for p in (self.raw, self.processed, self.external, self.models, self.rag,
                  self.fastf1_cache, self.http_cache, self.processed / "real", self.processed / "synthetic"):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> DataPaths:
    return DataPaths(get_settings().data_root).ensure()
