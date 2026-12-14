"""Schema & data-quality validation for unified tables."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from apex.data.validation.schemas import SCHEMAS, TableSchema

_KIND_CHECK = {
    "int": pd.api.types.is_numeric_dtype,
    "float": pd.api.types.is_numeric_dtype,
    "bool": lambda s: pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s) or s.dtype == object,
    "str": lambda s: pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s),
    "datetime": pd.api.types.is_datetime64_any_dtype,
}


@dataclass
class ValidationReport:
    table: str
    n_rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, object]:
        return {"table": self.table, "rows": self.n_rows, "ok": self.ok,
                "errors": list(self.errors), "warnings": list(self.warnings)}


def coerce_to_schema(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
    """Add missing nullable columns and coerce dtypes; drops nothing."""
    out = df.copy()
    for col in schema.columns:
        if col.name not in out.columns:
            out[col.name] = pd.NA
        s = out[col.name]
        if col.kind == "int":
            if col.nullable and s.isna().any():
                out[col.name] = pd.to_numeric(s, errors="coerce").astype("Int64")
            else:
                out[col.name] = pd.to_numeric(s, errors="coerce").astype("int64")
        elif col.kind == "float":
            out[col.name] = pd.to_numeric(s, errors="coerce").astype("float64")
        elif col.kind == "bool":
            if s.isna().any():
                out[col.name] = s.astype("boolean")
            else:
                out[col.name] = s.astype(bool)
        elif col.kind == "datetime":
            if not pd.api.types.is_datetime64_any_dtype(s):
                out[col.name] = pd.to_datetime(s, errors="coerce", utc=True)
        elif col.kind == "str":
            out[col.name] = s.astype("object").where(s.notna(), None)
    ordered = schema.column_names + [c for c in out.columns if c not in schema.column_names]
    return out[ordered]


def validate_table(df: pd.DataFrame, name: str | TableSchema) -> ValidationReport:
    schema = SCHEMAS[name] if isinstance(name, str) else name
    rep = ValidationReport(schema.name, len(df))
    if df.empty:
        rep.warnings.append("table is empty")
        return rep
    for col in schema.columns:
        if col.name not in df.columns:
            (rep.warnings if col.nullable else rep.errors).append(f"missing column {col.name}")
            continue
        s = df[col.name]
        if not col.nullable and s.isna().any():
            rep.errors.append(f"{col.name}: {int(s.isna().sum())} nulls in non-nullable column")
        if s.notna().any() and not _KIND_CHECK[col.kind](s):
            rep.errors.append(f"{col.name}: dtype {s.dtype} incompatible with {col.kind}")
            continue
        if col.kind in ("int", "float") and s.notna().any():
            num = pd.to_numeric(s, errors="coerce")
            if col.min is not None and (num < col.min).any():
                rep.warnings.append(f"{col.name}: {int((num < col.min).sum())} values below {col.min}")
            if col.max is not None and (num > col.max).any():
                rep.warnings.append(f"{col.name}: {int((num > col.max).sum())} values above {col.max}")
        if col.allowed is not None and s.notna().any():
            bad = set(s.dropna().astype(str)) - set(col.allowed)
            if bad:
                rep.errors.append(f"{col.name}: unexpected values {sorted(bad)[:5]}")
    if schema.primary_key and all(k in df.columns for k in schema.primary_key):
        dupes = int(df.duplicated(list(schema.primary_key)).sum())
        if dupes:
            rep.errors.append(f"primary key {schema.primary_key} has {dupes} duplicates")
    return rep
