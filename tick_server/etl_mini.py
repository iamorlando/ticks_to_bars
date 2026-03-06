from __future__ import annotations

import json
import hashlib
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional
import pyarrow.dataset as ds
import numpy as np
import polars as pl
import duckdb
import logging
from rich.logging import RichHandler


# ---- Logging (clean in Jupyter) ----
def get_logger(name: str = "etl_mini"):

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = RichHandler(
        rich_tracebacks=True, show_time=True, show_level=True, show_path=False
    )
    formatter = logging.Formatter("%(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


log = get_logger()

HEADERS = ["date", "time", "price", "bid", "ask", "size"]

POLARS_SCHEMA = {
    "date": pl.Utf8,
    "time": pl.Utf8,
    "price": pl.Float64,
    "bid": pl.Float64,
    "ask": pl.Float64,
    "size": pl.Int64,
}

KIBOT_URL = "https://api.kibot.com/?action=history&symbol=WDC&interval=tickbidask&bp=1&user=guest"


@dataclass(frozen=True)
class ParseSpec:
    tz_local: str = "America/New_York"
    tz_target: str = "UTC"
    ts_format: str = "%m/%d/%Y %H:%M:%S"
    partition_cols: tuple[str, ...] = ("year", "month")
    columns: tuple[str, ...] = tuple(HEADERS)
    dtypes: dict = (
        None  # we'll fill in __post_init__-like below (dataclass frozen hack)
    )

    def to_dict(self) -> dict:
        d = {
            "tz_local": self.tz_local,
            "tz_target": self.tz_target,
            "ts_format": self.ts_format,
            "partition_cols": list(self.partition_cols),
            "columns": list(self.columns),
            "dtypes": {k: str(v) for k, v in POLARS_SCHEMA.items()},
        }
        return d


PARSE_SPEC = ParseSpec()


def file_fingerprint(path: Path) -> dict:
    st = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def spec_hash(spec: ParseSpec) -> str:
    payload = json.dumps(spec.to_dict(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def ensure_source_csv(
    csv_path: Path,
) -> None:
    """
    Ensure source CSV exists. If missing, print a friendly message and optionally generate a synthetic CSV.
    """
    if csv_path.exists():
        return

    log.error(
        f"Source dataset not found: {csv_path}\n"
        f"Expected a CSV with no headers and columns: {HEADERS}\n"
        f"You can download it from Kibot:\n  {KIBOT_URL}\n"
    )


def parquet_dataset_ok(parquet_dir: Path) -> Optional[dict]:
    """
    Returns manifest dict if dataset exists and looks complete, else None.
    """
    manifest_path = parquet_dir / "manifest.json"
    success_path = parquet_dir / "_SUCCESS"

    if not (manifest_path.exists() and success_path.exists()):
        return None

    files = list(parquet_dir.rglob("*.parquet"))
    if not files:
        return None

    try:
        return json.loads(manifest_path.read_text())
    except Exception:
        return None


def write_manifest(parquet_dir: Path, manifest: dict) -> None:
    (parquet_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    (parquet_dir / "_SUCCESS").write_text("ok\n")


def build_parquet_dataset_from_csv(
    *,
    csv_path: Path,
    parquet_dir: Path,
    spec: ParseSpec = PARSE_SPEC,
) -> None:

    parquet_dir.mkdir(parents=True, exist_ok=True)

    lf = (
        pl.scan_csv(
            csv_path,
            has_header=False,
            new_columns=list(HEADERS),
            separator=",",
            schema=POLARS_SCHEMA,
        )
        .with_columns(
            pl.concat_str([pl.col("date"), pl.lit(" "), pl.col("time")])
            .str.strptime(pl.Datetime, spec.ts_format)
            .dt.replace_time_zone(spec.tz_local)
            .dt.convert_time_zone(spec.tz_target)
            .alias("ts")
        )
        .with_columns(
            pl.col("ts").dt.year().alias("year"),
            pl.col("ts").dt.month().alias("month"),
        )
        .drop(["date", "time"])
    )

    df = lf.collect(engine="streaming")

    table = df.to_arrow()
    ds.write_dataset(
        table,
        base_dir=str(parquet_dir),
        format="parquet",
        partitioning=list(spec.partition_cols),
        partitioning_flavor="hive",
        existing_data_behavior="delete_matching",
    )


def ensure_parquet_dataset(
    *,
    csv_path: Path,
    parquet_root: Path,
    spec: ParseSpec = PARSE_SPEC,
) -> Path:

    src_fp = file_fingerprint(csv_path)
    build = spec_hash(spec)
    src_key = hashlib.sha256(
        json.dumps(src_fp, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    dataset_dir = parquet_root / f"src={src_key}" / f"build={build}"

    existing = parquet_dataset_ok(dataset_dir)
    if existing is not None:
        log.info(f"Using existing parquet dataset: {dataset_dir}")
        return dataset_dir

    log.info(f"Building parquet dataset: {dataset_dir}")
    tmp_dir = dataset_dir.with_name(dataset_dir.name + f".tmp-{os.getpid()}")
    if tmp_dir.exists():
        # stale from a prior crash; just remove it (demo-grade)
        import shutil

        shutil.rmtree(tmp_dir)

    tmp_dir.mkdir(parents=True, exist_ok=True)

    build_parquet_dataset_from_csv(csv_path=csv_path, parquet_dir=tmp_dir, spec=spec)

    manifest = {
        "source": src_fp,
        "parse_spec": spec.to_dict(),
        "dataset": {
            "path": str(dataset_dir.resolve()),
            "partitioning": list(spec.partition_cols),
        },
    }
    write_manifest(tmp_dir, manifest)

    dataset_dir.parent.mkdir(parents=True, exist_ok=True)
    if dataset_dir.exists():
        # someone else built it; discard tmp
        import shutil

        shutil.rmtree(tmp_dir)
    else:
        tmp_dir.rename(dataset_dir)

    log.info("Parquet dataset ready.")
    return dataset_dir
