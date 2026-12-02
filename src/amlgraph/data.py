"""Download the two Kaggle files, load the CSV with explicit dtypes, cache as parquet."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import polars as pl

from .config import cfg_path

# The CSV header repeats "Account" for sender and receiver, so we name columns ourselves.
RAW_SCHEMA = {
    "ts": pl.String,
    "from_bank": pl.String,
    "from_acct": pl.String,
    "to_bank": pl.String,
    "to_acct": pl.String,
    "amt_recv": pl.Float64,
    "cur_recv": pl.String,
    "amt_paid": pl.Float64,
    "cur_paid": pl.String,
    "pay_format": pl.String,
    "is_laundering": pl.Int8,
}
TS_FORMAT = "%Y/%m/%d %H:%M"


def _extract_member(zip_path: Path, member: str, dest: Path) -> None:
    """Extract one expected member by name (no path from the archive is trusted)."""
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        match = [n for n in names if Path(n).name == member]
        if len(match) != 1:
            raise RuntimeError(f"{zip_path.name}: expected one '{member}', found {names}")
        with zf.open(match[0]) as src, open(dest, "wb") as out:
            while chunk := src.read(1 << 20):
                out.write(chunk)
    zip_path.unlink()


def download(cfg: dict) -> None:
    raw = cfg_path(cfg, "raw")
    for name in (cfg["data"]["trans_file"], cfg["data"]["patterns_file"]):
        target = raw / name
        if target.exists():
            continue
        subprocess.run(
            ["kaggle", "datasets", "download", cfg["data"]["kaggle_dataset"],
             "-f", name, "-p", str(raw), "-q"],
            check=True,
        )
        zipped = raw / f"{name}.zip"
        if zipped.exists():
            _extract_member(zipped, name, target)
        if not target.exists():
            raise RuntimeError(f"download of {name} did not produce {target}")


def parse_transactions(df: pl.DataFrame) -> pl.DataFrame:
    """Typed columns from the raw string frame. Bank IDs become integers (strict cast,
    so a non-numeric ID fails loudly); accounts stay strings."""
    return df.with_columns(
        pl.col("ts").str.strptime(pl.Datetime("us"), TS_FORMAT, strict=True),
        pl.col("from_bank").cast(pl.Int32, strict=True),
        pl.col("to_bank").cast(pl.Int32, strict=True),
    )


def load_transactions(cfg: dict) -> pl.DataFrame:
    """Raw CSV -> typed parquet (cached). Adds txn_id = row number in the CSV."""
    out = cfg_path(cfg, "interim") / "transactions.parquet"
    if out.exists():
        return pl.read_parquet(out)
    src = cfg_path(cfg, "raw") / cfg["data"]["trans_file"]
    df = pl.read_csv(src, has_header=False, skip_rows=1, schema=RAW_SCHEMA)
    df = parse_transactions(df).with_row_index("txn_id")
    df.write_parquet(out)
    return df


def load_raw_strings(cfg: dict) -> pl.DataFrame:
    """The CSV with every ID as a string (used only by the profile to check ID formats)."""
    src = cfg_path(cfg, "raw") / cfg["data"]["trans_file"]
    return pl.read_csv(src, has_header=False, skip_rows=1, schema=RAW_SCHEMA,
                       columns=["from_bank", "to_bank"])
