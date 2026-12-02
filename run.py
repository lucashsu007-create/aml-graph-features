"""Pipeline entry point: `python run.py <stage>` or `python run.py all`.

Stages read config.yaml, cache intermediate parquet under data/interim/, and write
results/ and figures/.
"""

from __future__ import annotations

import argparse
import sys
import time

from amlgraph.config import load_config


def stage_data(cfg: dict) -> None:
    from amlgraph.data import download, load_transactions
    from amlgraph.profile import profile

    download(cfg)
    load_transactions(cfg)
    print(profile(cfg))


def stage_features(cfg: dict) -> None:
    import polars as pl

    from amlgraph.features import build_features, summary

    df = build_features(cfg)
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print(summary(df))


STAGES = {
    "data": stage_data,
    "features": stage_features,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for name in STAGES if args.stage == "all" else [args.stage]:
        t0 = time.time()
        print(f"== {name}", flush=True)
        STAGES[name](cfg)
        print(f"== {name} done in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
