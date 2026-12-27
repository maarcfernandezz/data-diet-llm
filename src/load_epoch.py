"""Load, clean and merge the three Epoch AI CSVs into a single tidy parquet.

Columns kept (normalised):
    model, organization, publication_date, domain, task,
    parameters, training_compute_flop, dataset_size, training_dataset_name,
    country, frontier, accessibility, source_csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = Path(__file__).resolve().parents[1] / "data" / "epoch_merged.parquet"

COMMON = {
    "Model": "model",
    "Organization": "organization",
    "Publication date": "publication_date",
    "Domain": "domain",
    "Task": "task",
    "Parameters": "parameters",
    "Training compute (FLOP)": "training_compute_flop",
    "Training dataset size (total)": "dataset_size",
    "Training dataset": "training_dataset_name",
    "Country (of organization)": "country",
    "Frontier model": "frontier",
    "Model accessibility": "accessibility",
}


def _load_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    keep = {c: COMMON[c] for c in COMMON if c in df.columns}
    df = df[list(keep)].rename(columns=keep).copy()
    df["source_csv"] = path.name
    return df


def load_and_merge() -> pd.DataFrame:
    parts = [_load_one(p) for p in sorted(RAW.glob("*.csv"))]
    df = pd.concat(parts, ignore_index=True)

    df["publication_date"] = pd.to_datetime(df["publication_date"], errors="coerce")
    for col in ("parameters", "training_compute_flop", "dataset_size"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["model"] = df["model"].astype(str).str.strip()
    df = df.sort_values(
        ["model", "dataset_size", "training_compute_flop"],
        ascending=[True, False, False],
        na_position="last",
    )
    df = df.drop_duplicates("model", keep="first").reset_index(drop=True)

    df["year"] = df["publication_date"].dt.year
    df["log_dataset_size"] = np.log10(df["dataset_size"].where(df["dataset_size"] > 0))
    df["log_training_compute_flop"] = np.log10(
        df["training_compute_flop"].where(df["training_compute_flop"] > 0)
    )
    return df


def main() -> None:
    df = load_and_merge()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Wrote {OUT} — {len(df):,} rows, {df.shape[1]} cols")
    print(df[["model", "year", "dataset_size", "training_compute_flop"]].head(10))


if __name__ == "__main__":
    main()
