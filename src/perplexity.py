"""Compute mean per-token loss (log-perplexity) for each document with distilgpt2.

Reads  data/features.parquet, adds a `ppl` column, writes  data/features_ppl.parquet.

Runs on CPU in roughly 8–15 min for 6000 short docs with distilgpt2.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

IN = Path(__file__).resolve().parents[1] / "data" / "features.parquet"
OUT = Path(__file__).resolve().parents[1] / "data" / "features_ppl.parquet"
TIMINGS = Path(__file__).resolve().parents[1] / "data" / "perplexity.timings.json"


@torch.no_grad()
def mean_token_loss(text: str, model, tok, max_tokens: int) -> float:
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_tokens)
    if enc["input_ids"].shape[1] < 2:
        return float("nan")
    out = model(**enc, labels=enc["input_ids"])
    return float(out.loss.item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="smoke-test subset size")
    args = ap.parse_args()

    df = pd.read_parquet(IN)
    if args.limit:
        df = df.groupby("diet").head(args.limit).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()

    # Losses are stored by row index: groupby() iterates diets alphabetically,
    # which differs from the row order of features.parquet.
    losses = pd.Series(index=df.index, dtype=float)
    timings: dict[str, float] = {}
    for diet, sub in df.groupby("diet"):
        t0 = time.perf_counter()
        for idx, text in tqdm(sub["text"].items(), total=len(sub), desc=f"ppl:{diet}"):
            losses.at[idx] = mean_token_loss(text, model, tok, args.max_tokens)
        timings[str(diet)] = time.perf_counter() - t0

    df["token_loss"] = losses
    df["ppl"] = df["token_loss"].apply(lambda x: math.exp(x) if pd.notna(x) else float("nan"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["text"]).to_parquet(OUT, index=False)
    TIMINGS.write_text(json.dumps(timings, indent=2))

    print(f"Wrote {OUT} — {len(df)} rows")
    print(df.groupby("diet")[["token_loss", "ppl"]].mean())


if __name__ == "__main__":
    main()
