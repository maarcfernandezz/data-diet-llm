"""Per-document text features used both for the minable view and the metric.

Reads  data/samples/*.jsonl  and writes  data/features.parquet.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import zlib
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
OUT = Path(__file__).resolve().parents[1] / "data" / "features.parquet"

WORD_RE = re.compile(r"\w+", re.UNICODE)


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = Counter(data)
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def zlib_ratio(data: bytes) -> float:
    if not data:
        return 1.0
    compressed = zlib.compress(data, level=6)
    return len(compressed) / len(data)


def document_features(text: str) -> dict:
    data = text.encode("utf-8", errors="ignore")
    words = WORD_RE.findall(text.lower())
    n_tokens = len(words)
    uniq = len(set(words))
    avg_len = (sum(len(w) for w in words) / n_tokens) if n_tokens else 0.0
    return {
        "entropy": shannon_entropy(data),
        "zlib_ratio": zlib_ratio(data),
        "avg_word_len": avg_len,
        "type_token_ratio": (uniq / n_tokens) if n_tokens else 0.0,
        "doc_len_tokens": n_tokens,
        "doc_len_bytes": len(data),
    }


def featurize_diet(diet: str, path: Path) -> pd.DataFrame:
    rows: list[dict] = []
    t0 = time.perf_counter()
    with path.open() as fh:
        for line in tqdm(fh, desc=f"features:{diet}"):
            rec = json.loads(line)
            feats = document_features(rec["text"])
            feats["diet"] = diet
            feats["text"] = rec["text"]
            rows.append(feats)
    elapsed = time.perf_counter() - t0
    print(f"  {diet}: {len(rows)} docs in {elapsed:.1f}s")
    df = pd.DataFrame(rows)
    df.attrs["featurize_seconds"] = elapsed
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diet", default="all")
    args = ap.parse_args()

    diets = ["random", "filtered", "cosmopedia"] if args.diet == "all" else [args.diet]
    frames = []
    timings: dict[str, float] = {}
    for d in diets:
        path = SAMPLES / f"{d}.jsonl"
        if not path.exists():
            print(f"skip {d}: {path} not found (run sample_corpora.py first)")
            continue
        df = featurize_diet(d, path)
        timings[d] = df.attrs["featurize_seconds"]
        frames.append(df)

    if not frames:
        return
    out = pd.concat(frames, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False)

    meta_path = OUT.with_suffix(".timings.json")
    meta_path.write_text(json.dumps(timings, indent=2))
    print(f"Wrote {OUT} — {len(out)} rows; timings -> {meta_path}")


if __name__ == "__main__":
    main()
