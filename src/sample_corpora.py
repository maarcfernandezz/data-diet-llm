"""Stream small text samples from HuggingFace for three 'data diets'.

Outputs (one JSONL per diet, 2000 docs each by default):
    data/samples/random.jsonl       — FineWeb random web (low-to-mixed quality)
    data/samples/filtered.jsonl     — FineWeb-Edu (educational-quality filter)
    data/samples/cosmopedia.jsonl   — HuggingFaceTB/cosmopedia synthetic

Why these: FineWeb and FineWeb-Edu are HuggingFace's successors to RedPajama-v2
with the same intent but served as plain parquet (no legacy loading script) so
they work with `datasets` v4. FineWeb-Edu is the quality-filtered counterpart
of FineWeb — the classic "filtered vs random" pairing the assignment requires.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"

CONFIGS = {
    "random":     {"repo": "HuggingFaceFW/fineweb",     "name": "sample-10BT", "split": "train"},
    "filtered":   {"repo": "HuggingFaceFW/fineweb-edu", "name": "sample-10BT", "split": "train"},
    "cosmopedia": {"repo": "HuggingFaceTB/cosmopedia",  "name": "web_samples_v2", "split": "train"},
}


def _write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect(diet: str, n: int) -> list[dict]:
    cfg = CONFIGS[diet]
    ds = load_dataset(cfg["repo"], name=cfg["name"], split=cfg["split"], streaming=True)
    out: list[dict] = []
    pbar = tqdm(total=n, desc=diet)
    for row in ds:
        text = row.get("text") or ""
        if len(text) < 200:
            continue
        out.append({"text": text[:8000], "source": cfg["repo"]})
        pbar.update(1)
        if len(out) >= n:
            break
    pbar.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000, help="docs per diet")
    ap.add_argument("--diet", choices=[*CONFIGS, "all"], default="all")
    args = ap.parse_args()

    diets = list(CONFIGS) if args.diet == "all" else [args.diet]
    for d in diets:
        _write_jsonl(collect(d, args.n), OUT_DIR / f"{d}.jsonl")

    for p in sorted(OUT_DIR.glob("*.jsonl")):
        lines = sum(1 for _ in p.open())
        size_mb = p.stat().st_size / 1e6
        print(f"{p.name}: {lines} docs, {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
