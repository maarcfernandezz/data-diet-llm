"""The Data Efficiency Metric, as specified in the DATA-DIET brief.

    Density(doc)    = Entropy(doc) / zlib_ratio(doc)
    LossReduction   = ppl_random_mean - ppl_diet_mean      # versus random baseline
    ProcessTime     = wall-clock seconds to featurize the diet (loaded from timings)
    Efficiency      = LossReduction / (mean_Density * ProcessTime)

Also exposes single-corpus scoring for the Streamlit mockup.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data"
IN = ROOT / "features_ppl.parquet"
FEAT_TIMINGS = ROOT / "features.timings.json"
PPL_TIMINGS = ROOT / "perplexity.timings.json"
OUT = ROOT / "efficiency.json"

BASELINE_DIET = "random"


@dataclass
class DietScore:
    diet: str
    mean_density: float
    mean_ppl: float
    loss_reduction: float
    process_seconds: float
    efficiency: float


def density(entropy: pd.Series, zlib_r: pd.Series) -> pd.Series:
    # entropy ≤ 8 (bytes); zlib_ratio ∈ (0,1]. Higher = richer text.
    return entropy / zlib_r.clip(lower=1e-6)


def load_timings() -> dict[str, float]:
    times: dict[str, float] = {}
    for path in (FEAT_TIMINGS, PPL_TIMINGS):
        if path.exists():
            for k, v in json.loads(path.read_text()).items():
                times[k] = times.get(k, 0.0) + float(v)
    return times


def score_diets(df: pd.DataFrame, timings: dict[str, float]) -> list[DietScore]:
    df = df.copy()
    df["density"] = density(df["entropy"], df["zlib_ratio"])
    baseline_ppl = df.loc[df["diet"] == BASELINE_DIET, "ppl"].mean()

    out: list[DietScore] = []
    for diet, sub in df.groupby("diet"):
        mean_ppl = sub["ppl"].mean()
        mean_density = sub["density"].mean()
        seconds = timings.get(str(diet), float("nan"))
        loss_red = baseline_ppl - mean_ppl
        denom = mean_density * seconds if seconds and not np.isnan(seconds) else float("nan")
        eff = loss_red / denom if denom else float("nan")
        out.append(
            DietScore(
                diet=str(diet),
                mean_density=float(mean_density),
                mean_ppl=float(mean_ppl),
                loss_reduction=float(loss_red),
                process_seconds=float(seconds) if seconds is not None else float("nan"),
                efficiency=float(eff),
            )
        )
    return sorted(out, key=lambda x: -x.efficiency if not np.isnan(x.efficiency) else 0)


def main() -> None:
    df = pd.read_parquet(IN)
    timings = load_timings()
    scores = score_diets(df, timings)

    payload = {"baseline": BASELINE_DIET, "scores": [asdict(s) for s in scores]}
    OUT.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {OUT}")
    for s in scores:
        print(f"  {s.diet:12s}  density={s.mean_density:6.3f}  ppl={s.mean_ppl:7.2f}  "
              f"Δloss={s.loss_reduction:+.2f}  t={s.process_seconds:7.1f}s  "
              f"efficiency={s.efficiency:+.4e}")


if __name__ == "__main__":
    main()
