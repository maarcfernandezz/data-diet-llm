"""Data Diet — corpus scorer.

Scores uploaded text with a Random Forest trained on 5 model-free features
(no distilgpt2 needed). Shows which training diet the corpus most resembles
and how its density compares to the three reference diets.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.features import document_features  # noqa: E402

FEAT_COLS = ["entropy", "zlib_ratio", "avg_word_len", "type_token_ratio", "doc_len_tokens"]
ZLIB_CLIP = 0.30

DIET_COLORS  = {"cosmopedia": "#e67e22", "filtered": "#27ae60", "random": "#95a5a6"}
DIET_LABELS  = {
    "filtered":   "Quality-filtered web (FineWeb-Edu)",
    "cosmopedia": "Synthetic text (Cosmopedia)",
    "random":     "Raw web crawl (FineWeb)",
}
DIET_ORDER = ["filtered", "cosmopedia", "random"]

st.set_page_config(page_title="Data Diet scorer", layout="wide")
st.title("Data Diet — corpus scorer")
st.caption(
    "Upload or paste text to see which LLM training diet it most resembles. "
    "Scored with a Random Forest on 5 model-free features — no GPU required."
)


# ── cached resources ──────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Training classifier on reference data…")
def load_classifier() -> tuple[RandomForestClassifier, list[str]]:
    mv = pd.read_parquet(ROOT / "data" / "minable_view.parquet").dropna()
    X = mv[FEAT_COLS].values
    y = mv["diet"].values
    rf = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    return rf, list(rf.classes_)


@st.cache_data
def reference_densities() -> dict[str, float]:
    mv = pd.read_parquet(ROOT / "data" / "minable_view.parquet").dropna()
    mv["density"] = mv["entropy"] / mv["zlib_ratio"].clip(lower=ZLIB_CLIP)
    return mv.groupby("diet")["density"].mean().to_dict()


# ── scoring ───────────────────────────────────────────────────────────────────

def score_corpus(docs: list[str]) -> dict:
    t0 = time.perf_counter()
    feats = [document_features(d) for d in docs]
    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(feats)
    df["density"] = df["entropy"] / df["zlib_ratio"].clip(lower=ZLIB_CLIP)
    return {
        "features": df[FEAT_COLS].copy(),
        "mean_density": float(df["density"].mean()),
        "n_docs": len(docs),
        "seconds": elapsed,
    }


# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Input")
    up     = st.file_uploader("Upload a .txt file", type=["txt"])
    pasted = st.text_area("…or paste text", height=200)
    split  = st.checkbox("Split on blank lines into docs", value=True)
    run    = st.button("Score", type="primary")

docs: list[str] = []
if run:
    raw = ""
    if up is not None:
        raw = up.read().decode("utf-8", errors="ignore")
    elif pasted.strip():
        raw = pasted
    if raw:
        docs = [d for d in raw.split("\n\n") if len(d.strip()) > 100] if split else [raw]
    if not docs:
        st.warning("Paste or upload at least 100 characters of text.")

# ── results ───────────────────────────────────────────────────────────────────

if docs:
    rf, classes = load_classifier()

    with st.spinner(f"Scoring {len(docs)} doc(s)…"):
        result = score_corpus(docs)

    X_user    = result["features"].values
    proba     = rf.predict_proba(X_user)       # (n_docs, n_classes)
    mean_prob = proba.mean(axis=0)             # average probability per diet
    diet_prob = dict(zip(classes, mean_prob))
    top_diet  = max(diet_prob, key=diet_prob.get)
    top_conf  = diet_prob[top_diet]

    # ── metric cards ─────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("Most likely diet", DIET_LABELS[top_diet].split("(")[0].strip(),
                delta=f"{top_conf:.0%} confidence")
    col2.metric("Mean density", f"{result['mean_density']:.2f}")
    col3.metric("Docs scored", result["n_docs"])

    if result["n_docs"] == 1:
        st.caption(
            "Tip: single-document results are noisy. Score 20+ documents "
            "for a reliable signal."
        )

    # ── RF probability chart ──────────────────────────────────────────────────
    st.subheader("Diet resemblance")

    ordered = [d for d in DIET_ORDER if d in diet_prob]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    bars = ax.barh(
        [DIET_LABELS[d] for d in ordered],
        [diet_prob[d] for d in ordered],
        color=[DIET_COLORS[d] for d in ordered],
        height=0.5,
        edgecolor="white",
    )
    for bar, diet in zip(bars, ordered):
        pct = diet_prob[diet]
        ax.text(
            bar.get_width() + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{pct:.1%}",
            va="center", fontsize=11, fontweight="bold",
            color=DIET_COLORS[diet],
        )
    ax.set_xlim(0, 1.20)
    ax.set_xlabel("Mean probability across scored docs", fontsize=9)
    ax.set_title("Which training diet does your corpus most resemble?",
                 fontsize=11, fontweight="bold")
    ax.axvline(1 / len(classes), color="#cccccc", linestyle="--",
               linewidth=1, label=f"Random baseline ({1/len(classes):.0%})")
    ax.legend(fontsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # per-doc breakdown when multiple docs
    if result["n_docs"] > 1:
        preds = rf.predict(X_user)
        counts = pd.Series(preds).value_counts()
        parts = [f"{counts.get(d, 0)} {d}" for d in DIET_ORDER if d in counts]
        st.caption(f"Per-document predictions: {' · '.join(parts)}")

    # ── density comparison ────────────────────────────────────────────────────
    with st.expander("Density comparison vs reference diets"):
        ref_dens = reference_densities()
        all_vals = [result["mean_density"]] + [ref_dens.get(d, 0) for d in DIET_ORDER]
        labels   = ["your corpus"] + [DIET_LABELS[d].split("(")[0].strip() for d in DIET_ORDER]
        colors   = ["#2980b9"] + [DIET_COLORS[d] for d in DIET_ORDER]

        fig2, ax2 = plt.subplots(figsize=(7, 3.5))
        bars2 = ax2.bar(labels, all_vals, color=colors, width=0.5, edgecolor="white")
        for bar, val in zip(bars2, all_vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold",
            )
        best_val = max(ref_dens.values())
        ax2.axhline(best_val, color="#27ae60", linestyle="--", linewidth=1.2,
                    label=f"Best reference = {best_val:.2f}")
        ymin = min(all_vals) * 0.93
        ax2.set_ylim(ymin, max(all_vals) * 1.15)
        ax2.set_ylabel("Mean density (entropy / zlib_ratio)", fontsize=9)
        ax2.set_title("Density vs reference diets (zoomed)", fontsize=11)
        ax2.legend(fontsize=9)
        ax2.spines[["top", "right"]].set_visible(False)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    # ── verdict ───────────────────────────────────────────────────────────────
    st.subheader("Verdict")

    ref_dens     = reference_densities()
    random_floor = ref_dens.get("random", 8.78)
    CONF_THRESH  = 0.60

    if result["mean_density"] < random_floor:
        # density below the worst reference diet — hard override regardless of RF
        st.error(
            f"**Low-yield corpus** — density {result['mean_density']:.2f} is below the "
            f"random web crawl baseline ({random_floor:.2f}). High noise likely; "
            f"quality filtering strongly recommended."
        )
    elif top_conf >= CONF_THRESH:
        # RF is confident — trust its prediction
        if top_diet == "filtered":
            st.success(
                f"**High-yield corpus** — {top_conf:.0%} resemblance to quality-filtered "
                f"web text. Suitable for LLM pre-training as-is."
            )
        elif top_diet == "cosmopedia":
            st.info(
                f"**Synthetic-style corpus** — {top_conf:.0%} resemblance to Cosmopedia. "
                f"Good density but stylistically narrow; avoid using exclusively "
                f"to prevent model collapse."
            )
        else:
            st.error(
                f"**Low-yield corpus** — {top_conf:.0%} resemblance to raw web crawl. "
                f"Quality filtering strongly recommended before LLM pre-training."
            )
    else:
        # low confidence — don't force a label, show both signals
        st.warning(
            f"**Uncertain** — the classifier is not confident enough to assign a clear "
            f"diet label (top: {top_diet} at {top_conf:.0%}). "
            f"Density {result['mean_density']:.2f} is above the random baseline "
            f"({random_floor:.2f}), suggesting the corpus is not garbage — but score "
            f"more documents for a reliable verdict."
        )
