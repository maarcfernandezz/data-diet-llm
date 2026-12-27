# DATA-DIET — Quality vs. quantity in LLM training data

Can cheap, model-free text statistics tell a curated LLM training corpus apart from raw web text?
This project samples three "data diets", computes six fast features per document, trains a
classifier to recover the source diet, and proposes a **Data Efficiency Metric** plus a Streamlit
tool that scores any corpus in minutes on a laptop CPU.

*University project (Data Science degree, UPV · Proyecto III, 2026) — team work.*

![Feature distributions by diet](docs/figures/fig_feature_dists.png)

## The three diets (2,000 documents each)

| Diet | Source | Role |
|---|---|---|
| `random` | FineWeb (`sample-10BT`) | Unfiltered web crawl, control baseline |
| `filtered` | FineWeb-Edu | Same crawl after an educational-quality classifier |
| `cosmopedia` | Cosmopedia (`web_samples_v2`) | Fully synthetic, tutorial-style text |

They span two quality axes: **curation** (random vs filtered, same source) and **origin** (web vs synthetic).
Context for the "data wall" comes from the Epoch AI database of notable models.

## Features

`entropy` (byte-level Shannon entropy) · `zlib_ratio` (compressibility) · `avg_word_len` ·
`type_token_ratio` · `doc_len_tokens` · `token_loss` (mean per-token loss under `distilgpt2`).

## Results

| Model (5-fold stratified CV, GridSearchCV) | Macro-F1 |
|---|---|
| Logistic Regression | 0.753 |
| **Random Forest** | **0.786** (95% CI 0.776–0.796) |

- Cosmopedia is almost perfectly separable (F1 0.96); most errors are random ↔ filtered.
- `avg_word_len` and `type_token_ratio` are the most informative features, and both take under a millisecond to compute.
- A PLS-DA analysis shows that the first latent component separates synthetic from web text rather than giving a single quality ordering.

<p float="left">
  <img src="docs/figures/fig_confusion_annotated.png" width="45%"/>
  <img src="docs/figures/fig_feature_importance.png" width="45%"/>
</p>

### Known issue

In the original pipeline, `src/perplexity.py` collected losses in alphabetical diet order and wrote
them back in file order. As a result, `token_loss` values ended up attached to documents of a different diet.
This is fixed here (losses are now stored by row index). The perplexity and efficiency
figures in `docs/report.pdf` and `data/efficiency.json` predate the fix and must be regenerated
by re-running steps 4–5 below before they are reported. The classifier scores above also use
`token_loss` as one of six features.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Epoch AI CSVs -> data/raw/ (download from epoch.ai/data)
python src/load_epoch.py
python src/sample_corpora.py      # 2. stream 2,000 docs per diet from Hugging Face
python src/features.py            # 3. per-document features
python src/perplexity.py          # 4. distilgpt2 loss (~10–15 min on CPU)
python src/efficiency.py          # 5. Data Efficiency Metric -> data/efficiency.json

streamlit run app/streamlit_app.py
```

Notebooks in `notebooks/` (EDA, minable view, models and evaluation) produce the figures in `docs/figures/`.
Raw data and samples are not committed; the scripts download them.

## Structure

```
src/        data pipeline (load, sample, featurize, perplexity, metric)
notebooks/  01 EDA · 02 minable view · 03 models and evaluation
app/        Streamlit scoring tool
data/       small derived artifacts (minable view, metric output)
docs/       report and figures
```

## Stack

Python · pandas · scikit-learn · Hugging Face `datasets` / `transformers` · PyTorch · Streamlit · matplotlib
