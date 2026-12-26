"""Backtest the XGBoost baseline against the new ensemble (2023-2026) and predict the 2027 Top 10.

Reads the saved CSVs in data/ only; writes outputs/model_comparison_2027.json and
outputs/predictions_2027_top10.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from box_office_features import PANDEMIC_YEARS, build_features, load_all_films
from box_office_models import (
    TOP_K, baseline_columns, evaluate, fit_baseline, fit_ensemble, pandemic_weights, recency_weights, top_k_titles,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
VALIDATION_YEARS = [2023, 2024, 2025, 2026]
FORECAST_YEAR = 2027

SELECTED_MODEL = "v2_blend_913bd8a/exp_hl10"  # run_shootout.py blend + decay picked by run_recency_decay_ablation.py
RECENCY_SCHEME = "exp_hl10"  # outputs/recency_decay_ablation_2027.json, selection_decision
FEATURE_TIER = "tmdb_v2"

MODEL_DESCRIPTION = (
    "Rank-blend ensemble: LightGBM LambdaRank (NDCG@10, one query per release year) plus CatBoost, "
    "LightGBM, XGBoost and Ridge log1p-revenue regressors, trained on 115 leakage-free tmdb_v2 features (log_budget excluded: zero TMDB budget input) covering franchise, "
    "distributor, cast, calendar, genre, release-window competition and prior-year market features. "
    "Pandemic years 2020-2021 are down-weighted to 0.3 and training years decay exponentially with a 10-year "
    "half-life (weight 0.5 ** ((Y-1-year)/10), so the latest training year counts 1.0). The ranking score is the standardized mean "
    "regressor log prediction plus 3.0 times the standardized ranker score; predicted revenue is "
    "expm1 of the mean regressor log prediction. Blank BOM distributors on the 2027 calendar are resolved from "
    "the primary TMDB production company (history keeps its BOM distributors)."
)
BASELINE_DESCRIPTION = (
    "Last year's XGBoost regressor on log1p domestic revenue (n_estimators=300, max_depth=4, "
    "learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, median imputation, pandemic years "
    "weighted 0.3) using the baseline feature set: calendar, genre, studio, sequel/title flags, "
    "franchise prior revenue and cast prior revenue, with no distributor, competition or market features. "
    "The repo's per-fold grid search was replaced by these fixed settings."
)
DATA_SOURCES = [
    "data/dataset_domestic_processed.csv (2010-2025 history)",
    "data/bom_2026_actuals.csv (Box Office Mojo 2026 yearly chart joined to the 2026 release calendar)",
    "data/slate_2027.csv (Box Office Mojo 2027 release calendar, wide releases)",
]


def fold_split(films: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features are rebuilt from films released up to ``year`` so the fold sees nothing later."""
    visible = films[films["year"] <= year]
    fold_features = build_features(visible, tier=FEATURE_TIER)
    return visible, fold_features.loc[visible.index]


def active_features(films: pd.DataFrame, year: int) -> pd.DataFrame:
    """Default-model features for films up to ``year``: tmdb_v2 without log_budget (115 columns, no TMDB budget)."""
    _, features = fold_split(films, year)
    return features.drop(columns=["log_budget"])


def run_fold(films: pd.DataFrame, year: int) -> dict:
    visible = films[films["year"] <= year]
    features = active_features(films, year)
    train_mask = (visible["year"] < year).to_numpy()
    eval_mask = (visible["year"] == year).to_numpy()
    train, evaluation = visible[train_mask], visible[eval_mask]
    baseline_weights = pandemic_weights(train["year"], PANDEMIC_YEARS)
    weights = recency_weights(train["year"], year, PANDEMIC_YEARS, RECENCY_SCHEME)
    y = train["log_revenue"]
    base_cols = baseline_columns(list(features.columns))

    predict_baseline = fit_baseline(features.loc[train.index, base_cols], y, baseline_weights)
    baseline_log = predict_baseline(features.loc[evaluation.index, base_cols])
    score, predict_log = fit_ensemble(features.loc[train.index], y, train["year"], weights)
    new_log = predict_log(features.loc[evaluation.index])
    new_score = score(features.loc[evaluation.index])

    train_max_year = int(train["year"].max())
    args = (evaluation["title"].reset_index(drop=True), evaluation["domestic_revenue"].reset_index(drop=True))
    return {
        "baseline": evaluate(*args, baseline_log, baseline_log, train_max_year),
        "new_model": evaluate(*args, new_score, new_log, train_max_year),
    }


def summarize(per_year: dict[str, dict]) -> dict:
    summary = {}
    for model in ("baseline", "new_model"):
        runs = [fold[model] for fold in per_year.values()]
        summary[model] = {
            "mean_top10_hits": float(np.mean([r["top10_hits"] for r in runs])),
            "mean_ndcg_at_10": float(np.mean([r["ndcg_at_10"] for r in runs])),
            "mean_spearman": float(np.mean([r["spearman"] for r in runs])),
            "mean_log_rmse": float(np.mean([r["log_rmse"] for r in runs])),
        }
    return summary


def predict_forecast_year(films: pd.DataFrame) -> pd.DataFrame:
    features = active_features(films, FORECAST_YEAR)
    train = films[films["year"] < FORECAST_YEAR]
    slate = films[films["year"] == FORECAST_YEAR]
    weights = recency_weights(train["year"], FORECAST_YEAR, PANDEMIC_YEARS, RECENCY_SCHEME)
    score, predict_log = fit_ensemble(features.loc[train.index], train["log_revenue"], train["year"], weights)
    scores = score(features.loc[slate.index])
    predicted = np.expm1(predict_log(features.loc[slate.index]))
    ranked = slate.assign(score=scores, predicted_domestic_revenue=predicted)
    top = ranked.sort_values("score", ascending=False, kind="stable").head(TOP_K).reset_index(drop=True)
    top.insert(0, "rank", range(1, TOP_K + 1))
    top["release_date"] = top["release_date"].dt.strftime("%Y-%m-%d")
    top["predicted_domestic_revenue"] = top["predicted_domestic_revenue"].round(0)
    top["score"] = top["score"].round(6)
    return top[["rank", "title", "release_date", "distributor", "predicted_domestic_revenue", "score"]]


def main() -> None:
    films = load_all_films()
    per_year = {str(year): run_fold(films, year) for year in VALIDATION_YEARS}
    predictions = predict_forecast_year(films)
    OUTPUT_DIR.mkdir(exist_ok=True)
    predictions.to_csv(OUTPUT_DIR / "predictions_2027_top10.csv", index=False)
    comparison = {
        "selected_model": SELECTED_MODEL,
        "feature_tier": FEATURE_TIER,
        "model_description": MODEL_DESCRIPTION,
        "baseline_description": BASELINE_DESCRIPTION,
        "data_sources": DATA_SOURCES,
        "validation_years": VALIDATION_YEARS,
        "feature_columns": list(active_features(films, FORECAST_YEAR).columns),
        "per_year": per_year,
        "summary": summarize(per_year),
        "predictions_2027_top10": predictions.to_dict(orient="records"),
    }
    (OUTPUT_DIR / "model_comparison_2027.json").write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison["summary"], indent=2))
    print(predictions.to_string(index=False))


if __name__ == "__main__":
    main()
