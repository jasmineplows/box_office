"""Baseline XGBoost regressor, the stronger ranking/regression ensemble, and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRanker, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SEED = 42
TOP_K = 10
PANDEMIC_WEIGHT = 0.3
RANK_LABEL_LEVELS = 31
RANKER_WEIGHT = 3.0  # the LambdaRank model optimizes NDCG@10 directly; hits are stable for weights 3-6
NEW_ONLY_FEATURES = (
    "distributor_prior_", "competition_", "animation_", "prior_year_top10_mean_log", "franchise_prior_top10_rate",
    "franchise_prior_recent_mean_log", "cast_prior_max_log", "cast_prior_films",
    "collection_", "director_", "tmdbcast_", "company_", "kw_", "is_musical_genre", "is_biopic_genre",
    "runtime_tmdb", "in_collection", "log_budget", "has_budget", "budget_year_pct",
)


def baseline_columns(columns: list[str]) -> list[str]:
    return [c for c in columns if not c.startswith(NEW_ONLY_FEATURES)]


def pandemic_weights(years: pd.Series, flagged_years: tuple[int, ...]) -> np.ndarray:
    return np.where(years.isin(flagged_years), PANDEMIC_WEIGHT, 1.0)


RECENCY_SCHEMES = ("flat", "exp_hl3", "exp_hl5", "exp_hl7", "exp_hl10", "step_pre2020_0.5")
STEP_CUTOFF_YEAR = 2020
STEP_OLD_WEIGHT = 0.5


def recency_weights(years: pd.Series, forecast_year: int, flagged_years: tuple[int, ...], scheme: str) -> np.ndarray:
    """Pandemic weights times a training-year decay; the latest training year (Y-1) gets decay 1.0.

    scheme: "flat" (no decay), "exp_hl<N>" (0.5 ** ((Y-1-year)/N)) or "step_pre2020_0.5".
    """
    pandemic = pandemic_weights(years, flagged_years)
    if scheme == "flat":
        return pandemic
    if scheme.startswith("exp_hl"):
        return pandemic * 0.5 ** ((forecast_year - 1 - years.to_numpy()) / float(scheme.removeprefix("exp_hl")))
    if scheme == "step_pre2020_0.5":
        return pandemic * np.where(years.to_numpy() < STEP_CUTOFF_YEAR, STEP_OLD_WEIGHT, 1.0)
    raise ValueError(f"unknown recency scheme {scheme!r}; expected one of {RECENCY_SCHEMES}")


def fit_baseline(X: pd.DataFrame, y: pd.Series, weights: np.ndarray):
    imputer = SimpleImputer(strategy="median").fit(X)
    model = XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=SEED, n_jobs=1, verbosity=0,
    ).fit(imputer.transform(X), y, sample_weight=weights)
    return lambda X_new: model.predict(imputer.transform(X_new))


def rank_labels(revenue: pd.Series, years: pd.Series) -> np.ndarray:
    rank = revenue.groupby(years).rank(ascending=False, method="first")
    return np.clip(RANK_LABEL_LEVELS - rank, 0, RANK_LABEL_LEVELS - 1).astype(int).to_numpy()


def standardize(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std()


def fit_ensemble(X: pd.DataFrame, y: pd.Series, years: pd.Series, weights: np.ndarray):
    """Fit the ranker plus log-revenue regressors; return (score_fn, log_revenue_fn)."""
    order = np.argsort(years.to_numpy(), kind="stable")
    X, y, years, weights = X.iloc[order], y.iloc[order], years.iloc[order], weights[order]
    groups = years.groupby(years, sort=True).size().to_numpy()
    ranker = LGBMRanker(
        objective="lambdarank", n_estimators=300, learning_rate=0.03, num_leaves=8,
        min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
        label_gain=list(range(RANK_LABEL_LEVELS)), lambdarank_truncation_level=TOP_K,
        random_state=SEED, n_jobs=1, verbose=-1,
    ).fit(X, rank_labels(np.expm1(y), years), group=groups, sample_weight=weights)
    catboost = CatBoostRegressor(
        iterations=600, depth=4, learning_rate=0.03, l2_leaf_reg=5, random_seed=SEED,
        thread_count=1, verbose=0, allow_writing_files=False,
    ).fit(X, y, sample_weight=weights)
    lightgbm = LGBMRegressor(
        n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=10,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=SEED,
        n_jobs=1, verbose=-1,
    ).fit(X, y, sample_weight=weights)
    xgboost = XGBRegressor(
        n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.7, random_state=SEED, n_jobs=1, verbosity=0,
    ).fit(X, y, sample_weight=weights)
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30.0)).fit(
        X, y, ridge__sample_weight=weights
    )
    regressors = {"catboost": catboost, "lightgbm": lightgbm, "xgboost": xgboost, "ridge": ridge}

    def log_revenue(X_new: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(X_new) for m in regressors.values()], axis=0)

    def score(X_new: pd.DataFrame) -> np.ndarray:
        return standardize(log_revenue(X_new)) + RANKER_WEIGHT * standardize(ranker.predict(X_new))

    return score, log_revenue


def top_k_titles(titles: pd.Series, scores: np.ndarray) -> list[str]:
    return list(titles.iloc[np.argsort(-scores, kind="stable")[:TOP_K]])


def evaluate(titles: pd.Series, actual_revenue: pd.Series, scores: np.ndarray, predicted_log: np.ndarray, train_max_year: int) -> dict:
    actual_order = np.argsort(-actual_revenue.to_numpy(), kind="stable")[:TOP_K]
    predicted_order = np.argsort(-scores, kind="stable")[:TOP_K]
    relevance = np.zeros(len(titles))
    relevance[actual_order] = np.arange(TOP_K, 0, -1)
    discounts = 1.0 / np.log2(np.arange(2, TOP_K + 2))
    ideal = float((relevance[actual_order] * discounts).sum())
    hits = len(set(actual_order) & set(predicted_order))
    return {
        "train_max_year": int(train_max_year),
        "n_eval": int(len(titles)),
        "top10_hits": hits,
        "top10_recall": hits / TOP_K,
        "ndcg_at_10": float((relevance[predicted_order] * discounts).sum() / ideal),
        "spearman": float(spearmanr(scores, actual_revenue).statistic),
        "log_rmse": float(np.sqrt(np.mean((predicted_log - np.log1p(actual_revenue.to_numpy())) ** 2))),
        "predicted_top10": list(titles.iloc[predicted_order]),
        "actual_top10": list(titles.iloc[actual_order]),
    }
