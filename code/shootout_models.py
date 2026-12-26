"""Model zoo for the 2027 shootout.

Every ``fit_predict`` takes only training rows (years < Y) and the evaluation rows and returns
``(score, predicted_log)``; ``predicted_log`` is ``None`` for pure rankers/classifiers (the runner
then calibrates the score to log revenue with a line fit on the training rows only).
Hyper-parameters of the five 913bd8a blend components are copied from ``box_office_models.fit_ensemble``.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, CatBoostRegressor, Pool
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRanker, XGBRegressor

from box_office_models import RANK_LABEL_LEVELS, RANKER_WEIGHT, SEED, TOP_K, rank_labels, standardize

REG_NAMES = ("catboost", "lightgbm", "xgboost", "ridge")


def _sorted(X, y, years, w):
    order = np.argsort(years.to_numpy(), kind="stable")
    return X.iloc[order], y.iloc[order], years.iloc[order], w[order]


def _groups(years: pd.Series) -> np.ndarray:
    return years.groupby(years, sort=True).size().to_numpy()


def _scaled(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def _top10_labels(y: pd.Series, years: pd.Series) -> np.ndarray:
    return (y.groupby(years).rank(ascending=False, method="first") <= TOP_K).astype(int).to_numpy()


def _calibrate(train_score, y, ev_score) -> np.ndarray:
    """Affine map score -> log revenue fit on the training rows only (used just for log_rmse of pure rankers)."""
    slope, intercept = np.polyfit(np.asarray(train_score, float), np.asarray(y, float), 1)
    return intercept + slope * np.asarray(ev_score, float)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# --- regressors -------------------------------------------------------------------------------
def _regressor(name: str, X, y, w):
    if name == "catboost":
        return CatBoostRegressor(iterations=600, depth=4, learning_rate=0.03, l2_leaf_reg=5, random_seed=SEED,
                                 thread_count=1, verbose=0, allow_writing_files=False).fit(X, y, sample_weight=w)
    if name == "lightgbm":
        return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=10, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.7, random_state=SEED, n_jobs=1,
                             verbose=-1).fit(X, y, sample_weight=w)
    if name == "xgboost":
        return XGBRegressor(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                            random_state=SEED, n_jobs=1, verbosity=0).fit(X, y, sample_weight=w)
    if name == "ridge":
        return _scaled(Ridge(alpha=30.0)).fit(X, y, ridge__sample_weight=w)
    if name == "elasticnet":
        return _scaled(ElasticNet(alpha=0.05, l1_ratio=0.3, max_iter=5000, random_state=SEED)).fit(
            X, y, elasticnet__sample_weight=w)
    if name == "huber":
        return _scaled(HuberRegressor(alpha=30.0, epsilon=1.35, max_iter=500)).fit(X, y, huberregressor__sample_weight=w)
    if name == "bayesian_ridge":
        return _scaled(BayesianRidge()).fit(X, y, bayesianridge__sample_weight=w)
    if name == "svr_rbf":
        return _scaled(SVR(kernel="rbf", C=3.0, epsilon=0.2, gamma="scale")).fit(X, y, svr__sample_weight=w)
    if name == "rf_reg":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.4,
                                                   random_state=SEED, n_jobs=1)).fit(
            X, y, randomforestregressor__sample_weight=w)
    if name == "extratrees_reg":
        return make_pipeline(SimpleImputer(strategy="median"),
                             ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                                 random_state=SEED, n_jobs=1)).fit(
            X, y, extratreesregressor__sample_weight=w)
    if name == "mlp_reg":  # MLPRegressor has no sample_weight support
        return _scaled(MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, learning_rate_init=1e-3, max_iter=400,
                                    early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                    random_state=SEED)).fit(X, y)
    raise KeyError(name)


def regressor_fp(name: str):
    def fit_predict(Xtr, ytr, yrs, w, Xev):
        pred = _regressor(name, Xtr, ytr, w).predict(Xev)
        return pred, pred
    return fit_predict


# --- rankers ----------------------------------------------------------------------------------
def _ranker_fit_predict(kind: str, Xtr, ytr, yrs, w, Xev):
    X, y, years, w = _sorted(Xtr, ytr, yrs, w)
    labels = rank_labels(np.expm1(y), years)
    if kind == "lgbm":
        m = LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=10,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                       label_gain=list(range(RANK_LABEL_LEVELS)), lambdarank_truncation_level=TOP_K,
                       random_state=SEED, n_jobs=1, verbose=-1).fit(X, labels, group=_groups(years), sample_weight=w)
    elif kind in ("xgb_ndcg", "xgb_pairwise"):
        objective = "rank:ndcg" if kind == "xgb_ndcg" else "rank:pairwise"
        extra = {"ndcg_exp_gain": False} if kind == "xgb_ndcg" else {}
        m = XGBRanker(objective=objective, n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.7, random_state=SEED, n_jobs=1, verbosity=0, **extra).fit(
            X, labels, qid=years.to_numpy())
    else:
        loss = {"yetirank": "YetiRank", "pairlogit": "PairLogit", "querysoftmax": "QuerySoftMax"}[kind]
        target = labels / (RANK_LABEL_LEVELS - 1) if kind == "querysoftmax" else labels
        m = CatBoostRanker(loss_function=loss, iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=5,
                           random_seed=SEED, thread_count=1, verbose=0, allow_writing_files=False)
        m.fit(Pool(X, target, group_id=years.to_numpy(), weight=w))
    return m.predict(Xev), _calibrate(m.predict(X), y, m.predict(Xev))


def ranker_fp(kind: str):
    return lambda Xtr, ytr, yrs, w, Xev: _ranker_fit_predict(kind, Xtr, ytr, yrs, w, Xev)


# --- binary is_top10 classifiers ----------------------------------------------------------------
def _classifier_proba(name: str, X, y, years, w, Xev) -> np.ndarray:
    """Fit on (X, y) and return P(top10) for each frame in ``Xev`` (a list of frames)."""
    label = _top10_labels(y, years)
    if name == "logreg_top10":
        m = _scaled(LogisticRegression(C=0.05, max_iter=2000)).fit(X, label, logisticregression__sample_weight=w)
    elif name == "catboost_top10":
        m = CatBoostClassifier(iterations=500, depth=4, learning_rate=0.03, l2_leaf_reg=5, random_seed=SEED,
                               thread_count=1, verbose=0, allow_writing_files=False).fit(X, label, sample_weight=w)
    elif name == "lgbm_top10":
        m = LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=10, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.7, random_state=SEED, n_jobs=1,
                           verbose=-1).fit(X, label, sample_weight=w)
    elif name == "mlp_top10":  # MLPClassifier has no sample_weight support
        m = _scaled(MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=400, early_stopping=True,
                                  validation_fraction=0.15, n_iter_no_change=20, random_state=SEED)).fit(X, label)
    else:
        raise KeyError(name)
    return [m.predict_proba(frame)[:, 1] for frame in Xev]


CLASSIFIERS = ("logreg_top10", "catboost_top10", "lgbm_top10", "mlp_top10")


def classifier_fp(name: str):
    def fit_predict(Xtr, ytr, yrs, w, Xev):
        p_train, p_ev = _classifier_proba(name, Xtr, ytr, yrs, w, [Xtr, Xev])
        return p_ev, _calibrate(_logit(p_train), ytr, _logit(p_ev))
    return fit_predict


def two_stage_fp(Xtr, ytr, yrs, w, Xev):
    """Mean of the four regressors' log1p gross + logit of the mean is_top10 probability, equally weighted."""
    reg = np.mean([_regressor(n, Xtr, ytr, w).predict(Xev) for n in REG_NAMES], axis=0)
    prob = np.mean([_classifier_proba(n, Xtr, ytr, yrs, w, [Xev])[0] for n in CLASSIFIERS], axis=0)
    return standardize(reg) + standardize(_logit(prob)), reg


def two_stage_ranker_fp(Xtr, ytr, yrs, w, Xev):
    """Two-stage score plus the LambdaRank score at the 913bd8a weight."""
    score, reg = two_stage_fp(Xtr, ytr, yrs, w, Xev)
    rk, _ = _ranker_fit_predict("lgbm", Xtr, ytr, yrs, w, Xev)
    return score + RANKER_WEIGHT * standardize(rk), reg


# --- blends over cached component outputs --------------------------------------------------------
def blend_score(ranker: np.ndarray, regs: dict[str, np.ndarray], ranker_weight: float, subset=REG_NAMES):
    log = np.mean([regs[n] for n in subset], axis=0)
    rk = standardize(ranker) if ranker_weight else 0.0
    return standardize(log) + ranker_weight * rk, log


RANKER_WEIGHT_GRID = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0)
SUBSET_GRID = [s for r in range(1, len(REG_NAMES) + 1) for s in itertools.combinations(REG_NAMES, r)]


def inner_cv_select(oof: dict[int, dict], actual: dict[int, np.ndarray], inner_years: list[int], metric):
    """Choose (ranker_weight, regressor_subset) using only ``inner_years`` (all < the outer year).

    ``oof[y]`` holds the out-of-fold component outputs for year y ({"ranker": arr, "regs": {name: arr}}) from
    models trained on years < y. ``metric(actual, score, log) -> float`` is averaged over inner years.
    The grid is ordered with the 913bd8a default first, so ties resolve to the incumbent configuration.
    """
    grid = [(3.0, REG_NAMES)] + [(rw, s) for rw in RANKER_WEIGHT_GRID for s in SUBSET_GRID if (rw, s) != (3.0, REG_NAMES)]
    best, best_val = None, -np.inf
    for rw, subset in grid:
        vals = []
        for y in inner_years:
            score, log = blend_score(oof[y]["ranker"], oof[y]["regs"], rw, subset)
            vals.append(metric(actual[y], score, log))
        val = float(np.mean(vals))
        if val > best_val + 1e-12:
            best, best_val = (rw, subset), val
    return best, best_val
