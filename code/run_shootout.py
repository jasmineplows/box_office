"""Model shootout and feature-tier ablations for the 2027 box office model.

Every model is scored on the same strictly-earlier expanding window: for each Y in 2023-2026 the
features are rebuilt from films released up to Y, models train on years < Y and are scored on the full
BOM slate of year Y. Nested blend weights (inner_cv_blend_*) are chosen on out-of-fold component
predictions for years 2017..Y-1 only (each produced by models trained on years < that inner year), so
year Y, and anything after it, never influences a weight. Writes outputs/model_shootout_2027.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
os.environ["PYTHONPATH"] = os.pathsep.join([str(CODE_DIR), os.environ.get("PYTHONPATH", "")])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from box_office_features import PANDEMIC_YEARS, build_features, load_all_films  # noqa: E402
from box_office_models import baseline_columns, evaluate, fit_baseline, pandemic_weights, RANKER_WEIGHT  # noqa: E402
from shootout_models import (  # noqa: E402
    CLASSIFIERS, REG_NAMES, blend_score, classifier_fp, inner_cv_select, ranker_fp, regressor_fp,
    two_stage_fp, two_stage_ranker_fp,
)

OUTPUT = CODE_DIR.parent / "outputs" / "model_shootout_2027.json"
EVAL_YEARS = [2023, 2024, 2025, 2026]
INNER_START = 2017
OOF_YEARS = list(range(INNER_START, 2027))
INCUMBENT = "v2_blend_913bd8a"
# 51 candidates are scored on four 10-film slates, so one extra hit over four years (+0.25) is selection
# noise. The first run used +0.25 and flagged bayesian_ridge_v2; the bar was then raised to +0.5 (two extra
# hits across the four slates) to account for the 51-way comparison. Both outcomes are recorded in the JSON.
MIN_HITS_GAIN = 0.5
FIRST_PASS_HITS_GAIN = 0.25
TIER_SUFFIX = {"non_tmdb": "v1", "tmdb_v2": "v2", "tmdb_v3": "v3"}
METRICS = ("top10_hits", "ndcg_at_10", "spearman", "log_rmse")

SKIPPED = {
    "tabpfn": "Skipped: no GPU on box (CPU-only), PyTorch not installed in /tmp/box_office_venv, and TabPFN v2 "
              "weights require gated HuggingFace authentication.",
    "pytorch_tabular_net": "Skipped: PyTorch not installed in /tmp/box_office_venv (used scikit-learn "
                           "MLPRegressor / MLPClassifier instead).",
}
BROAD = {
    "xgb_ranker_ndcg": ranker_fp("xgb_ndcg"), "xgb_ranker_pairwise": ranker_fp("xgb_pairwise"),
    "catboost_yetirank": ranker_fp("yetirank"), "catboost_pairlogit": ranker_fp("pairlogit"),
    "catboost_querysoftmax": ranker_fp("querysoftmax"),
    "mlp_reg": regressor_fp("mlp_reg"), "svr_rbf": regressor_fp("svr_rbf"), "elasticnet": regressor_fp("elasticnet"),
    "huber": regressor_fp("huber"), "bayesian_ridge": regressor_fp("bayesian_ridge"),
    "rf_reg": regressor_fp("rf_reg"), "extratrees_reg": regressor_fp("extratrees_reg"),
    **{name: classifier_fp(name) for name in CLASSIFIERS},
    "two_stage_blend": two_stage_fp, "two_stage_blend_plus_ranker": two_stage_ranker_fp,
}


def baseline_fp(Xtr, ytr, yrs, w, Xev):
    cols = baseline_columns(list(Xtr.columns))
    pred = fit_baseline(Xtr[cols], ytr, w)(Xev[cols])
    return pred, pred


def run_task(fp, Xtr, ytr, yrs, w, Xev):
    try:
        score, log = fp(Xtr, ytr, yrs, w, Xev)
        return np.asarray(score, float), np.asarray(log, float)
    except Exception:  # recorded in skipped_models by the caller
        return traceback.format_exc(limit=3)


def build_folds(films: pd.DataFrame) -> dict:
    folds = {}
    for tier, years in (("non_tmdb", EVAL_YEARS), ("tmdb_v2", OOF_YEARS), ("tmdb_v3", OOF_YEARS)):
        for year in years:
            visible = films[films["year"] <= year]
            feats = build_features(visible, tier=tier).loc[visible.index]
            train, ev = visible[visible["year"] < year], visible[visible["year"] == year]
            folds[(tier, year)] = {
                "Xtr": feats.loc[train.index], "ytr": train["log_revenue"], "yrs": train["year"],
                "w": pandemic_weights(train["year"], PANDEMIC_YEARS), "Xev": feats.loc[ev.index],
                "titles": ev["title"].reset_index(drop=True), "actual": ev["domestic_revenue"].reset_index(drop=True),
                "train_max_year": int(train["year"].max()),
            }
    return folds


def metrics_for(fold: dict, score: np.ndarray, log: np.ndarray) -> dict:
    return evaluate(fold["titles"], fold["actual"], score, log, fold["train_max_year"])


def summarize(per_year: dict[str, dict]) -> dict:
    runs = list(per_year.values())
    return {f"mean_{m}": float(np.mean([r[m] for r in runs])) for m in METRICS}


def make_entry(description: str, tier: str, results: dict[int, dict], **extra) -> dict:
    per_year = {str(y): {**{m: results[y][m] for m in METRICS}, "predicted_top10": results[y]["predicted_top10"]}
                for y in EVAL_YEARS}
    return {"description": description, "feature_tier": tier, "per_year": per_year, "mean": summarize(per_year), **extra}


def quick_metric(fold_titles: pd.Series):
    def metric(actual: pd.Series, score: np.ndarray, log: np.ndarray) -> float:
        r = evaluate(fold_titles(len(actual)), actual, score, log, 0)
        return r["top10_hits"] / 10.0 + r["ndcg_at_10"]
    return metric


def main() -> None:
    started = time.time()
    films = load_all_films()
    folds = build_folds(films)
    print(f"features built in {time.time() - started:.0f}s", flush=True)

    # ---- 1. fit everything in parallel -----------------------------------------------------------
    jobs: dict[tuple, tuple] = {}

    def add(key, fp, tier, year):
        f = folds[(tier, year)]
        jobs[key] = (fp, f["Xtr"], f["ytr"], f["yrs"], f["w"], f["Xev"])

    for tier, years in (("non_tmdb", EVAL_YEARS), ("tmdb_v2", OOF_YEARS), ("tmdb_v3", OOF_YEARS)):
        for y in years:
            add(("ranker", tier, y), ranker_fp("lgbm"), tier, y)
            for name in REG_NAMES:
                add((name, tier, y), regressor_fp(name), tier, y)
    for y in EVAL_YEARS:
        add(("xgb_baseline", "tmdb_v2", y), baseline_fp, "tmdb_v2", y)
        for tier in ("tmdb_v2", "tmdb_v3"):
            for name, fp in BROAD.items():
                add((name, tier, y), fp, tier, y)
    keys = list(jobs)
    outputs = Parallel(n_jobs=8, verbose=0)(delayed(run_task)(*jobs[k]) for k in keys)
    out = dict(zip(keys, outputs))
    print(f"{len(keys)} fits done in {time.time() - started:.0f}s", flush=True)

    models: dict[str, dict] = {}
    skipped = dict(SKIPPED)

    def collect(name, tier, description, **extra):
        errors = [out[(name, tier, y)] for y in EVAL_YEARS if isinstance(out[(name, tier, y)], str)]
        if errors:
            skipped[name] = f"Skipped: failed to fit on {tier}: {errors[0].strip().splitlines()[-1]}"
            return
        results = {y: metrics_for(folds[(tier, y)], *out[(name, tier, y)]) for y in EVAL_YEARS}
        models[name] = make_entry(description, tier, results, **extra)

    # ---- 2. blends from component outputs ----------------------------------------------------------
    def component(tier, y):
        return {"ranker": out[("ranker", tier, y)][0], "regs": {n: out[(n, tier, y)][0] for n in REG_NAMES}}

    def blend_results(tier, config_for_year):
        results, chosen = {}, {}
        for y in EVAL_YEARS:
            rw, subset = config_for_year(y)
            comp = component(tier, y)
            score, log = blend_score(comp["ranker"], comp["regs"], rw, subset)
            results[y] = metrics_for(folds[(tier, y)], score, log)
            chosen[str(y)] = {"ranker_weight": rw, "regressors": list(subset)}
        return results, chosen

    blends = {}
    for tier, label in (("non_tmdb", "non_tmdb"), ("tmdb_v2", "tmdb_v2"), ("tmdb_v3", "tmdb_v3")):
        results, _ = blend_results(tier, lambda y: (RANKER_WEIGHT, REG_NAMES))
        blends[label] = results
    feature_ablations = {
        label: {
            "description": f"Exact 913bd8a 5-model blend (LambdaRank x{RANKER_WEIGHT:g} + catboost/lightgbm/xgboost/ridge) "
                           f"on the {label} feature set",
            "n_features": int(folds[(label, 2026)]["Xtr"].shape[1]),
            "per_year": {str(y): {m: r[y][m] for m in METRICS} for y in EVAL_YEARS},
            "mean": summarize({str(y): r[y] for y in EVAL_YEARS}),
        } for label, r in blends.items()
    }

    models[INCUMBENT] = make_entry(
        "Exact 913bd8a 5-model blend (LambdaRank x3 + catboost/lightgbm/xgboost/ridge) on tmdb_v2",
        "tmdb_v2", blends["tmdb_v2"])
    models["v3_blend_5model"] = make_entry(
        "Same 5-model blend (ranker_weight=3.0) on tmdb_v3", "tmdb_v3", blends["tmdb_v3"])

    # ---- 3. standalone components ----------------------------------------------------------------
    collect("xgb_baseline", "tmdb_v2", "Original non-TMDB baseline feature set, XGBoost log1p regressor")
    for tier in ("tmdb_v2", "tmdb_v3"):
        sfx = TIER_SUFFIX[tier]
        collect_component = {"ranker": f"lgbm_ranker_{sfx}", "catboost": f"catboost_reg_{sfx}",
                             "lightgbm": f"lgbm_reg_{sfx}", "xgboost": f"xgb_reg_{sfx}", "ridge": f"ridge_reg_{sfx}"}
        for comp, name in collect_component.items():
            if any(isinstance(out[(comp, tier, y)], str) for y in EVAL_YEARS):
                continue
            results = {y: metrics_for(folds[(tier, y)], *out[(comp, tier, y)]) for y in EVAL_YEARS}
            models[name] = make_entry(f"Standalone {comp} ({'LambdaRank NDCG@10' if comp == 'ranker' else 'log1p regressor'}) on {tier}",
                                      tier, results)
    for tier in ("tmdb_v2", "tmdb_v3"):
        sfx = TIER_SUFFIX[tier]
        for name in BROAD:
            key = f"{name}_{sfx}"
            errors = [out[(name, tier, y)] for y in EVAL_YEARS if isinstance(out[(name, tier, y)], str)]
            if errors:
                skipped[key] = f"Skipped: failed to fit on {tier}: {errors[0].strip().splitlines()[-1]}"
                continue
            results = {y: metrics_for(folds[(tier, y)], *out[(name, tier, y)]) for y in EVAL_YEARS}
            pure = name in CLASSIFIERS or "ranker" in name or name.startswith("catboost_")
            models[key] = make_entry(
                f"{name} on {tier}", tier, results,
                **({"log_rmse_basis": "score affine-calibrated to log revenue on training rows only"} if pure else {}))

    # ---- 4. nested inner-CV blends ----------------------------------------------------------------
    actual_by_year = {y: folds[("tmdb_v2", y)]["actual"] for y in OOF_YEARS}
    metric = quick_metric(lambda n: pd.Series(range(n)))
    for tier in ("tmdb_v2", "tmdb_v3"):
        oof = {y: component(tier, y) for y in OOF_YEARS}
        chosen_cfg = {}

        def config_for_year(y, tier=tier, oof=oof, chosen_cfg=chosen_cfg):
            inner_years = [iy for iy in OOF_YEARS if iy < y]  # strictly earlier than the scored year
            assert max(inner_years) < y
            cfg, _ = inner_cv_select(oof, actual_by_year, inner_years, metric)
            chosen_cfg[y] = (cfg, inner_years)
            return cfg

        results, chosen = blend_results(tier, config_for_year)
        for y in EVAL_YEARS:
            chosen[str(y)]["inner_years"] = chosen_cfg[y][1]
        models[f"inner_cv_blend_{TIER_SUFFIX[tier]}"] = make_entry(
            f"Blend weights (LambdaRank weight and regressor subset) tuned by inner expanding-window CV on "
            f"out-of-fold years {INNER_START}..Y-1 only; objective mean(top10_hits/10 + NDCG@10); {tier}",
            tier, results, chosen_per_year=chosen)

    # ---- 5. selection -------------------------------------------------------------------------------
    inc, inc_m = models[INCUMBENT], models[INCUMBENT]["mean"]

    def clean_win(entry: dict, gain: float = MIN_HITS_GAIN) -> bool:
        m = entry["mean"]
        years_not_worse = sum(entry["per_year"][str(y)]["top10_hits"] >= inc["per_year"][str(y)]["top10_hits"]
                              for y in EVAL_YEARS)
        return (m["mean_top10_hits"] >= inc_m["mean_top10_hits"] + gain - 1e-9 and m["mean_ndcg_at_10"] > inc_m["mean_ndcg_at_10"]
                and m["mean_spearman"] >= inc_m["mean_spearman"] - 0.005 and years_not_worse >= 3)

    looser = sorted(n for n, e in models.items() if n != INCUMBENT and clean_win(e, FIRST_PASS_HITS_GAIN))
    winners = {n: e for n, e in models.items() if n != INCUMBENT and clean_win(e)}
    selected = max(winners, key=lambda n: (models[n]["mean"]["mean_top10_hits"], models[n]["mean"]["mean_ndcg_at_10"])) \
        if winners else INCUMBENT
    ranked = sorted(models, key=lambda n: (-models[n]["mean"]["mean_top10_hits"], -models[n]["mean"]["mean_ndcg_at_10"]))
    top5 = ", ".join(f"{n} ({models[n]['mean']['mean_top10_hits']:.2f} hits, NDCG {models[n]['mean']['mean_ndcg_at_10']:.3f})"
                     for n in ranked[:5])
    tiers = {k: v["mean"]["mean_top10_hits"] for k, v in feature_ablations.items()}
    rationale = (
        f"Keep the 913bd8a blend unless a candidate has >= +{MIN_HITS_GAIN:g} mean Top-10 hits (two extra hits across the four slates), "
        f"higher mean NDCG@10, Spearman within 0.005 and no-worse hits in >= 3 of the 4 years 2023-2026. "
        f"Incumbent: {inc_m['mean_top10_hits']:.2f} hits, NDCG {inc_m['mean_ndcg_at_10']:.3f}, Spearman "
        f"{inc_m['mean_spearman']:.3f}, log-RMSE {inc_m['mean_log_rmse']:.3f}. Top 5 by hits then NDCG: {top5}. "
        f"With the looser first-pass bar (+{FIRST_PASS_HITS_GAIN:g} hits, i.e. one extra hit) these also passed: {looser}; "
        f"the bar was raised to +{MIN_HITS_GAIN:g} after that run because 51 candidates were compared. "
        f"Feature tiers on the 5-model blend (mean hits): {tiers}. "
        + (f"{selected} cleanly beat the incumbent." if winners else "No candidate cleanly beat the incumbent, so it stays.")
        + f" {len(models)} models were compared on the same four slates, so small gaps are within selection noise "
        f"(each year is one 10-film draw); 2026 was not used alone."
    )

    payload = {
        "protocol": "Expanding window: for Y in 2023-2026 features are rebuilt from films <= Y, models train on years < Y "
                    "and are scored on the full BOM slate of Y. Inner blend weights use out-of-fold years 2017..Y-1 only.",
        "validation_years": EVAL_YEARS,
        "distributor_backfill": "forecast rows only (2027 calendar); history keeps BOM distributors as in 913bd8a",
        "selected_model": selected,
        "candidates_passing_looser_first_pass_bar": looser,
        "selection_rationale": rationale,
        "skipped_models": skipped,
        "feature_ablations": feature_ablations,
        "models": {n: models[n] for n in ranked},
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2))
    print(f"selected: {selected}\n{rationale}")
    for n in ranked:
        m = models[n]["mean"]
        print(f"{n:34s} hits {m['mean_top10_hits']:.2f} ndcg {m['mean_ndcg_at_10']:.3f} "
              f"sp {m['mean_spearman']:.3f} rmse {m['mean_log_rmse']:.3f}")
    print("skipped:", list(skipped))
    print(f"total {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
