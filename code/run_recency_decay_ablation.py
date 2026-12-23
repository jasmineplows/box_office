"""Training-year recency/decay weights and an isolated franchise-fatigue feature ablation.

Protocol (identical to run_2027_pipeline.py / run_shootout.py): for each Y in 2023-2026 features are rebuilt
from films released up to Y, models train on years < Y only and are scored on the full BOM slate of Y.
The tmdb_v2 (116 feature) set is used throughout; fatigue features are appended only in the fatigue runs.
Writes outputs/recency_decay_ablation_2027.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from box_office_features import FATIGUE_FEATURES, PANDEMIC_YEARS, fatigue_features, load_all_films
from box_office_models import RECENCY_SCHEMES, evaluate, fit_ensemble, recency_weights
from run_2027_pipeline import FORECAST_YEAR, fold_split
from run_shootout import EVAL_YEARS, INCUMBENT, METRICS, run_task, summarize
from shootout_models import regressor_fp

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "recency_decay_ablation_2027.json"
BAR_SPEARMAN_TOLERANCE = 0.005
BAR_YEARS_NO_WORSE = 3
KEY_TITLES = (
    "Avengers: Secret Wars", "Spider-Man: Beyond the Spider-Verse", "Star Wars: Starfighter", "Frozen III",
    "Man of Tomorrow",
)
FLAT_TARGET = {"mean_top10_hits": 6.50, "mean_ndcg_at_10": 0.6213, "mean_spearman": 0.7594, "mean_log_rmse": 0.9233}

SAMPLE_WEIGHT_NOTES = {
    "lightgbm_4.7.0_LGBMRanker": (
        "fit(..., group=<rows per release year>, sample_weight=<one weight per row>) accepts per-row weights "
        "(not per-group). Checked on a synthetic 3-query problem: weights of all 1.0 reproduce the unweighted model "
        "exactly (max |diff| 0.0), non-uniform weights (0.3 on one query) change the predictions (max |diff| 1.31) "
        "and a uniform rescale of non-uniform weights (x2) leaves them unchanged (max |diff| 6e-15). So weights act "
        "as relative per-row lambda-gradient multipliers, and decayed/pandemic weights reach the LambdaRank model."
    ),
    "scikit-learn_1.10.0_BayesianRidge": (
        "BayesianRidge.fit(X, y, sample_weight=None) is in the signature; the pipeline routes the weights through "
        "bayesianridge__sample_weight (shootout_models._regressor), so the Bayesian ridge is genuinely weighted."
    ),
    "other_blend_members": "CatBoost, LightGBM, XGBoost and Ridge all receive the same per-row sample_weight.",
}


def blend_fp(Xtr, ytr, yrs, w, Xev):
    score, log = fit_ensemble(Xtr, ytr, yrs, w)
    return score(Xev), log(Xev)


MODELS = {INCUMBENT: blend_fp, "bayesian_ridge_v2": regressor_fp("bayesian_ridge"), "xgb_reg_v2": regressor_fp("xgboost")}


def build_folds(films: pd.DataFrame) -> dict[int, dict]:
    """Per-year fold data with and without the fatigue columns (features built from films <= Y)."""
    folds = {}
    for year in [*EVAL_YEARS, FORECAST_YEAR]:
        visible, base = fold_split(films, year)
        fatigue = fatigue_features(visible)
        folds[year] = {
            "visible": visible, "train": visible[visible["year"] < year], "eval": visible[visible["year"] == year],
            "fatigue": fatigue, "features": {False: base, True: pd.concat([base, fatigue], axis=1)},
        }
    return folds


def job(folds: dict, model: str, scheme: str, fatigue: bool, year: int):
    fold = folds[year]
    train, ev = fold["train"], fold["eval"]
    X = fold["features"][fatigue]
    weights = recency_weights(train["year"], year, PANDEMIC_YEARS, scheme)
    return (MODELS[model], X.loc[train.index], train["log_revenue"], train["year"], weights, X.loc[ev.index])


def run_variants(folds: dict, specs: list[tuple[str, str, bool]], years: list[int]) -> dict:
    keys = [(*spec, year) for spec in specs for year in years]
    outputs = Parallel(n_jobs=8)(delayed(run_task)(*job(folds, *key)) for key in keys)
    failures = [out for out in outputs if isinstance(out, str)]
    if failures:
        raise RuntimeError(failures[0])
    return dict(zip(keys, outputs))


def backtest_entry(folds: dict, out: dict, spec: tuple[str, str, bool]) -> dict:
    per_year = {}
    for year in EVAL_YEARS:
        ev = folds[year]["eval"]
        score, log = out[(*spec, year)]
        result = evaluate(ev["title"].reset_index(drop=True), ev["domestic_revenue"].reset_index(drop=True),
                          score, log, int(folds[year]["train"]["year"].max()))
        per_year[str(year)] = {m: result[m] for m in METRICS}
    return {"per_year": per_year, "mean": summarize(per_year)}


def ranked_row(row: pd.Series) -> dict:
    return {"rank": int(row["rank"]), "title": row["title"], "predicted_domestic_revenue": round(float(row["predicted"]))}


def top10_and_titles(folds: dict, out: dict, spec: tuple[str, str, bool]) -> dict:
    slate = folds[FORECAST_YEAR]["eval"].reset_index(drop=True)
    score, log = out[(*spec, FORECAST_YEAR)]
    ranked = slate.assign(score=score, predicted=np.expm1(log)).sort_values("score", ascending=False, kind="stable")
    ranked["rank"] = range(1, len(ranked) + 1)
    return {
        "top10": [ranked_row(r) for _, r in ranked.head(10).iterrows()],
        "key_titles": {t: ranked_row(ranked[ranked["title"] == t].iloc[0]) for t in KEY_TITLES},
    }


def best_scheme(schemes: dict, model: str) -> str:
    """Highest 2023-2026 mean hits, then mean NDCG@10; ties go to the earlier (simpler) scheme, so flat wins ties."""
    def key(scheme):
        mean = schemes[scheme][model]["mean"]
        return (round(mean["mean_top10_hits"], 9), round(mean["mean_ndcg_at_10"], 9))
    return max(RECENCY_SCHEMES, key=key)


def verify_fatigue_no_lookahead(films: pd.DataFrame, folds: dict) -> dict:
    """Recompute the fatigue features of each eval year (a) with every gross dated >= Y blanked and (b) from the
    full films table; both must equal the fold's values, so no film released in or after Y feeds them."""
    report = {}
    for year in EVAL_YEARS:
        visible, fatigue = folds[year]["visible"], folds[year]["fatigue"]
        rows = visible.index[visible["year"] == year]
        blanked = visible.copy()
        blanked.loc[blanked["year"] >= year, ["log_revenue", "domestic_revenue"]] = np.nan
        from_blanked = fatigue_features(blanked).loc[rows]
        from_full = fatigue_features(films).loc[rows]
        pd.testing.assert_frame_equal(from_blanked, fatigue.loc[rows], check_exact=True)
        pd.testing.assert_frame_equal(from_full, fatigue.loc[rows], check_exact=True)
        report[str(year)] = {
            "eval_rows": int(len(rows)),
            "identical_when_year_Y_and_later_grosses_blanked": True,
            "identical_when_recomputed_from_full_table_incl_later_years": True,
            "non_null_per_feature": {c: int(fatigue.loc[rows, c].notna().sum()) for c in FATIGUE_FEATURES},
        }
    return report


def bar_checks(candidate: dict, flat: dict) -> dict:
    cm, fm = candidate["mean"], flat["mean"]
    years_no_worse = sum(candidate["per_year"][str(y)]["top10_hits"] >= flat["per_year"][str(y)]["top10_hits"]
                         for y in EVAL_YEARS)
    checks = {
        "higher_mean_ndcg": cm["mean_ndcg_at_10"] > fm["mean_ndcg_at_10"],
        "mean_hits_not_lower": cm["mean_top10_hits"] >= fm["mean_top10_hits"] - 1e-9,
        "spearman_within_0.005": cm["mean_spearman"] >= fm["mean_spearman"] - BAR_SPEARMAN_TOLERANCE,
        f"hits_no_worse_in_{BAR_YEARS_NO_WORSE}_of_4_years": years_no_worse >= BAR_YEARS_NO_WORSE,
    }
    return {"years_no_worse": int(years_no_worse), "checks": checks, "passes": all(checks.values())}


def main() -> None:
    films = load_all_films(resolve_missing_distributors="forecast")
    folds = build_folds(films)
    leak_report = verify_fatigue_no_lookahead(films, folds)

    # 1. decay schemes (18 runs) and the isolated fatigue ablation on flat weights
    specs = [(m, s, False) for s in RECENCY_SCHEMES for m in MODELS] + [(m, "flat", True) for m in MODELS]
    out = run_variants(folds, specs, EVAL_YEARS)
    schemes = {s: {m: backtest_entry(folds, out, (m, s, False)) for m in MODELS} for s in RECENCY_SCHEMES}
    fatigue_models = {m: backtest_entry(folds, out, (m, "flat", True)) for m in MODELS}
    flat = schemes["flat"][INCUMBENT]
    assert all(abs(flat["mean"][k] - v) < 5e-5 for k, v in FLAT_TARGET.items()), flat["mean"]

    # 2. combined: each model's best decay scheme (picked on 2023-2026 means) plus the fatigue features
    best = {m: best_scheme(schemes, m) for m in MODELS}
    combined_out = run_variants(folds, [(m, best[m], True) for m in MODELS], EVAL_YEARS)
    combined = {m: backtest_entry(folds, combined_out, (m, best[m], True)) for m in MODELS}

    # 3. 2027 sensitivity: flat vs best decay per model, plus the blend with fatigue (flat and with best decay)
    forecast_specs = sorted({(m, s, False) for m in MODELS for s in ("flat", best[m])}
                            | {(INCUMBENT, "flat", True), (INCUMBENT, best[INCUMBENT], True)})
    forecast_out = run_variants(folds, forecast_specs, [FORECAST_YEAR])
    sensitivity = {
        m: {"flat": top10_and_titles(folds, forecast_out, (m, "flat", False)),
            "best_decay": {"scheme": best[m], **top10_and_titles(folds, forecast_out, (m, best[m], False))}}
        for m in MODELS
    }
    sensitivity[INCUMBENT]["with_fatigue_flat_weights"] = top10_and_titles(folds, forecast_out, (INCUMBENT, "flat", True))
    sensitivity[INCUMBENT]["with_fatigue_best_decay"] = {
        "scheme": best[INCUMBENT], **top10_and_titles(folds, forecast_out, (INCUMBENT, best[INCUMBENT], True))}

    # 4. selection against flat v2_blend_913bd8a
    candidates = {f"{INCUMBENT}/{s}": schemes[s][INCUMBENT] for s in RECENCY_SCHEMES if s != "flat"}
    candidates[f"{INCUMBENT}/flat+fatigue"] = fatigue_models[INCUMBENT]
    candidates[f"{INCUMBENT}/{best[INCUMBENT]}+fatigue"] = combined[INCUMBENT]
    variants = [{"variant": name, "mean": e["mean"],
                 "per_year_hits": [e["per_year"][str(y)]["top10_hits"] for y in EVAL_YEARS], **bar_checks(e, flat)}
                for name, e in candidates.items()]
    passing = [v for v in variants if v["passes"]]
    winner = max(passing, key=lambda v: (v["mean"]["mean_top10_hits"], v["mean"]["mean_ndcg_at_10"]), default=None)
    fm = flat["mean"]
    bar = (f"higher mean NDCG@10, mean Top-10 hits not lower, Spearman within {BAR_SPEARMAN_TOLERANCE}, and no-worse "
           f"hits in >= {BAR_YEARS_NO_WORSE} of the 4 years 2023-2026, all vs flat {INCUMBENT}")
    rationale = (
        f"Replacement bar: {bar} (hits {fm['mean_top10_hits']:.2f}, NDCG {fm['mean_ndcg_at_10']:.4f}, "
        f"Spearman {fm['mean_spearman']:.4f}). {len(passing)} of {len(variants)} blend variants passed. "
        + (f"{winner['variant']} passes and is the active model. " if winner else
           "None passed, so run_2027_pipeline.py stays on flat v2_blend_913bd8a. ")
        + "Best decay per model was chosen on 2023-2026 mean hits then NDCG, never on 2026 alone."
    )
    decision = {
        "active_model": winner["variant"] if winner else f"{INCUMBENT}/flat",
        "replacement_bar": bar, "best_decay_scheme_by_model": best,
        "variants_evaluated": variants, "rationale": rationale,
    }

    payload = {
        "protocol": "Expanding window: for Y in 2023-2026 features are rebuilt from films <= Y, models train on years < Y "
                    "and are scored on the full BOM slate of Y; tmdb_v2 (116 features); 2020-2021 always x0.3; "
                    "distributor backfill 'forecast' (history keeps BOM distributors, 2027 rows resolved from TMDB).",
        "validation_years": EVAL_YEARS,
        "weight_scheme_definitions": {
            "flat": "1.0 for every non-pandemic year", "exp_hl<N>": "0.5 ** ((Y-1-year)/N), times 0.3 for 2020-2021",
            "step_pre2020_0.5": "0.5 before 2020, 0.3 for 2020-2021, 1.0 for 2022+",
        },
        "sample_weight_notes": SAMPLE_WEIGHT_NOTES,
        "weight_schemes": schemes,
        "franchise_fatigue_ablation": {
            "description": "tmdb_v2 + four strictly < Y trajectory features, flat weights (isolated from decay).",
            "added_features": list(FATIGUE_FEATURES),
            "leakage_verification": leak_report,
            "models": fatigue_models,
            "combined_best_decay_plus_fatigue": {"decay_scheme_by_model": best, "models": combined},
        },
        "sensitivity_2027": sensitivity,
        "selection_decision": decision,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"best": best, "flat_blend": fm, "passing": [v["variant"] for v in passing]}, indent=2))


if __name__ == "__main__":
    main()
