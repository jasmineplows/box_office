"""Isolated, NON-DEFAULT ablation: remove every use of TMDB budget from the model inputs.

Audit (verified at run time, recorded in the JSON):
  * box_office_features.budget_features() builds log_budget (missing budgets imputed from studio/collection medians).
  * schedule_features() uses budget >= TENTPOLE_BUDGET inside tentpole_density_{7,14,28}d; schedule_features is only
    part of v3_features, so those columns exist in tmdb_v3 but NOT in the active tmdb_v2 (116 features).
  * box_office_models.NEW_ONLY_FEATURES lists "log_budget", "has_budget", "budget_year_pct"; it is only used by
    baseline_columns() to keep new-model features out of the old baseline. has_budget / budget_year_pct are never built.

Variants (box_office_features.py and run_2027_pipeline.py are untouched):
  baseline_tmdb_v2             116 features
  variant_a_drop_log_budget    drop log_budget (the only direct budget column in tmdb_v2) -> 115
  variant_b_zero_budget        features built from a copy of films with budget = NaN, then log_budget dropped -> 115
                               (also removes budget from any budget-gated indicator such as the tentpole one)
Protocol is that of run_book_popularity_ablation.py. Writes outputs/no_budget_ablation_2027.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from box_office_features import TENTPOLE_BUDGET, build_features, load_all_films
from run_2027_pipeline import FORECAST_YEAR, fold_split
from run_book_popularity_ablation import CONFIGS, FINALISTS, task
from run_marvel_dc_ablation import BASELINE_TARGET, backtest, forecast_top10  # noqa: F401
from run_recency_decay_ablation import ranked_row
from run_shootout import EVAL_YEARS, INCUMBENT, run_task

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "no_budget_ablation_2027.json"
VARIANTS = ("baseline_tmdb_v2", "variant_a_drop_log_budget", "variant_b_zero_budget")
YEARS = [*EVAL_YEARS, FORECAST_YEAR]
TRACKED = ("Shrek 5", "How to Train Your Dragon 2", "A Quiet Place Part III", "Treasure Island",
           "The Resurrection of the Christ: Part One", "24 Jump Street")
SEEDS = (1, 2)


def zero_budget(films: pd.DataFrame) -> pd.DataFrame:
    """Copy of films with the TMDB budget removed (NaN) before any feature is built."""
    return films.assign(budget=np.nan)


def variant_features(films: pd.DataFrame, year: int) -> dict:
    """{variant: (visible, features)} for the fold of ``year``."""
    visible, base = fold_split(films, year)
    _, b_base = fold_split(zero_budget(films), year)
    return {
        "visible": visible,
        "baseline_tmdb_v2": base,
        "variant_a_drop_log_budget": base.drop(columns=["log_budget"]),
        "variant_b_zero_budget": b_base.drop(columns=["log_budget"]),
    }


def build_folds(films: pd.DataFrame) -> dict:
    folds = {}
    for year in YEARS:
        vf = variant_features(films, year)
        visible = vf.pop("visible")
        folds[year] = {"train": visible[visible["year"] < year], "eval": visible[visible["year"] == year],
                       "features": vf}
    return folds


def run_folds(folds: dict, variants=VARIANTS) -> dict:
    keys = [(v, m, d) for v in variants for m, d in CONFIGS.items()]
    full = [(*k, y) for k in keys for y in YEARS]
    outs = Parallel(n_jobs=8)(delayed(run_task)(*task(folds, *k)) for k in full)
    bad = [o for o in outs if isinstance(o, str)]
    if bad:
        raise RuntimeError(bad[0])
    return dict(zip(full, outs))


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    return list(a.columns) == list(b.columns) and a.index.equals(b.index) and \
        bool(np.array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True))


def preds_equal(o1: dict, o2: dict, variant: str) -> bool:
    return all(np.array_equal(np.asarray(o1[(variant, m, d, y)][i]), np.asarray(o2[(variant, m, d, y)][i]))
               for m, d in CONFIGS.items() for y in YEARS for i in (0, 1))


def budget_audit(films: pd.DataFrame) -> dict:
    cols = {}
    for tier in ("tmdb_v2", "tmdb_v3"):
        a = build_features(films, tier=tier)
        b = build_features(zero_budget(films), tier=tier)
        changed = [c for c in a.columns if not np.array_equal(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True)]
        named = [c for c in a.columns if "budget" in c or c.startswith("tentpole_density")]
        cols[tier] = {"n_features": a.shape[1], "changed_when_budget_set_nan": changed, "named": named}
    v2_cols = cols["tmdb_v2"]["changed_when_budget_set_nan"]
    v3_cols = cols["tmdb_v3"]["changed_when_budget_set_nan"]
    assert v2_cols == ["log_budget"] == cols["tmdb_v2"]["named"], cols["tmdb_v2"]
    assert set(v3_cols) == {"log_budget", "tentpole_density_7d", "tentpole_density_14d", "tentpole_density_28d"}, v3_cols
    return {"v2": cols["tmdb_v2"], "v3": cols["tmdb_v3"], "v2_cols": v2_cols, "v3_cols": v3_cols}


def top10_block(folds, out, variant, model, decay, base_rows=None):
    slate = folds[FORECAST_YEAR]["eval"].reset_index(drop=True)
    score, log = out[(variant, model, decay, FORECAST_YEAR)]
    r = slate.assign(score=score, predicted=np.expm1(log)).sort_values("score", ascending=False, kind="stable")
    r["rank"] = range(1, len(r) + 1)
    top10 = [ranked_row(x) for _, x in r.head(10).iterrows()]
    tracked = {}
    for t in TRACKED:
        hit = r[r["title"] == t]
        tracked[t] = ({"in_2027_slate": True, "rank": int(hit.iloc[0]["rank"]),
                       "predicted_domestic_revenue": round(float(hit.iloc[0]["predicted"]))}
                      if len(hit) else
                      {"in_2027_slate": False, "rank": None, "predicted_domestic_revenue": None,
                       "note": "title not in the 2027 slate"})
    block = {"decay_config": f"{model}/{decay}", "slate_size": int(len(r)), "top10": top10, "tracked_titles": tracked}
    if base_rows is not None:
        bt = {x["title"]: x["rank"] for x in base_rows}
        vt = {x["title"]: x["rank"] for x in top10}
        block["diffs_vs_baseline"] = {
            "entered": [t for t in vt if t not in bt], "dropped": [t for t in bt if t not in vt],
            "rank_changes": [{"title": t, "baseline_rank": bt[t], "variant_rank": vt[t]}
                             for t in vt if t in bt and bt[t] != vt[t]],
            "top10_set_changed": set(bt) != set(vt), "order_changed": [x["title"] for x in top10] != list(bt),
        }
    return block


def main() -> None:
    films = load_all_films(resolve_missing_distributors="forecast")
    audit = budget_audit(films)
    folds = build_folds(films)
    f26 = folds[FORECAST_YEAR]["features"]
    sizes = {v: int(f26[v].shape[1]) for v in VARIANTS}
    assert sizes == dict(zip(VARIANTS, (116, 115, 115))), sizes
    assert not any("budget" in c or c.startswith("tentpole_density") for c in f26["variant_b_zero_budget"].columns)

    out = run_folds(folds)
    results = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for m, d in CONFIGS.items():
            results[v][f"{m}/{d}"], _ = backtest(folds, out, (v, m, d))
    for m, d in CONFIGS.items():
        if m == INCUMBENT:
            mean = results["baseline_tmdb_v2"][f"{m}/{d}"]["mean"]
            assert all(abs(mean[k] - x) < 5e-5 for k, x in BASELINE_TARGET[d].items()), mean
    bay = results["baseline_tmdb_v2"]["bayesian_ridge_v2/exp_hl7"]["mean"]
    assert abs(bay["mean_top10_hits"] - 7.0) < 1e-9 and abs(bay["mean_ndcg_at_10"] - 0.7010) < 5e-5, bay

    two = {v: {k: float(np.mean([results[v][f]["mean"][k] for f in FINALISTS]))
               for k in ("mean_top10_hits", "mean_ndcg_at_10", "mean_spearman", "mean_log_rmse")} for v in VARIANTS}

    sensitivity = {}
    for m, d in CONFIGS.items():
        base = top10_block(folds, out, "baseline_tmdb_v2", m, d)
        sensitivity[m] = {"baseline_tmdb_v2": base}
        for v in VARIANTS[1:]:
            sensitivity[m][v] = top10_block(folds, out, v, m, d, base["top10"])

    # A vs B: are they different?
    feat_equal = all(frames_equal(folds[y]["features"]["variant_a_drop_log_budget"],
                                  folds[y]["features"]["variant_b_zero_budget"]) for y in YEARS)
    pred_equal = preds_equal(out, out, "variant_a_drop_log_budget") and all(
        np.array_equal(np.asarray(out[("variant_a_drop_log_budget", m, d, y)][i]),
                       np.asarray(out[("variant_b_zero_budget", m, d, y)][i]))
        for m, d in CONFIGS.items() for y in YEARS for i in (0, 1))
    differs = not (feat_equal and pred_equal)
    audit_json = {
        "tmdb_v2_budget_columns": audit["v2_cols"],
        "tmdb_v3_budget_columns": audit["v3_cols"],
        "tmdb_v2_n_features": audit["v2"]["n_features"], "tmdb_v3_n_features": audit["v3"]["n_features"],
        "columns_changed_when_budget_set_nan": {"tmdb_v2": audit["v2"]["changed_when_budget_set_nan"],
                                                "tmdb_v3": audit["v3"]["changed_when_budget_set_nan"]},
        "tentpole_budget_threshold": TENTPOLE_BUDGET,
        "feature_counts": sizes,
        "notes": {
            "budget_features": "box_office_features.budget_features() builds log_budget; budget <= 0 is NaN and missing "
                               "values are imputed from same studio/collection medians (no has_budget flag by design).",
            "schedule_features": "schedule_features() uses budget >= TENTPOLE_BUDGET inside tentpole_density_7d/14d/28d; "
                                 "schedule_features is only part of v3_features, so these columns are in tmdb_v3, not tmdb_v2.",
            "NEW_ONLY_FEATURES": "box_office_models.py line 25 lists log_budget, has_budget, budget_year_pct in "
                                 "NEW_ONLY_FEATURES, used only by baseline_columns() to exclude new-model features from the "
                                 "old baseline; has_budget and budget_year_pct are never created. Not an input path.",
            "variant_a": "drops log_budget, the only direct budget column in tmdb_v2.",
            "variant_b": "features built from films.assign(budget=NaN) (copy; box_office_features.py untouched), then "
                         "log_budget dropped. In tmdb_v2 no other feature reads budget, so B equals A there.",
        },
        "variant_b_differs_from_variant_a": bool(differs),
        "variant_b_vs_a_check": {
            "method": "Compared A and B feature matrices (all 5 folds, NaN-aware array equality) and the models' "
                      "score/log predictions for both finalists on 2023-2027 with np.array_equal.",
            "features_identical": bool(feat_equal), "predictions_identical": bool(pred_equal),
            "tmdb_v2_budget_dependence_check": "build_features(tier=tmdb_v2) was rebuilt with budget=NaN; the only "
                                               "changed column is log_budget (see columns_changed_when_budget_set_nan).",
        },
    }

    # Perturbation invariance
    perturb = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perturb[f"random_seed_{seed}"] = films.assign(budget=rng.uniform(1e6, 4e8, len(films)).round())
    perturb["zero"] = films.assign(budget=0.0)
    b_feat_ok, base_feat_changed = {}, {}
    b_pred_ok, base_pred_changed = {}, {}
    a_feat_ok = {}
    for name, pf in perturb.items():
        pfolds = build_folds(pf)
        pout = run_folds(pfolds, VARIANTS)
        b_feat_ok[name] = all(frames_equal(pfolds[y]["features"]["variant_b_zero_budget"],
                                           folds[y]["features"]["variant_b_zero_budget"]) for y in YEARS)
        a_feat_ok[name] = all(frames_equal(pfolds[y]["features"]["variant_a_drop_log_budget"],
                                           folds[y]["features"]["variant_a_drop_log_budget"]) for y in YEARS)
        b_pred_ok[name] = preds_equal(pout, out, "variant_b_zero_budget")
        base_feat_changed[name] = not all(frames_equal(pfolds[y]["features"]["baseline_tmdb_v2"],
                                                       folds[y]["features"]["baseline_tmdb_v2"]) for y in YEARS)
        base_pred_changed[name] = not preds_equal(pout, out, "baseline_tmdb_v2")
    assert all(b_feat_ok.values()) and all(b_pred_ok.values()), (b_feat_ok, b_pred_ok)
    invariance = {
        "perturbations": {"random_seeds": list(SEEDS), "random_distribution": "uniform(1e6, 4e8) rounded, all rows",
                          "constant": [0.0]},
        "n_perturbations": len(perturb),
        "variant_b_features_identical": bool(all(b_feat_ok.values())),
        "variant_b_predictions_identical": bool(all(b_pred_ok.values())),
        "per_perturbation": {n: {"variant_b_features_identical": b_feat_ok[n], "variant_b_predictions_identical": b_pred_ok[n],
                                 "variant_a_features_identical": a_feat_ok[n],
                                 "baseline_features_changed": base_feat_changed[n],
                                 "baseline_predictions_changed": base_pred_changed[n]} for n in perturb},
        "scope": "features and predictions compared for all folds 2023-2026 backtest and 2027 forecast, both finalists",
        "baseline_sanity_contrast": {
            "baseline_features_changed": bool(all(base_feat_changed.values())),
            "baseline_predictions_changed": bool(all(base_pred_changed.values())),
            "expected": "baseline SHOULD change when budget is perturbed (log_budget is an input)",
        },
    }
    assert invariance["baseline_sanity_contrast"]["baseline_features_changed"], base_feat_changed

    payload = {
        "protocol": "Strictly < Y expanding window on 2023-2026 (features rebuilt from films <= Y), 2020-2021 x0.3 plus "
                    "the finalist's decay config, backfill_distributor='forecast' for 2027. Non-default ablation; "
                    "tmdb_v2 defaults and run_2027_pipeline.py are unchanged.",
        "finalists": FINALISTS,
        "budget_audit": audit_json,
        "variants": {v: {"n_features": sizes[v], "feature_columns": list(f26[v].columns)} for v in VARIANTS},
        "results": results,
        "two_finalist_mean": two,
        "sensitivity_2027": sensitivity,
        "budget_perturbation_invariance": invariance,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps({"sizes": sizes, "two_finalist_mean": two, "b_differs_a": differs,
                      "invariance": {k: invariance[k] for k in ("variant_b_features_identical",
                                                                "variant_b_predictions_identical", "n_perturbations")},
                      "baseline_contrast": invariance["baseline_sanity_contrast"]}, indent=2))


if __name__ == "__main__":
    main()
