"""Isolated, NON-DEFAULT ablation: split kw_marvel_dc into kw_marvel / kw_dc (and fix the missing DCU keyword).

Variants (tmdb_v2 defaults in box_office_features.py are untouched; the variants are built here by replacing the
kw_marvel_dc column of the default feature matrix in place):
  baseline_tmdb_v2         116 feats, combined kw_marvel_dc
  variant_a_kw_only        117 feats, kw_marvel + kw_dc from TMDB keywords
  variant_b_kw_and_company 117 feats, same plus production_company_names match
Protocol is that of run_recency_decay_ablation.py: strictly < Y expanding window on 2023-2026, 2020-2021 x0.3,
distributor backfill "forecast". Writes outputs/marvel_dc_ablation_2027.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from box_office_features import KEYWORD_GROUPS, PANDEMIC_YEARS, load_all_films
from box_office_models import evaluate, recency_weights
from run_2027_pipeline import FORECAST_YEAR, fold_split
from run_recency_decay_ablation import MODELS, ranked_row
from run_shootout import EVAL_YEARS, INCUMBENT, METRICS, run_task, summarize

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "marvel_dc_ablation_2027.json"
BASE_COL = "kw_marvel_dc"
KW_MARVEL = ("marvel cinematic universe", "(mcu)", "marvel comics")
KW_DC = ("dc extended universe", "dc comics", "dc universe (dcu)", "(dcu)")
CO_MARVEL = ("marvel studios", "marvel entertainment")
CO_DC = ("dc studios", "dc films", "dc entertainment", "dc comics")
VARIANTS = ("baseline_tmdb_v2", "variant_a_kw_only", "variant_b_kw_and_company")
CONFIGS = {  # finalist -> (decay scheme, flat)
    INCUMBENT: ("exp_hl10", "flat"),
    "bayesian_ridge_v2": ("exp_hl7", "flat"),
}
BASELINE_TARGET = {
    "exp_hl10": {"mean_top10_hits": 6.75, "mean_ndcg_at_10": 0.6806, "mean_spearman": 0.7567, "mean_log_rmse": 0.9207},
    "flat": {"mean_top10_hits": 6.50, "mean_ndcg_at_10": 0.6213, "mean_spearman": 0.7594, "mean_log_rmse": 0.9233},
}
SONY_MARVEL = ("Spider-Verse", "Venom", "Morbius", "Kraven", "Madame Web", "Spider-Man")
WARNER_DC = ("The Batman", "Joker", "Superman", "Supergirl", "Clayface", "Man of Tomorrow")


def any_match(text: pd.Series, needles) -> pd.Series:
    low = text.fillna("").str.lower()
    return low.map(lambda t: int(any(n in t for n in needles)))


def variant_columns(films: pd.DataFrame) -> dict:
    kw_m, kw_d = any_match(films["keywords"], KW_MARVEL), any_match(films["keywords"], KW_DC)
    co_m = any_match(films["production_company_names"], CO_MARVEL)
    co_d = any_match(films["production_company_names"], CO_DC)
    return {
        "variant_a_kw_only": {"kw_marvel": kw_m, "kw_dc": kw_d},
        "variant_b_kw_and_company": {"kw_marvel": (kw_m | co_m).astype(int), "kw_dc": (kw_d | co_d).astype(int)},
    }


def with_variant(base: pd.DataFrame, cols) -> pd.DataFrame:
    if cols is None:
        return base
    pos = list(base.columns).index(BASE_COL)
    out = base.drop(columns=BASE_COL)
    for i, (name, series) in enumerate(cols.items()):
        out.insert(pos + i, name, series.loc[out.index])
    return out


def build_folds(films: pd.DataFrame) -> dict:
    extra = variant_columns(films)
    folds = {}
    for year in [*EVAL_YEARS, FORECAST_YEAR]:
        visible, base = fold_split(films, year)
        assert (base[BASE_COL] == any_match(visible["keywords"], KEYWORD_GROUPS[BASE_COL])).all()
        folds[year] = {
            "train": visible[visible["year"] < year], "eval": visible[visible["year"] == year],
            "features": {v: with_variant(base, extra.get(v)) for v in VARIANTS},
        }
    return folds


def task(folds, variant, model, scheme, year):
    f = folds[year]
    X, train, ev = f["features"][variant], f["train"], f["eval"]
    w = recency_weights(train["year"], year, PANDEMIC_YEARS, scheme)
    return (MODELS[model], X.loc[train.index], train["log_revenue"], train["year"], w, X.loc[ev.index])


def run_all(folds, keys, years):
    full = [(*k, y) for k in keys for y in years]
    outs = Parallel(n_jobs=8)(delayed(run_task)(*task(folds, *k)) for k in full)
    bad = [o for o in outs if isinstance(o, str)]
    if bad:
        raise RuntimeError(bad[0])
    return dict(zip(full, outs))


def backtest(folds, out, key):
    per_year, detail = {}, {}
    for year in EVAL_YEARS:
        ev = folds[year]["eval"]
        score, log = out[(*key, year)]
        r = evaluate(ev["title"].reset_index(drop=True), ev["domestic_revenue"].reset_index(drop=True), score, log,
                     int(folds[year]["train"]["year"].max()))
        per_year[str(year)] = {m: r[m] for m in METRICS}
        detail[year] = (r["predicted_top10"], r["actual_top10"])
    return {"per_year": per_year, "mean": summarize(per_year)}, detail


def forecast_top10(folds, out, key):
    slate = folds[FORECAST_YEAR]["eval"].reset_index(drop=True)
    score, log = out[(*key, FORECAST_YEAR)]
    r = slate.assign(score=score, predicted=np.expm1(log)).sort_values("score", ascending=False, kind="stable")
    r["rank"] = range(1, len(r) + 1)
    return [ranked_row(x) for _, x in r.head(10).iterrows()]


def diff_2026(pred, actual, base_pred):
    hits = [t for t in pred if t in actual]
    return {
        "predicted_top10": pred, "hits": hits, "n_hits": len(hits),
        "misses": [t for t in actual if t not in pred], "false_positives": [t for t in pred if t not in actual],
        "actual_top10": actual,
        "changed_vs_baseline": {
            "top10_set_changed": set(pred) != set(base_pred), "order_changed": pred != base_pred,
            "entered": [t for t in pred if t not in base_pred], "dropped": [t for t in base_pred if t not in pred],
        },
    }


def tokens(text, needles):
    return [t for t in str(text).split("|") if any(n in t.lower() for n in needles)]


def audit(films, cols):
    base = any_match(films["keywords"], KEYWORD_GROUPS[BASE_COL])
    a, b = cols["variant_a_kw_only"], cols["variant_b_kw_and_company"]

    def rec(i):
        r = films.loc[i]
        co = r["production_company_names"]
        return {"title": r["title"], "year": int(r["year"]),
                "matched_keywords": tokens(r["keywords"], KW_MARVEL + KW_DC + KEYWORD_GROUPS[BASE_COL]),
                "production_companies": str(co) if pd.notna(co) else "",
                "baseline": int(base[i]), "a_marvel": int(a["kw_marvel"][i]), "a_dc": int(a["kw_dc"][i]),
                "b_marvel": int(b["kw_marvel"][i]), "b_dc": int(b["kw_dc"][i])}

    a_diff = films.index[(base != (a["kw_marvel"] | a["kw_dc"])) | ((a["kw_marvel"] + a["kw_dc"]) > 1)]
    b_diff = films.index[(a["kw_marvel"] != b["kw_marvel"]) | (a["kw_dc"] != b["kw_dc"])]
    canonical = ("marvel cinematic universe (mcu)", "dc universe (dcu)")
    accidents = []
    for i in films.index:
        for t in str(films.at[i, "keywords"]).split("|"):
            tl = t.lower()
            if any(n in tl for n in ("(mcu)", "(dcu)")) and tl not in canonical:
                accidents.append({"title": films.at[i, "title"], "year": int(films.at[i, "year"]), "keyword": t})
    cos = []
    for i in b_diff:
        for t in str(films.at[i, "production_company_names"]).split("|"):
            if any(n in t.lower() for n in CO_MARVEL + CO_DC):
                cos.append({"title": films.at[i, "title"], "year": int(films.at[i, "year"]), "company": t})
    b_overlap = films.index[(b["kw_marvel"] == 1) & (b["kw_dc"] == 1)]
    a_overlap = films.index[(a["kw_marvel"] == 1) & (a["kw_dc"] == 1)]

    def named(names):
        idx = films.index[films["title"].map(lambda t: any(n.lower() in t.lower() for n in names))]
        return sorted((rec(i) for i in idx), key=lambda r: (r["year"], r["title"]))

    return {
        "variant_a_vs_baseline": {
            "n_titles": len(a_diff), "titles": [rec(i) for i in a_diff],
            "note": "Rows where kw_marvel_dc != kw_marvel|kw_dc, or where both fire."},
        "variant_b_vs_variant_a": {
            "n_titles": len(b_diff), "titles": [rec(i) for i in b_diff], "company_matches": cos,
            "note": "Titles whose flags change only because of the production-company match."},
        "marvel_dc_overlap": {
            "variant_a_titles_with_both_flags": [films.at[i, "title"] for i in a_overlap],
            "variant_b_titles_with_both_flags": [films.at[i, "title"] for i in b_overlap],
            "zero_overlap": bool(len(a_overlap) == 0 and len(b_overlap) == 0)},
        "substring_accidents": {
            "description": "Keyword tokens containing '(mcu)'/'(dcu)' other than the canonical "
                           "'marvel cinematic universe (mcu)' / 'dc universe (dcu)'.", "found": accidents},
        "sony_marvel_titles": named(SONY_MARVEL),
        "warner_dc_titles": named(WARNER_DC),
    }


def main() -> None:
    films = load_all_films(resolve_missing_distributors="forecast")
    folds = build_folds(films)
    cols = variant_columns(films)
    keys = [(v, m, s) for v in VARIANTS for m, schemes in CONFIGS.items() for s in schemes]
    out = run_all(folds, keys, [*EVAL_YEARS, FORECAST_YEAR])

    results = {v: {} for v in VARIANTS}
    details = {}
    for v, m, s in keys:
        entry, detail = backtest(folds, out, (v, m, s))
        results[v][f"{m}/{s}"] = entry
        details[(v, m, s)] = detail
    for s, target in BASELINE_TARGET.items():
        mean = results["baseline_tmdb_v2"][f"{INCUMBENT}/{s}"]["mean"]
        assert all(abs(mean[k] - x) < 5e-5 for k, x in target.items()), (s, mean)

    hits_diff = {}
    for v in VARIANTS[1:]:
        hits_diff[v] = {}
        for m, (decay, _) in CONFIGS.items():
            pred, actual = details[(v, m, decay)][2026]
            base_pred, _ = details[("baseline_tmdb_v2", m, decay)][2026]
            hits_diff[v][m] = {"config": f"{m}/{decay}", **diff_2026(pred, actual, base_pred),
                               "baseline": diff_2026(base_pred, actual, base_pred)}

    sensitivity = {
        m: {v: {"decay_config": f"{m}/{decay}", "top10": forecast_top10(folds, out, (v, m, decay)),
                "flat_reference": forecast_top10(folds, out, (v, m, "flat"))} for v in VARIANTS}
        for m, (decay, _) in CONFIGS.items()
    }

    def score(v):
        ms = [results[v][f"{m}/{d}"]["mean"] for m, (d, _) in CONFIGS.items()]
        return (sum(x["mean_top10_hits"] for x in ms) / 2, sum(x["mean_ndcg_at_10"] for x in ms) / 2)

    table = {v: score(v) for v in VARIANTS}
    best = max(VARIANTS, key=lambda v: (round(table[v][0], 9), round(table[v][1], 9)))
    choice = {"baseline_tmdb_v2": "baseline", "variant_a_kw_only": "variant_a",
              "variant_b_kw_and_company": "variant_b"}[best]
    rationale = (
        "Judged on 2023-2026 means (never 2026 alone), averaging the two finalists' decay configs: "
        + "; ".join(f"{v}: hits {table[v][0]:.3f}, NDCG {table[v][1]:.4f}" for v in VARIANTS)
        + f". Rule: highest mean hits, then mean NDCG@10, ties to baseline (listed first). Selected {choice}. "
        "With four 10-film slates a one-hit total difference (0.25 mean) is within noise; this ablation does "
        "not change the default tmdb_v2 feature set."
    )

    payload = {
        "protocol": "Expanding window, strictly < Y training on 2023-2026 (features rebuilt from films <= Y), "
                    "2020-2021 weighted 0.3 plus the finalist's decay config, backfill_distributor='forecast' for "
                    "2027. Non-default ablation; tmdb_v2 defaults are unchanged.",
        "definitions": {"kw_marvel": list(KW_MARVEL), "kw_dc": list(KW_DC), "company_marvel": list(CO_MARVEL),
                        "company_dc": list(CO_DC), "baseline_kw_marvel_dc": list(KEYWORD_GROUPS[BASE_COL])},
        "variants": {v: {"feature_columns": list(folds[FORECAST_YEAR]["features"][v].columns)} for v in VARIANTS},
        "results": results,
        "hits_2026_diff": hits_diff,
        "sensitivity_2027": sensitivity,
        "matched_titles_audit": audit(films, cols),
        "recommendation": {"choice": choice, "rationale": rationale,
                           "mean_hits_ndcg_by_variant": {v: list(table[v]) for v in VARIANTS}},
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps({"table": table, "choice": choice}, indent=2))


if __name__ == "__main__":
    main()
