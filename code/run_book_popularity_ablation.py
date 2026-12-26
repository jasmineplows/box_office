"""Isolated, NON-DEFAULT ablation: book popularity + expanded literary-adaptation keywords on top of tmdb_v2.

Book features come from data/book_popularity_cache.csv (Pass A, fetch_book_popularity.py) and are joined on
(tmdb_id, year) because tmdb ids repeat across release years. tmdb_id is attached to the films table with the same
(title, year) match that attach_tmdb uses. The default 116-feature tmdb_v2 set and run_2027_pipeline.py are untouched.

Variants (all = the 116 tmdb_v2 columns + the listed ones):
  baseline_tmdb_v2             116 features
  variant_a_lit_keywords       + kw_literary_extra (kw_novel left intact)
  variant_b_wiki_views         + wiki_book_views_prev_yr_log, wiki_book_views_available
  variant_c_openlibrary_logs   + ol_want_to_read_pre_y_log, ol_already_read_pre_y_log, ol_total_logs_pre_y_log,
                                 ol_logs_available
  variant_d_combined           A + B + C
Missing-data convention (same for every film): flags (kw_literary_extra, *_available) are 0 and counts are NaN for
films outside the 488-film target set and wherever a source is unavailable. NaN is handled by the models' own
imputation (tree models natively, SimpleImputer(median) in ridge pipelines).

Open Library cutoff: the reading-log dump starts 2017-10-27 and stores each user's *latest* shelf date, so a
"pre-Y" count for Y <= 2018 would cover at most ~2 months of 2017 and is not comparable. OL counts are therefore
treated as missing (not zero) for film years < OL_MIN_FILM_YEAR (2019); from 2019 on, pre-Y counts span >= 14 months.

Protocol is that of run_recency_decay_ablation.py / run_marvel_dc_ablation.py: strictly < Y expanding window on
2023-2026, 2020-2021 x0.3 plus the finalist's decay, backfill_distributor="forecast". Writes
outputs/book_popularity_ablation_2027.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from box_office_features import PANDEMIC_YEARS, TMDB_CACHE, load_all_films
from box_office_models import recency_weights
from run_2027_pipeline import FORECAST_YEAR, fold_split
from run_marvel_dc_ablation import BASELINE_TARGET, backtest, forecast_top10
from run_recency_decay_ablation import MODELS
from run_shootout import EVAL_YEARS, INCUMBENT, run_task

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "book_popularity_ablation_2027.json"
CACHE = ROOT / "data" / "book_popularity_cache.csv"
COVERAGE = ROOT / "data" / "book_popularity_coverage.json"

OL_MIN_FILM_YEAR = 2019
WIKI_FIRST_FILM_YEAR = 2016  # Wikimedia pageviews API starts 2015-07, so Y-1 views exist from film year 2016
CONFIGS = {INCUMBENT: "exp_hl10", "bayesian_ridge_v2": "exp_hl7"}
FINALISTS = [f"{m}/{d}" for m, d in CONFIGS.items()]
ADDED = {
    "variant_a_lit_keywords": ["kw_literary_extra"],
    "variant_b_wiki_views": ["wiki_book_views_prev_yr_log", "wiki_book_views_available"],
    "variant_c_openlibrary_logs": ["ol_want_to_read_pre_y_log", "ol_already_read_pre_y_log",
                                   "ol_total_logs_pre_y_log", "ol_logs_available"],
}
ADDED["variant_d_combined"] = [c for v in list(ADDED.values()) for c in v]
VARIANTS = ("baseline_tmdb_v2", *ADDED)
OL_COUNT_COLS = ["ol_want_to_read_pre_y_log", "ol_already_read_pre_y_log", "ol_total_logs_pre_y_log"]
SAMPLE_TITLES = ("Dune", "Project Hail Mary", "The Hunger Games", "Wicked", "Oppenheimer", "The Odyssey",
                 "Treasure Island", "Narnia: The Magician's Nephew", "The Nightingale",
                 "Tomorrow, and Tomorrow, and Tomorrow", "The Lord of the Rings: The Hunt for Gollum")


def book_features(films: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    """Per-film book columns aligned to films.index, joined on (tmdb_id, year)."""
    ids = pd.read_csv(TMDB_CACHE).drop_duplicates(["title", "release_year"])[["title", "release_year", "tmdb_id"]]
    key = films[["title", "year"]].merge(ids, left_on=["title", "year"], right_on=["title", "release_year"], how="left")
    key.index = films.index
    keyed = pd.DataFrame({"tmdb_id": key["tmdb_id"], "year": films["year"]})
    assert not cache.duplicated(["tmdb_id", "film_year"]).any()
    merged = keyed.merge(cache.rename(columns={"film_year": "year"}), on=["tmdb_id", "year"], how="left")
    merged.index = films.index
    matched = merged["title"].notna()  # cache row found for this (tmdb_id, year)

    out = pd.DataFrame(index=films.index)
    out["kw_literary_extra"] = merged["kw_literary_extra"].where(matched, 0).fillna(0).astype(int)
    wiki_ok = matched & (merged["wiki_book_views_available"] == 1) & (films["year"] >= WIKI_FIRST_FILM_YEAR)
    out["wiki_book_views_prev_yr_log"] = merged["wiki_book_views_prev_yr_log"].where(wiki_ok)
    out["wiki_book_views_available"] = wiki_ok.astype(int)
    ol_ok = matched & (merged["ol_status"] == "ok") & (films["year"] >= OL_MIN_FILM_YEAR)
    for col in OL_COUNT_COLS:
        out[col] = merged[col].where(ol_ok)
    out["ol_logs_available"] = ol_ok.astype(int)
    out["_matched"] = matched.astype(int)
    return out


def build_folds(films: pd.DataFrame, book: pd.DataFrame) -> dict:
    folds = {}
    for year in [*EVAL_YEARS, FORECAST_YEAR]:
        visible, base = fold_split(films, year)
        assert base.shape[1] == 116, base.shape
        folds[year] = {
            "train": visible[visible["year"] < year], "eval": visible[visible["year"] == year],
            "features": {v: pd.concat([base, book.loc[base.index, ADDED[v]]], axis=1) if v in ADDED else base
                         for v in VARIANTS},
        }
    return folds


def task(folds, variant, model, scheme, year):
    f = folds[year]
    X, train, ev = f["features"][variant], f["train"], f["eval"]
    w = recency_weights(train["year"], year, PANDEMIC_YEARS, scheme)
    return (MODELS[model], X.loc[train.index], train["log_revenue"], train["year"], w, X.loc[ev.index])


def leakage_audit(cache: pd.DataFrame) -> dict:
    wiki = cache[cache["wiki_book_views_available"] == 1]
    max_months = wiki["film_year"].map(lambda y: 6 if y == WIKI_FIRST_FILM_YEAR else 12)
    # a window of m months ending (Y-1)-12-31 starts at (Y-1)-12-31 minus m months; it never extends past Y-1
    wiki_ok = bool((wiki["film_year"] >= WIKI_FIRST_FILM_YEAR).all()
                   and (wiki["wiki_views_window_months"] <= max_months).all()
                   and (wiki["wiki_views_window_months"] >= 1).all())
    dated = cache.dropna(subset=["max_log_date"])
    ol_years = pd.to_datetime(dated["max_log_date"]).dt.year
    ol_ok = bool((ol_years < dated["film_year"]).all())
    return {
        "wiki_window_end_ok": wiki_ok,
        "wiki_check": f"{len(wiki)} films with views: all film_year >= {WIKI_FIRST_FILM_YEAR} and window_months <= 12 "
                      "(<= 6 for 2016); windows are defined to end at (Y-1)-12-31 by fetch_book_popularity.py.",
        "ol_log_dates_ok": ol_ok,
        "ol_check": f"{len(dated)} films with OL logs: every max_log_date year < film_year "
                    f"(latest margin: {int((dated['film_year'] - ol_years).min())} year(s)).",
        "ol_usage_cutoff": f"OL counts used only for film_year >= {OL_MIN_FILM_YEAR}; earlier years are NaN with "
                           "ol_logs_available=0 (dump starts 2017-10-27 and keeps each user's latest shelf date).",
        "notes": [
            "2016 films: Wikipedia views cover only Jul-Dec 2015 (6 months; the pageviews API starts 2015-07), so the "
            "2016 value is roughly half-year and not comparable with 12-month later years. 2010-2015 are NaN.",
            "2027 films: the Y-1 = 2026 Wikipedia window includes a partial December 2026 (data pulled before "
            "2026-12-31) and OL logs run to 2026-11-30; 2027 book features are therefore slightly understated "
            "versus complete-year training rows. 2027 is forecast-only and never in a training or scoring fold of "
            "the 2023-2026 backtest.",
            "Backtest folds for year Y use only cache columns dated < Y; training rows keep their own pre-Y values.",
        ],
    }


def sanity_samples(cache: pd.DataFrame) -> list:
    rows = []
    for title in SAMPLE_TITLES:
        hit = cache[cache["title"].str.contains(title, regex=False)]
        if title == "Dune":
            hit = cache[cache["title"].str.startswith("Dune")]
        if title == "The Hunger Games":
            hit = cache[cache["title"].str.startswith("The Hunger Games")]
        if title == "Wicked":
            hit = cache[cache["title"].str.startswith("Wicked")]
        for _, r in hit.sort_values("film_year").iterrows():
            def val(c):
                return None if pd.isna(r[c]) else (r[c].item() if hasattr(r[c], "item") else r[c])
            rows.append({
                "query": title, "title": r["title"], "film_year": int(r["film_year"]),
                "kw_novel": int(r["kw_novel"]), "kw_literary_extra": int(r["kw_literary_extra"]),
                "wiki_book_title": val("wiki_book_title"), "wiki_resolution_method": val("wiki_resolution_method"),
                "wiki_views_prev_yr": val("wiki_views_prev_yr"), "wiki_views_window_months": val("wiki_views_window_months"),
                "ol_want_to_read_pre_y": val("ol_want_to_read_pre_y"), "ol_already_read_pre_y": val("ol_already_read_pre_y"),
                "ol_total_logs_pre_y": val("ol_total_logs_pre_y"), "ol_max_log_date": val("max_log_date"),
                "ol_used_in_model": bool(r["film_year"] >= OL_MIN_FILM_YEAR and r["ol_status"] == "ok"),
            })
    return rows


def pick(results: dict) -> tuple[str, dict]:
    """Average each variant's 2023-2026 means over both finalists; never judge on 2026 alone."""
    table = {}
    for v in VARIANTS:
        ms = [results[v][f]["mean"] for f in FINALISTS]
        table[v] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    base = table["baseline_tmdb_v2"]
    passing = [v for v in VARIANTS[1:]
               if table[v]["mean_top10_hits"] >= base["mean_top10_hits"] - 1e-9
               and table[v]["mean_ndcg_at_10"] > base["mean_ndcg_at_10"]
               and table[v]["mean_spearman"] >= base["mean_spearman"] - 0.005]
    best = max(passing, key=lambda v: (round(table[v]["mean_top10_hits"], 9), round(table[v]["mean_ndcg_at_10"], 9)),
               default="baseline_tmdb_v2")
    return best, {"table": table, "passing": passing}


def main() -> None:
    films = load_all_films(resolve_missing_distributors="forecast")
    cache = pd.read_csv(CACHE)
    coverage = json.loads(COVERAGE.read_text())
    book = book_features(films, cache)
    folds = build_folds(films, book)

    keys = [(v, m, d) for v in VARIANTS for m, d in CONFIGS.items()]
    full = [(*k, y) for k in keys for y in [*EVAL_YEARS, FORECAST_YEAR]]
    outs = Parallel(n_jobs=8)(delayed(run_task)(*task(folds, *k)) for k in full)
    bad = [o for o in outs if isinstance(o, str)]
    if bad:
        raise RuntimeError(bad[0])
    out = dict(zip(full, outs))

    results = {v: {} for v in VARIANTS}
    for v, m, d in keys:
        results[v][f"{m}/{d}"], _ = backtest(folds, out, (v, m, d))
    for m, d in CONFIGS.items():
        if m == INCUMBENT:
            mean = results["baseline_tmdb_v2"][f"{m}/{d}"]["mean"]
            assert all(abs(mean[k] - x) < 5e-5 for k, x in BASELINE_TARGET[d].items()), mean

    sensitivity = {m: {v: {"decay_config": f"{m}/{d}", "top10": forecast_top10(folds, out, (v, m, d))}
                       for v in VARIANTS} for m, d in CONFIGS.items()}

    # overlap of kw_literary_extra with kw_novel (target-set counts from the cache, plus all-years film counts)
    both = int(((cache["kw_novel"] == 1) & (cache["kw_literary_extra"] == 1)).sum())
    overlap = {
        "cache_target_films": int(len(cache)), "kw_novel": int(cache["kw_novel"].sum()),
        "kw_literary_extra": int(cache["kw_literary_extra"].sum()), "both": both,
        "literary_extra_only": int(((cache["kw_novel"] == 0) & (cache["kw_literary_extra"] == 1)).sum()),
        "coverage_json_kw_overlap": coverage.get("kw_overlap"),
        "films_in_model_table_with_literary_extra": int(book["kw_literary_extra"].sum()),
        "models_with_book_row_matched": int(book["_matched"].sum()),
    }
    availability = {
        "wiki_available_rows_by_year": {str(y): int(n) for y, n in
                                        book.groupby(films["year"])["wiki_book_views_available"].sum().items()},
        "ol_available_rows_by_year": {str(y): int(n) for y, n in
                                      book.groupby(films["year"])["ol_logs_available"].sum().items()},
    }

    best, sel = pick(results)
    t = sel["table"]
    choice = {"baseline_tmdb_v2": "baseline"}.get(best, best.split("_")[0] + "_" + best.split("_")[1])
    rationale = (
        "Judged on 2023-2026 means averaged over both finalists (never 2026 alone): "
        + "; ".join(f"{v}: hits {t[v]['mean_top10_hits']:.3f}, NDCG {t[v]['mean_ndcg_at_10']:.4f}, "
                    f"Spearman {t[v]['mean_spearman']:.4f}, Log-RMSE {t[v]['mean_log_rmse']:.4f}" for v in VARIANTS)
        + ". Rule: a variant must not lower mean hits, must raise mean NDCG@10 and keep Spearman within 0.005 of "
          "baseline; among passers pick the highest hits then NDCG, otherwise keep baseline. "
        + (f"Passing: {sel['passing'] or 'none'}. " if sel["passing"] else "No variant passed. ")
        + f"Decision: {'keep the baseline tmdb_v2 feature set' if best == 'baseline_tmdb_v2' else 'adopt ' + best}. "
        "With four 10-film slates a one-hit total difference (0.25 mean) is within noise; this ablation does not "
        "change the default pipeline or its predictions."
    )

    payload = {
        "protocol": "Strictly < Y expanding window on 2023-2026 (features rebuilt from films <= Y), 2020-2021 x0.3 plus "
                    "the finalist's decay config, backfill_distributor='forecast' for 2027. Book features joined on "
                    "(tmdb_id, year). Non-default ablation; tmdb_v2 defaults are unchanged.",
        "finalists": FINALISTS,
        "missing_data_convention": "Flags 0 and counts NaN for films outside the 488-film target set or where a source "
                                   "is unavailable; availability indicators mark usable rows.",
        "variants": {
            "baseline_tmdb_v2": {"feature_columns": list(folds[FORECAST_YEAR]["features"]["baseline_tmdb_v2"].columns)},
            **{v: {"added_features": ADDED[v], "n_features": 116 + len(ADDED[v]),
                   "feature_columns": list(folds[FORECAST_YEAR]["features"][v].columns)} for v in ADDED},
        },
        "literary_keyword_overlap": overlap,
        "feature_availability": availability,
        "open_library_cutoff": f"film_year >= {OL_MIN_FILM_YEAR}; earlier years NaN (dump starts 2017-10-27, latest shelf dates).",
        "results": results,
        "sensitivity_2027": sensitivity,
        "leakage_audit": leakage_audit(cache),
        "coverage_stats": coverage,
        "sanity_check_samples": sanity_samples(cache),
        "recommendation": {"choice": choice, "selected_variant": best, "rationale": rationale,
                           "mean_by_variant_averaged_over_finalists": t, "passing_variants": sel["passing"]},
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps({"table": t, "choice": best}, indent=2))


if __name__ == "__main__":
    main()
