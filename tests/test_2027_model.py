"""Acceptance tests for the 2027 US domestic box office prediction model & shootout."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_SCRIPT = REPO_ROOT / "code" / "run_2027_pipeline.py"
COMPARISON_JSON = REPO_ROOT / "outputs" / "model_comparison_2027.json"
SHOOTOUT_JSON = REPO_ROOT / "outputs" / "model_shootout_2027.json"
PREDICTIONS_CSV = REPO_ROOT / "outputs" / "predictions_2027_top10.csv"
BOM_2026_CSV = REPO_ROOT / "data" / "bom_2026_actuals.csv"
SLATE_2027_CSV = REPO_ROOT / "data" / "slate_2027.csv"
TMDB_CACHE_CSV = REPO_ROOT / "data" / "tmdb_metadata_cache.csv"

FORBIDDEN_LEAKAGE_TOKENS = (
    "popularity",
    "vote_average",
    "vote_count",
    "domestic_revenue",
    "revenue_domestic",
    "trend",
    "youtube",
    "trailer",
    "box_office",
    "actual",
)
FORBIDDEN_EXACT_COLS = {"revenue", "log_revenue", "rank"}


@pytest.fixture(scope="session")
def pipeline_outputs():
    assert PIPELINE_SCRIPT.exists(), f"Missing pipeline script: {PIPELINE_SCRIPT}"
    result = subprocess.run(
        [sys.executable, str(PIPELINE_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, (
        f"Pipeline exited with {result.returncode}\n"
        f"STDOUT:\n{result.stdout[-2000:]}\nSTDERR:\n{result.stderr[-2000:]}"
    )
    assert COMPARISON_JSON.exists(), f"Missing {COMPARISON_JSON}"
    assert PREDICTIONS_CSV.exists(), f"Missing {PREDICTIONS_CSV}"
    with COMPARISON_JSON.open("r", encoding="utf-8") as f:
        comparison = json.load(f)
    preds = pd.read_csv(PREDICTIONS_CSV)
    return comparison, preds


def test_real_data_files_present(pipeline_outputs):
    assert BOM_2026_CSV.exists(), f"Missing 2026 actuals dataset: {BOM_2026_CSV}"
    df_2026 = pd.read_csv(BOM_2026_CSV)
    assert len(df_2026) >= 50, f"Expected >= 50 2026 movies, got {len(df_2026)}"
    assert "title" in df_2026.columns and "domestic_revenue" in df_2026.columns
    assert (df_2026["domestic_revenue"].dropna() > 0).sum() >= 50

    assert SLATE_2027_CSV.exists(), f"Missing 2027 theatrical slate: {SLATE_2027_CSV}"
    df_2027 = pd.read_csv(SLATE_2027_CSV)
    assert len(df_2027) >= 30, f"Expected >= 30 2027 movies, got {len(df_2027)}"
    assert {"title", "release_date", "distributor"}.issubset(df_2027.columns)
    assert df_2027["release_date"].astype(str).str.startswith("2027-").all()


def test_tmdb_cache_present(pipeline_outputs):
    assert TMDB_CACHE_CSV.exists(), f"Missing cached TMDB metadata file: {TMDB_CACHE_CSV}"
    tmdb = pd.read_csv(TMDB_CACHE_CSV)
    assert len(tmdb) >= 1000, f"Expected >= 1000 TMDB-enriched rows, got {len(tmdb)}"
    required = {
        "tmdb_id",
        "collection_id",
        "director_ids",
        "cast_ids",
        "production_company_ids",
        "budget",
        "keywords",
        "certification",
        "overview",
        "tagline",
    }
    assert required.issubset(tmdb.columns), f"Missing TMDB cache columns: {required - set(tmdb.columns)}"


def test_zero_post_release_leakage(pipeline_outputs):
    comparison, _ = pipeline_outputs
    feat_cols = comparison.get("feature_columns", [])
    assert isinstance(feat_cols, list) and len(feat_cols) >= 10, (
        "outputs/model_comparison_2027.json must expose non-empty feature_columns list"
    )
    for col in feat_cols:
        low = str(col).lower()
        assert low not in FORBIDDEN_EXACT_COLS, f"Forbidden target/leakage column used: {col}"
        for tok in FORBIDDEN_LEAKAGE_TOKENS:
            assert tok not in low, f"Forbidden post-release leakage feature used: {col}"


def test_leakage_free_temporal_validation(pipeline_outputs):
    comparison, _ = pipeline_outputs
    years = comparison.get("validation_years", [])
    for required_year in (2023, 2024, 2025, 2026):
        assert required_year in years, f"Missing validation year {required_year} in {years}"

    per_year = comparison["per_year"]
    for y in years:
        entry = per_year[str(y)]
        for model_key in ("baseline", "new_model"):
            m = entry[model_key]
            assert m["train_max_year"] < y, f"Temporal leakage in {model_key} for year {y}"
            assert m["n_eval"] >= 40, f"Too few eval movies ({m['n_eval']}) for year {y}"
            assert 0 <= m["top10_hits"] <= 10
            assert math.isclose(m["top10_recall"], m["top10_hits"] / 10.0, abs_tol=1e-6)
            assert 0.0 <= m["ndcg_at_10"] <= 1.0
            assert -1.0 <= m["spearman"] <= 1.0
            assert m["log_rmse"] > 0 and math.isfinite(m["log_rmse"])
            assert len(m["predicted_top10"]) == 10
            assert len(m["actual_top10"]) == 10


def test_new_model_beats_baseline_and_holds_bar(pipeline_outputs):
    comparison, _ = pipeline_outputs
    summary = comparison["summary"]
    base = summary["baseline"]
    new = summary["new_model"]

    assert new["mean_top10_hits"] > base["mean_top10_hits"], (
        f"New model mean Top-10 hits ({new['mean_top10_hits']:.3f}) <= baseline ({base['mean_top10_hits']:.3f})"
    )
    assert new["mean_ndcg_at_10"] > base["mean_ndcg_at_10"], (
        f"New model mean NDCG@10 ({new['mean_ndcg_at_10']:.4f}) <= baseline ({base['mean_ndcg_at_10']:.4f})"
    )
    assert new["mean_spearman"] > base["mean_spearman"], (
        f"New model mean Spearman ({new['mean_spearman']:.4f}) <= baseline ({base['mean_spearman']:.4f})"
    )
    assert new["mean_log_rmse"] < base["mean_log_rmse"], (
        f"New model mean Log-RMSE ({new['mean_log_rmse']:.4f}) >= baseline ({base['mean_log_rmse']:.4f})"
    )
    assert new["mean_top10_hits"] >= 6.0, (
        f"Selected model mean Top-10 hits ({new['mean_top10_hits']:.3f}) fell below zero-budget default (6.00)"
    )


def test_shootout_and_ablations_artifact(pipeline_outputs):
    assert SHOOTOUT_JSON.exists(), f"Missing shootout artifact: {SHOOTOUT_JSON}"
    with SHOOTOUT_JSON.open("r", encoding="utf-8") as f:
        shootout = json.load(f)

    assert shootout.get("selected_model"), "shootout JSON must record selected_model"
    assert shootout.get("selection_rationale"), "shootout JSON must record selection_rationale"
    assert isinstance(shootout.get("skipped_models"), dict) and len(shootout["skipped_models"]) >= 1

    feat_abl = shootout.get("feature_ablations", {})
    for tier in ("non_tmdb", "tmdb_v2", "tmdb_v3"):
        assert tier in feat_abl, f"Missing feature ablation tier: {tier}"
        for y in ("2023", "2024", "2025", "2026"):
            assert y in feat_abl[tier]["per_year"], f"Missing year {y} in feature ablation {tier}"
        mean = feat_abl[tier]["mean"]
        for metric in ("mean_top10_hits", "mean_ndcg_at_10", "mean_spearman", "mean_log_rmse"):
            assert metric in mean and math.isfinite(mean[metric])

    models = shootout.get("models", {})
    assert len(models) >= 15, f"Expected >= 15 shootout/ablation models, got {len(models)}"
    for name, entry in models.items():
        for y in ("2023", "2024", "2025", "2026"):
            assert y in entry["per_year"], f"Missing year {y} for shootout model {name}"
        mean = entry["mean"]
        for metric in ("mean_top10_hits", "mean_ndcg_at_10", "mean_spearman", "mean_log_rmse"):
            assert metric in mean and math.isfinite(mean[metric]), f"Invalid {metric} for {name}"


def test_2027_top10_predictions_valid_and_distributor_resolved(pipeline_outputs):
    comparison, preds = pipeline_outputs
    required_cols = {
        "rank",
        "title",
        "release_date",
        "distributor",
        "predicted_domestic_revenue",
        "score",
    }
    assert required_cols.issubset(preds.columns), f"Missing columns: {required_cols - set(preds.columns)}"
    assert len(preds) == 10, f"Expected 10 rows, got {len(preds)}"
    assert list(preds["rank"]) == list(range(1, 11))
    assert preds["title"].astype(str).str.strip().ne("").all()
    assert preds["title"].nunique() == 10
    assert preds["release_date"].astype(str).str.startswith("2027-").all()
    assert preds["predicted_domestic_revenue"].notna().all()
    assert (preds["predicted_domestic_revenue"] > 0).all()
    assert preds["score"].notna().all()
    assert preds["score"].is_monotonic_decreasing, "Predictions must be sorted descending by score"

    bad_dist = {"", "-", "—", "nan", "none", "n/a", "unknown"}
    for dist in preds["distributor"].astype(str).str.strip():
        assert dist.lower() not in bad_dist, f"Unresolved/placeholder distributor in 2027 Top 10: {dist!r}"

    json_top10 = comparison.get("predictions_2027_top10", [])
    assert len(json_top10) == 10
    assert [row["title"] for row in json_top10] == list(preds["title"])


RECENCY_JSON = REPO_ROOT / "outputs" / "recency_decay_ablation_2027.json"
RECENCY_SCHEMES = ("flat", "exp_hl3", "exp_hl5", "exp_hl7", "exp_hl10", "step_pre2020_0.5")
RECENCY_MODELS = ("v2_blend_913bd8a", "bayesian_ridge_v2", "xgb_reg_v2")
METRIC_KEYS = ("top10_hits", "ndcg_at_10", "spearman", "log_rmse")


def _check_run(entry, label):
    for year in ("2023", "2024", "2025", "2026"):
        assert year in entry["per_year"], f"Missing year {year} in {label}"
        for metric in METRIC_KEYS:
            value = entry["per_year"][year][metric]
            assert math.isfinite(value), f"Non-finite {metric} in {label} {year}"
    for metric in METRIC_KEYS:
        key = f"mean_{metric}"
        assert key in entry["mean"] and math.isfinite(entry["mean"][key]), f"Missing {key} in {label}"


def test_recency_decay_ablation_artifact(pipeline_outputs):
    assert RECENCY_JSON.exists(), f"Missing recency-decay artifact: {RECENCY_JSON}"
    with RECENCY_JSON.open("r", encoding="utf-8") as f:
        recency = json.load(f)

    schemes = recency["weight_schemes"]
    for scheme in RECENCY_SCHEMES:
        assert scheme in schemes, f"Missing weight scheme: {scheme}"
        for model in RECENCY_MODELS:
            assert model in schemes[scheme], f"Missing model {model} under scheme {scheme}"
            _check_run(schemes[scheme][model], f"{scheme}/{model}")
    flat = schemes["flat"]["v2_blend_913bd8a"]
    assert math.isclose(flat["mean"]["mean_top10_hits"], 6.50, abs_tol=1e-9)
    assert math.isclose(flat["mean"]["mean_ndcg_at_10"], 0.6213, abs_tol=5e-5)
    assert math.isclose(flat["mean"]["mean_spearman"], 0.7594, abs_tol=5e-5)
    assert math.isclose(flat["mean"]["mean_log_rmse"], 0.9233, abs_tol=5e-5)
    assert [flat["per_year"][y]["top10_hits"] for y in ("2023", "2024", "2025", "2026")] == [4, 7, 8, 7]

    fatigue = recency["franchise_fatigue_ablation"]
    added = fatigue["added_features"]
    assert len(added) >= 4, f"Expected >= 4 fatigue features, got {added}"
    for feature in added:
        low = str(feature).lower()
        assert low not in FORBIDDEN_EXACT_COLS, f"Forbidden fatigue feature: {feature}"
        for tok in FORBIDDEN_LEAKAGE_TOKENS:
            assert tok not in low, f"Forbidden leakage token in fatigue feature: {feature}"
    for model in RECENCY_MODELS:
        assert model in fatigue["models"], f"Missing model {model} in fatigue ablation"
        _check_run(fatigue["models"][model], f"fatigue/{model}")
    assert "combined_best_decay_plus_fatigue" in fatigue, "Missing combined decay+fatigue section"

    sensitivity = recency["sensitivity_2027"]
    for model in RECENCY_MODELS:
        assert model in sensitivity, f"Missing model {model} in sensitivity_2027"
    blob = json.dumps(sensitivity)
    for title in (
        "Avengers: Secret Wars",
        "Spider-Man: Beyond the Spider-Verse",
        "Star Wars: Starfighter",
        "Frozen III",
        "Man of Tomorrow",
    ):
        assert title in blob, f"sensitivity_2027 must include {title}"

    decision = recency["selection_decision"]
    assert decision.get("active_model"), "selection_decision must record active_model"
    assert isinstance(decision.get("variants_evaluated"), list) and decision["variants_evaluated"]
    assert decision.get("rationale")


MARVEL_DC_JSON = REPO_ROOT / "outputs" / "marvel_dc_ablation_2027.json"
MARVEL_DC_VARIANTS = {"baseline_tmdb_v2": 116, "variant_a_kw_only": 117, "variant_b_kw_and_company": 117}
MARVEL_DC_CONFIGS = (
    "v2_blend_913bd8a/exp_hl10",
    "v2_blend_913bd8a/flat",
    "bayesian_ridge_v2/exp_hl7",
    "bayesian_ridge_v2/flat",
)
EXP_HL10_PREDICTIONS_7D94A58 = [
    (1, "Spider-Man: Beyond the Spider-Verse"),
    (2, "Avengers: Secret Wars"),
    (3, "Frozen III"),
    (4, "A Minecraft Movie: Squared"),
    (5, "Sonic the Hedgehog 4"),
    (6, "Man of Tomorrow"),
    (7, "Star Wars: Starfighter"),
    (8, "Treasure Island"),
    (9, "The Resurrection of the Christ: Part One"),
    (10, "24 Jump Street"),
]


def test_marvel_dc_ablation_artifact(pipeline_outputs):
    assert MARVEL_DC_JSON.exists(), f"Missing Marvel/DC ablation artifact: {MARVEL_DC_JSON}"
    with MARVEL_DC_JSON.open("r", encoding="utf-8") as f:
        ablation = json.load(f)

    variants = ablation["variants"]
    for name, count in MARVEL_DC_VARIANTS.items():
        assert name in variants, f"Missing variant: {name}"
        cols = variants[name]["feature_columns"]
        assert len(cols) == count, f"{name}: expected {count} features, got {len(cols)}"
        for col in cols:
            low = str(col).lower()
            assert low not in FORBIDDEN_EXACT_COLS, f"Forbidden feature {col} in {name}"
            for tok in FORBIDDEN_LEAKAGE_TOKENS:
                assert tok not in low, f"Forbidden leakage token in {name} feature: {col}"
    assert "kw_marvel_dc" in variants["baseline_tmdb_v2"]["feature_columns"]
    for name in ("variant_a_kw_only", "variant_b_kw_and_company"):
        cols = variants[name]["feature_columns"]
        assert "kw_marvel_dc" not in cols and {"kw_marvel", "kw_dc"}.issubset(cols)

    results = ablation["results"]
    for variant in MARVEL_DC_VARIANTS:
        for config in MARVEL_DC_CONFIGS:
            assert config in results[variant], f"Missing {config} under {variant}"
            _check_run(results[variant][config], f"{variant}/{config}")
    base = results["baseline_tmdb_v2"]
    for config, (hits, ndcg, spearman, rmse) in {
        "v2_blend_913bd8a/exp_hl10": (6.75, 0.6806, 0.7567, 0.9207),
        "v2_blend_913bd8a/flat": (6.50, 0.6213, 0.7594, 0.9233),
    }.items():
        mean = base[config]["mean"]
        assert math.isclose(mean["mean_top10_hits"], hits, abs_tol=1e-9), f"{config} hits {mean}"
        assert math.isclose(mean["mean_ndcg_at_10"], ndcg, abs_tol=5e-5), f"{config} ndcg {mean}"
        assert math.isclose(mean["mean_spearman"], spearman, abs_tol=5e-5), f"{config} spearman {mean}"
        assert math.isclose(mean["mean_log_rmse"], rmse, abs_tol=5e-5), f"{config} log_rmse {mean}"

    diff = ablation["hits_2026_diff"]
    for variant in ("variant_a_kw_only", "variant_b_kw_and_company"):
        for finalist in ("v2_blend_913bd8a", "bayesian_ridge_v2"):
            assert finalist in diff[variant], f"Missing {finalist} in hits_2026_diff/{variant}"

    sensitivity = ablation["sensitivity_2027"]
    for variant in MARVEL_DC_VARIANTS:
        for finalist in ("v2_blend_913bd8a", "bayesian_ridge_v2"):
            top10 = sensitivity[finalist][variant]
            top10 = top10["top10"] if isinstance(top10, dict) else top10
            assert len(top10) == 10, f"{finalist}/{variant}: expected 10 rows"
            for row in top10:
                assert {"rank", "title", "predicted_domestic_revenue"}.issubset(row)
    blob = json.dumps(sensitivity)
    for title in ("Avengers: Secret Wars", "Man of Tomorrow", "Spider-Man: Beyond the Spider-Verse"):
        assert title in blob, f"sensitivity_2027 must include {title}"

    audit = ablation["matched_titles_audit"]
    for key in ("variant_a_vs_baseline", "variant_b_vs_variant_a"):
        assert key in audit, f"Missing matched_titles_audit/{key}"

    recommendation = ablation["recommendation"]
    assert recommendation["choice"] in {"baseline", "variant_a", "variant_b"}
    assert recommendation.get("rationale")

    _, preds = pipeline_outputs
    assert list(zip(preds["rank"], preds["title"])) == [(r, t) for r, t, _ in ZERO_BUDGET_TOP10], (
        "outputs/predictions_2027_top10.csv changed from the zero-budget default"
    )
    assert preds.loc[preds["rank"] == 1, "predicted_domestic_revenue"].iloc[0] == 678431331.0
    assert preds.loc[preds["rank"] == 2, "predicted_domestic_revenue"].iloc[0] == 465157827.0


BOOK_POP_JSON = REPO_ROOT / "outputs" / "book_popularity_ablation_2027.json"
BOOK_POP_CACHE = REPO_ROOT / "data" / "book_popularity_cache.csv"
BOOK_POP_FINALISTS = ("v2_blend_913bd8a/exp_hl10", "bayesian_ridge_v2/exp_hl7")
BOOK_POP_SAMPLES = (
    "Dune",
    "Project Hail Mary",
    "The Hunger Games",
    "Wicked",
    "Oppenheimer",
    "The Odyssey",
    "Treasure Island",
    "Narnia",
    "The Nightingale",
    "Tomorrow, and Tomorrow",
    "Gollum",
)


def test_book_popularity_ablation_artifact(pipeline_outputs):
    assert BOOK_POP_JSON.exists(), f"Missing book popularity artifact: {BOOK_POP_JSON}"
    assert BOOK_POP_CACHE.exists(), f"Missing book popularity cache: {BOOK_POP_CACHE}"
    with BOOK_POP_JSON.open("r", encoding="utf-8") as f:
        ablation = json.load(f)

    variants = ablation["variants"]
    assert len(variants["baseline_tmdb_v2"]["feature_columns"]) == 116
    assert "variant_a_lit_keywords" in variants
    usable = ["baseline_tmdb_v2", "variant_a_lit_keywords"]
    for name in ("variant_b_wiki_views", "variant_c_openlibrary_logs", "variant_d_combined"):
        assert name in variants, f"Missing variant: {name}"
        entry = variants[name]
        if entry.get("status") == "unavailable":
            assert entry.get("reason"), f"{name} marked unavailable without reason"
        else:
            usable.append(name)
    for name in variants:
        for col in variants[name].get("feature_columns", []) + variants[name].get("added_features", []):
            low = str(col).lower()
            assert low not in FORBIDDEN_EXACT_COLS, f"Forbidden feature {col} in {name}"
            for tok in FORBIDDEN_LEAKAGE_TOKENS:
                assert tok not in low, f"Forbidden leakage token in {name} feature: {col}"
    assert "kw_literary_extra" in variants["variant_a_lit_keywords"]["added_features"]

    results = ablation["results"]
    for name in usable:
        for finalist in BOOK_POP_FINALISTS:
            assert finalist in results[name], f"Missing {finalist} under {name}"
            _check_run(results[name][finalist], f"{name}/{finalist}")
    for finalist, (hits, ndcg, spearman, rmse) in {
        "v2_blend_913bd8a/exp_hl10": (6.75, 0.6806, 0.7567, 0.9207),
        "bayesian_ridge_v2/exp_hl7": (7.00, 0.7010, 0.8228, 0.9351),
    }.items():
        mean = results["baseline_tmdb_v2"][finalist]["mean"]
        assert math.isclose(mean["mean_top10_hits"], hits, abs_tol=1e-9), f"{finalist} hits {mean}"
        assert math.isclose(mean["mean_ndcg_at_10"], ndcg, abs_tol=5e-5), f"{finalist} ndcg {mean}"
        assert math.isclose(mean["mean_spearman"], spearman, abs_tol=5e-5), f"{finalist} spearman {mean}"
        assert math.isclose(mean["mean_log_rmse"], rmse, abs_tol=5e-5), f"{finalist} log_rmse {mean}"

    leak = ablation["leakage_audit"]
    assert leak.get("wiki_window_end_ok") is True, "leakage_audit must confirm wiki windows end <= (Y-1)-12-31"
    assert leak.get("ol_log_dates_ok") is True, "leakage_audit must confirm OL log dates < Y-01-01"
    cache = pd.read_csv(BOOK_POP_CACHE)
    if "max_log_date" in cache.columns:
        dated = cache.dropna(subset=["max_log_date"])
        years = pd.to_datetime(dated["max_log_date"]).dt.year
        assert (years < dated["film_year"]).all(), "Open Library log dated on/after film release year"

    assert ablation.get("coverage_stats")
    samples_blob = json.dumps(ablation["sanity_check_samples"])
    for title in BOOK_POP_SAMPLES:
        assert title in samples_blob, f"sanity_check_samples must include {title}"

    sensitivity = ablation["sensitivity_2027"]
    for finalist_key in ("v2_blend_913bd8a", "bayesian_ridge_v2"):
        assert finalist_key in sensitivity, f"Missing {finalist_key} in sensitivity_2027"
        for name in usable:
            assert name in sensitivity[finalist_key], f"Missing {name} in sensitivity_2027/{finalist_key}"
            top10 = sensitivity[finalist_key][name]
            top10 = top10["top10"] if isinstance(top10, dict) else top10
            assert len(top10) == 10
            for row in top10:
                assert {"rank", "title", "predicted_domestic_revenue"}.issubset(row)

    _, preds = pipeline_outputs
    assert list(zip(preds["rank"], preds["title"])) == [(r, t) for r, t, _ in ZERO_BUDGET_TOP10], (
        "outputs/predictions_2027_top10.csv changed from the zero-budget default"
    )
    assert preds.loc[preds["rank"] == 1, "predicted_domestic_revenue"].iloc[0] == 678431331.0
    assert preds.loc[preds["rank"] == 2, "predicted_domestic_revenue"].iloc[0] == 465157827.0


def test_book_popularity_cleanup_overrides(pipeline_outputs):
    assert BOOK_POP_CACHE.exists()
    cache = pd.read_csv(BOOK_POP_CACHE)
    keys = cache["ol_work_key"].dropna().astype(str)
    assert not keys.str.endswith("M").any(), "Open Library edition key (/M) stored as work key"
    audit_path = REPO_ROOT / "data" / "book_popularity_audit.json"
    assert audit_path.exists(), "Missing data/book_popularity_audit.json with the 47-row audit"
    with audit_path.open("r", encoding="utf-8") as f:
        audit = json.load(f)
    rows = audit["rows"]
    assert len(rows) == 47, f"Expected 47 audited rows, got {len(rows)}"
    counts = {"confirmed_correct": 0, "replaced": 0, "unresolved": 0}
    for row in rows:
        assert row["decision"] in counts, row
        counts[row["decision"]] += 1
        assert row.get("reason"), f"Audit row missing reason: {row}"
    assert sum(counts.values()) == 47
    for key in counts:
        assert audit["summary"][key] == counts[key]
    gollum = cache[(cache["tmdb_id"] == 1090869)]
    assert len(gollum) == 1


NO_BUDGET_JSON = REPO_ROOT / "outputs" / "no_budget_ablation_2027.json"
NO_BUDGET_FINALISTS = ("v2_blend_913bd8a/exp_hl10", "bayesian_ridge_v2/exp_hl7")
NO_BUDGET_VARIANTS = ("baseline_tmdb_v2", "variant_a_drop_log_budget", "variant_b_zero_budget")
NO_BUDGET_BASELINE = {
    "v2_blend_913bd8a/exp_hl10": ([4, 7, 9, 7], 6.75, 0.6806, 0.7567, 0.9207),
    "bayesian_ridge_v2/exp_hl7": ([6, 8, 9, 5], 7.00, 0.7010, 0.8228, 0.9351),
}
TRACKED_2027 = (
    "Shrek 5", "How to Train Your Dragon 2", "A Quiet Place Part III",
    "Treasure Island", "The Resurrection of the Christ: Part One", "24 Jump Street",
)


def test_no_budget_ablation_artifact(pipeline_outputs):
    assert NO_BUDGET_JSON.exists(), f"Missing no-budget ablation artifact: {NO_BUDGET_JSON}"
    with NO_BUDGET_JSON.open("r", encoding="utf-8") as f:
        ablation = json.load(f)

    audit = ablation["budget_audit"]
    assert audit["tmdb_v2_budget_columns"] == ["log_budget"]
    assert set(audit["tmdb_v3_budget_columns"]) == {
        "log_budget", "tentpole_density_7d", "tentpole_density_14d", "tentpole_density_28d"
    }
    assert isinstance(audit["variant_b_differs_from_variant_a"], bool)

    variants = ablation["variants"]
    assert len(variants["baseline_tmdb_v2"]["feature_columns"]) == 116
    assert "log_budget" in variants["baseline_tmdb_v2"]["feature_columns"]
    for name in ("variant_a_drop_log_budget", "variant_b_zero_budget"):
        cols = variants[name]["feature_columns"]
        assert len(cols) == 115, f"{name} should have 115 features, got {len(cols)}"
        assert not any("budget" in c for c in cols), f"{name} still has a budget column"
        assert not any(c.startswith("tentpole_density") for c in cols)

    results = ablation["results"]
    for variant in NO_BUDGET_VARIANTS:
        assert variant in results, f"Missing results for {variant}"
        for finalist in NO_BUDGET_FINALISTS:
            entry = results[variant][finalist]
            per_year = entry["per_year"]
            years = sorted(per_year, key=int)
            assert [int(y) for y in years] == [2023, 2024, 2025, 2026]
            for y in years:
                for metric in ("top10_hits", "ndcg_at_10", "spearman", "log_rmse"):
                    assert metric in per_year[y]
            for metric in ("mean_top10_hits", "mean_ndcg_at_10", "mean_spearman", "mean_log_rmse"):
                assert metric in entry["mean"]
    for finalist, (hits, mean_hits, ndcg, spear, rmse) in NO_BUDGET_BASELINE.items():
        entry = results["baseline_tmdb_v2"][finalist]
        got = [entry["per_year"][y]["top10_hits"] for y in sorted(entry["per_year"], key=int)]
        assert got == hits, f"Baseline {finalist} hits {got} != {hits}"
        assert abs(entry["mean"]["mean_top10_hits"] - mean_hits) < 1e-6
        assert abs(entry["mean"]["mean_ndcg_at_10"] - ndcg) < 5e-5
        assert abs(entry["mean"]["mean_spearman"] - spear) < 5e-5
        assert abs(entry["mean"]["mean_log_rmse"] - rmse) < 5e-5
    for variant in NO_BUDGET_VARIANTS:
        avg = ablation["two_finalist_mean"][variant]
        assert "mean_top10_hits" in avg and "mean_ndcg_at_10" in avg

    sensitivity = ablation["sensitivity_2027"]
    for finalist_key in ("v2_blend_913bd8a", "bayesian_ridge_v2"):
        assert finalist_key in sensitivity
        for variant in NO_BUDGET_VARIANTS:
            block = sensitivity[finalist_key][variant]
            top10 = block["top10"]
            assert len(top10) == 10
            assert len({row["title"] for row in top10}) == 10
            for row in top10:
                assert {"rank", "title", "predicted_domestic_revenue"}.issubset(row)
                assert row["predicted_domestic_revenue"] is not None and math.isfinite(row["predicted_domestic_revenue"])
            if variant != "baseline_tmdb_v2":
                assert "diffs_vs_baseline" in block
            tracked = block["tracked_titles"]
            for title in TRACKED_2027:
                assert title in tracked, f"{title} missing from tracked_titles ({finalist_key}/{variant})"
                assert {"rank", "predicted_domestic_revenue"}.issubset(tracked[title])

    proof = ablation["budget_perturbation_invariance"]
    assert proof["variant_b_features_identical"] is True
    assert proof["variant_b_predictions_identical"] is True
    assert proof.get("n_perturbations", 0) >= 1

    _, preds = pipeline_outputs
    assert preds.loc[preds["rank"] == 1, "predicted_domestic_revenue"].iloc[0] == 678431331.0
    assert preds.loc[preds["rank"] == 2, "predicted_domestic_revenue"].iloc[0] == 465157827.0


ZERO_BUDGET_TOP10 = [
    (1, "Avengers: Secret Wars", 678431331.0),
    (2, "Spider-Man: Beyond the Spider-Verse", 465157827.0),
    (3, "A Minecraft Movie: Squared", 409782205.0),
    (4, "Frozen III", 377864421.0),
    (5, "Sonic the Hedgehog 4", 350560299.0),
    (6, "How to Train Your Dragon 2", 273972431.0),
    (7, "Man of Tomorrow", 305723227.0),
    (8, "Shrek 5", 304680110.0),
    (9, "24 Jump Street", 113799305.0),
    (10, "Star Wars: Starfighter", 180414888.0),
]


def test_active_default_is_zero_budget_blend(pipeline_outputs):
    comparison, preds = pipeline_outputs
    cols = comparison["feature_columns"]
    assert len(cols) == 115, f"Active default should use 115 features, got {len(cols)}"
    assert "log_budget" not in cols
    assert not any("budget" in str(c).lower() for c in cols)
    assert comparison["selected_model"] == "v2_blend_913bd8a/exp_hl10"

    per_year = comparison["per_year"]
    hits = [per_year[y]["new_model"]["top10_hits"] for y in ("2023", "2024", "2025", "2026")]
    assert hits == [4, 6, 8, 6], hits
    new = comparison["summary"]["new_model"]
    assert abs(new["mean_top10_hits"] - 6.00) < 1e-6
    assert abs(new["mean_ndcg_at_10"] - 0.6392) < 5e-5
    assert abs(new["mean_spearman"] - 0.7610) < 5e-5
    assert abs(new["mean_log_rmse"] - 0.9229) < 5e-5

    got = list(zip(preds["rank"], preds["title"], preds["predicted_domestic_revenue"]))
    assert got == ZERO_BUDGET_TOP10, got
    json_rows = [(r["rank"], r["title"], float(r["predicted_domestic_revenue"])) for r in comparison["predictions_2027_top10"]]
    assert json_rows == ZERO_BUDGET_TOP10, json_rows

    if str(REPO_ROOT / "code") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "code"))
    import numpy as np
    from box_office_features import load_all_films
    import run_2027_pipeline as pipeline

    films = load_all_films()
    rng = np.random.default_rng(7)
    perturbed = films.assign(budget=rng.uniform(1e6, 4e8, size=len(films)))
    zeroed = films.assign(budget=0.0)
    for year in (2023, 2024, 2025, 2026, 2027):
        base = pipeline.active_features(films, year)
        assert base.shape[1] == 115 and "log_budget" not in base.columns
        for other in (perturbed, zeroed):
            alt = pipeline.active_features(other, year)
            assert list(alt.columns) == list(base.columns)
            assert np.array_equal(base.to_numpy(dtype=float), alt.to_numpy(dtype=float), equal_nan=True), (
                f"Active features for {year} changed when films['budget'] was perturbed"
            )
