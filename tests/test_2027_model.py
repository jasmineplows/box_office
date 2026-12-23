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
    assert new["mean_top10_hits"] >= 6.5, (
        f"Selected model mean Top-10 hits ({new['mean_top10_hits']:.3f}) fell below v2 bar (6.50)"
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
