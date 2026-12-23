"""Fetch pre-release TMDB metadata into data/tmdb_metadata_cache.csv.

Only static, pre-release fields are cached (collection, crew/cast ids, companies, budget,
runtime, language, genres, keywords). Post-release signals (popularity, vote_average,
vote_count, revenue) are deliberately never stored.

Credentials are read from the environment file named by TMDB_ENV_FILE (default below) and are
never printed or written anywhere.
"""

from __future__ import annotations

import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ENV_FILE = Path(os.environ.get("TMDB_ENV_FILE", "/workspace/team/unprompted-writer/box-office-2027/.tmdb_env"))
OUT = DATA_DIR / "tmdb_metadata_cache.csv"
BASE = "https://api.themoviedb.org/3"
WORKERS = 10  # full rebuild
BACKFILL_WORKERS = 15  # incremental backfill
MAX_CAST = 8
NEW_FIELDS = ["certification", "overview", "tagline"]
CERTIFICATIONS = {"G": "G", "PG": "PG", "PG-13": "PG-13", "R": "R", "NC-17": "NC-17"}
COLUMNS = [
    "tmdb_id", "title", "release_year", "collection_id", "collection_name", "director_ids",
    "director_names", "cast_ids", "cast_names", "production_company_ids",
    "production_company_names", "budget", "runtime", "original_language", "genres", "keywords",
    *NEW_FIELDS,
]


def read_token() -> str:
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:]
        if line.startswith("TMDB_READ_ACCESS_TOKEN="):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("TMDB_READ_ACCESS_TOKEN not found in env file")


SESSION = requests.Session()


def get(path: str, params: dict | None = None) -> dict | None:
    for attempt in range(8):
        try:
            resp = SESSION.get(BASE + path, params=params, timeout=30)
        except requests.RequestException:
            time.sleep(1 + attempt)
            continue
        if resp.status_code == 429:
            time.sleep(float(resp.headers.get("Retry-After", 1 + attempt)))
            continue
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code >= 500:
            time.sleep(1 + attempt)
            continue
        return None
    return None


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def us_certification(release_dates: dict | None) -> str:
    """US theatrical (type 3) certification, else any non-empty US one; normalized to MPAA ratings."""
    for entry in (release_dates or {}).get("results", []):
        if entry.get("iso_3166_1") != "US":
            continue
        releases = entry.get("release_dates") or []
        ordered = [r for r in releases if r.get("type") == 3] + [r for r in releases if r.get("type") != 3]
        for release in ordered:
            cert = str(release.get("certification") or "").strip().upper()
            if cert in CERTIFICATIONS:
                return CERTIFICATIONS[cert]
    return ""


def new_fields(detail: dict) -> dict:
    return {
        "certification": us_certification(detail.get("release_dates")),
        "overview": clean_text(detail.get("overview")),
        "tagline": clean_text(detail.get("tagline")),
    }


def search(title: str, year: int) -> int | None:
    for params in ({"query": title, "year": year}, {"query": title}):
        data = get("/search/movie", params)
        results = (data or {}).get("results") or []
        if params.get("year") is None:  # fallback: prefer a result released in the target year
            results = [r for r in results if str(r.get("release_date", "")).startswith(str(year))] or results
        if results:
            return results[0]["id"]
    return None


def flatten(detail: dict, title: str, year: int) -> dict:
    credits = detail.get("credits") or {}
    directors = [c for c in credits.get("crew", []) if c.get("job") == "Director"]
    cast = credits.get("cast", [])[:MAX_CAST]
    collection = detail.get("belongs_to_collection") or {}
    companies = detail.get("production_companies") or []
    keywords = (detail.get("keywords") or {}).get("keywords", [])
    join = lambda items, key: "|".join(str(i[key]) for i in items)  # noqa: E731
    return {
        "tmdb_id": detail["id"], "title": title, "release_year": year,
        "collection_id": collection.get("id"), "collection_name": collection.get("name"),
        "director_ids": join(directors, "id"), "director_names": join(directors, "name"),
        "cast_ids": join(cast, "id"), "cast_names": join(cast, "name"),
        "production_company_ids": join(companies, "id"), "production_company_names": join(companies, "name"),
        "budget": detail.get("budget"), "runtime": detail.get("runtime"),
        "original_language": detail.get("original_language"),
        "genres": join(detail.get("genres") or [], "name"), "keywords": join(keywords, "name"),
        **new_fields(detail),
    }


def enrich(job: tuple[str, int, int | None]) -> dict | None:
    title, year, tmdb_id = job
    if tmdb_id is None:
        tmdb_id = search(title, year)
    if tmdb_id is None:
        return None
    detail = get(f"/movie/{int(tmdb_id)}", {"append_to_response": "credits,keywords,release_dates"})
    return flatten(detail, title, year) if detail else None


def build_jobs() -> list[tuple[str, int, int | None]]:
    hist = pd.read_csv(DATA_DIR / "dataset_domestic_processed.csv", usecols=["id", "title", "release_date"])
    jobs = [(r.title, int(str(r.release_date)[:4]), int(r.id)) for r in hist.itertuples() if pd.notna(r.id)]
    for name, year in (("bom_2026_actuals.csv", 2026), ("slate_2027.csv", 2027)):
        frame = pd.read_csv(DATA_DIR / name)
        if "scale" in frame.columns and year == 2027:
            frame = frame[frame["scale"] == "Wide"]
        jobs += [(t, year, None) for t in frame["title"].dropna().unique()]
    return jobs


def fetch_new_fields(tmdb_id: int) -> dict | None:
    detail = get(f"/movie/{int(tmdb_id)}", {"append_to_response": "release_dates"})
    return new_fields(detail) if detail else None


def backfill() -> None:
    """Fetch only certification/overview/tagline for existing cache rows; all other cells are kept."""
    cache = pd.read_csv(OUT, keep_default_na=False, dtype=str)
    for col in NEW_FIELDS:
        if col not in cache.columns:
            cache[col] = pd.NA
    # Never-fetched cells are NA; legitimately empty values are stored as "" and not refetched.
    missing = cache[cache[NEW_FIELDS].isna().any(axis=1)]
    ids = sorted({int(i) for i in missing["tmdb_id"]})
    with ThreadPoolExecutor(max_workers=BACKFILL_WORKERS) as pool:
        fetched = dict(zip(ids, pool.map(fetch_new_fields, ids)))
    for col in NEW_FIELDS:
        cache[col] = [
            fetched[int(i)][col] if fetched.get(int(i)) else v
            for i, v in zip(cache["tmdb_id"], cache[col])
        ]
    cache.to_csv(OUT, index=False)
    failed = sum(1 for v in fetched.values() if v is None)
    print(f"backfilled {len(ids) - failed} of {len(ids)} ids ({len(cache)} rows); {failed} failed")


def main() -> None:
    SESSION.headers["Authorization"] = f"Bearer {read_token()}"
    SESSION.headers["accept"] = "application/json"
    if "--full" not in sys.argv[1:] and OUT.exists():
        return backfill()
    jobs = build_jobs()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        rows = [r for r in pool.map(enrich, jobs) if r]
    cache = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(["tmdb_id", "release_year"])
    cache.to_csv(OUT, index=False)
    print(f"wrote {len(cache)} of {len(jobs)} films to {OUT}")


if __name__ == "__main__":
    main()
