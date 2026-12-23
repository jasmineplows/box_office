"""Unified, leakage-free feature pipeline for 2010-2025 history, 2026 actuals and the 2027 slate.

Every row is described by the same raw fields (title, release date, distributor, genres,
cast). All target-derived features for a film released in year y are computed only from
films released in years < y, so a fold that evaluates year Y and trains on years < Y
never sees a target it should not.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PANDEMIC_YEARS = (2020, 2021)
GENRES = (
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Drama", "Family", "Fantasy",
    "Horror", "Mystery", "Romance", "Sci-Fi", "Thriller",
)
GENRE_ALIASES = {"Science Fiction": "Sci-Fi"}
STUDIO_GROUPS = (
    ("disney", ("disney", "20th century", "twentieth century", "searchlight", "pixar")),
    ("warner", ("warner", "new line")),
    ("universal", ("universal", "focus features", "dreamworks")),
    ("sony", ("sony pictures releasing", "columbia", "tristar", "screen gems")),
    ("paramount", ("paramount",)),
    ("lionsgate", ("lionsgate", "summit")),
    ("amazon_mgm", ("amazon", "metro-goldwyn", "united artists")),
    ("netflix", ("netflix",)),
)
EVENT_DISTRIBUTORS = ("fathom", "trafalgar", "iconic events")
MAJOR_STUDIOS = ("disney", "warner", "universal", "sony", "paramount")
RAW_COLUMNS = ["title", "release_date", "distributor", "genres", "cast", "domestic_revenue"]
SEQUEL_SUFFIX = re.compile(r"(\s+(\d+|ii|iii|iv|v|vi|vii|viii|ix|x))$|\bpart\s+(\d+|i+|one|two|three)\b", re.I)
SUBTITLE_SPLIT = re.compile(r"\s*:\s*")
COMPETITION_WINDOW_DAYS = 10
RECENT_YEARS = 3


def studio_group(distributor: str) -> str:
    name = str(distributor).lower()
    for group, keywords in STUDIO_GROUPS:
        if any(keyword in name for keyword in keywords):
            return group
    return "independent" if name not in ("-", "nan", "") else "unknown"


def franchise_key(title: str) -> str:
    stem = SUBTITLE_SPLIT.split(title.lower().strip())[0]
    stem = re.sub(r"[^a-z0-9' ]", "", stem)
    stem = SEQUEL_SUFFIX.sub("", stem).strip()
    return re.sub(r"\s+", " ", stem)


def is_event_distributor(distributors: pd.Series) -> pd.Series:
    return distributors.fillna("").str.lower().str.contains("|".join(EVENT_DISTRIBUTORS))


def load_history() -> pd.DataFrame:
    raw = pd.read_csv(DATA_DIR / "dataset_domestic_processed.csv")
    raw = raw[(raw["domestic_revenue"] > 0) & ~is_event_distributor(raw["distributor"])].copy()
    raw["genres"] = raw["genre_names"].fillna("").map(
        lambda names: ",".join(GENRE_ALIASES.get(g, g) for g in names.split(",") if g)
    )
    raw["cast"] = raw["top_cast_names"].map(lambda names: ", ".join(ast.literal_eval(names)[:5]))
    return raw[RAW_COLUMNS]


def load_2026_actuals() -> pd.DataFrame:
    actuals = pd.read_csv(DATA_DIR / "bom_2026_actuals.csv")
    return actuals[RAW_COLUMNS]


def load_slate_2027() -> pd.DataFrame:
    slate = pd.read_csv(DATA_DIR / "slate_2027.csv")
    slate = slate[slate["scale"] == "Wide"].copy()
    slate["domestic_revenue"] = np.nan
    return slate[RAW_COLUMNS]


def load_all_films() -> pd.DataFrame:
    films = pd.concat([load_history(), load_2026_actuals(), load_slate_2027()], ignore_index=True)
    films["release_date"] = pd.to_datetime(films["release_date"])
    films["year"] = films["release_date"].dt.year
    films["distributor"] = films["distributor"].fillna("-")
    films["genres"] = films["genres"].fillna("")
    films["cast"] = films["cast"].fillna("")
    films["studio"] = films["distributor"].map(studio_group)
    films["franchise"] = films["title"].map(franchise_key)
    films["log_revenue"] = np.log1p(films["domestic_revenue"])
    return films.reset_index(drop=True)


def holiday_distance(dates: pd.Series, month: int, day: int) -> pd.Series:
    anchors = pd.to_datetime(dates.dt.year.astype(str) + f"-{month:02d}-{day:02d}")
    return (dates - anchors).dt.days.abs()


def thanksgiving(year: int) -> pd.Timestamp:
    november = pd.date_range(f"{year}-11-01", periods=30)
    return november[november.weekday == 3][3]


def calendar_features(films: pd.DataFrame) -> pd.DataFrame:
    dates = films["release_date"]
    day_of_year = dates.dt.dayofyear
    thanksgiving_dates = dates.dt.year.map(thanksgiving)
    out = pd.DataFrame(index=films.index)
    out["month"] = dates.dt.month
    out["weekday"] = dates.dt.weekday
    out["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    out["is_summer"] = dates.dt.month.isin([5, 6, 7]).astype(int)
    out["days_to_christmas"] = holiday_distance(dates, 12, 25)
    out["days_to_july4"] = holiday_distance(dates, 7, 4)
    out["days_to_thanksgiving"] = (dates - thanksgiving_dates).dt.days.abs()
    out["is_holiday_window"] = (
        (out["days_to_christmas"] <= 10) | (out["days_to_thanksgiving"] <= 5) | (out["days_to_july4"] <= 7)
    ).astype(int)
    out["is_pandemic_year"] = dates.dt.year.isin(PANDEMIC_YEARS).astype(int)
    return out


def genre_features(films: pd.DataFrame) -> pd.DataFrame:
    genre_sets = films["genres"].str.split(",")
    out = pd.DataFrame(
        {f"genre_{g.lower().replace('-', '_')}": genre_sets.map(lambda s, g=g: int(g in s)) for g in GENRES},
        index=films.index,
    )
    out["genre_count"] = genre_sets.map(lambda s: len([g for g in s if g]))
    return out


def title_features(films: pd.DataFrame) -> pd.DataFrame:
    titles = films["title"]
    out = pd.DataFrame(index=films.index)
    out["title_numbered_sequel"] = titles.map(lambda t: int(bool(SEQUEL_SUFFIX.search(t.lower()))))
    out["title_has_subtitle"] = titles.str.contains(":").astype(int)
    out["title_untitled"] = titles.str.lower().str.startswith("untitled").astype(int)
    out["title_words"] = titles.str.split().map(len)
    return out


def studio_features(films: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {f"studio_{group}": (films["studio"] == group).astype(int) for group, _ in STUDIO_GROUPS}
        | {"studio_independent": (films["studio"] == "independent").astype(int)},
        index=films.index,
    )


def animation_features(films: pd.DataFrame) -> pd.DataFrame:
    is_animation = films["genres"].str.contains("Animation")
    out = pd.DataFrame(index=films.index)
    for group in ("disney", "universal", "warner", "sony", "paramount"):
        out[f"animation_{group}"] = (is_animation & (films["studio"] == group)).astype(int)
    return out


def top10_flags(films: pd.DataFrame) -> pd.Series:
    rank = films.groupby("year")["domestic_revenue"].rank(ascending=False, method="first")
    return (rank <= 10).astype(int)


def prior_group_stats(films: pd.DataFrame, key: str, prefix: str, flags: pd.Series) -> pd.DataFrame:
    stats = pd.DataFrame(index=films.index, columns=[
        f"{prefix}_prior_count", f"{prefix}_prior_mean_log", f"{prefix}_prior_max_log",
        f"{prefix}_prior_last_log", f"{prefix}_prior_recent_mean_log", f"{prefix}_prior_top10_rate",
    ], dtype=float)
    observed = films.assign(top10=flags)[films["log_revenue"].notna()]
    for value, group in films.groupby(key):
        history = observed[observed[key] == value]
        for idx, row in group.iterrows():
            prior = history[history["year"] < row["year"]]
            if prior.empty:
                stats.loc[idx, f"{prefix}_prior_count"] = 0.0
                continue
            recent = prior[prior["year"] >= row["year"] - RECENT_YEARS]
            stats.loc[idx] = [
                len(prior),
                prior["log_revenue"].mean(),
                prior["log_revenue"].max(),
                prior.sort_values("release_date")["log_revenue"].iloc[-1],
                recent["log_revenue"].mean() if len(recent) else np.nan,
                prior["top10"].mean(),
            ]
    return stats


def cast_features(films: pd.DataFrame) -> pd.DataFrame:
    billed = films["cast"].str.split(", ").map(lambda names: [n for n in names if n][:3])
    appearances = (
        pd.DataFrame({"name": billed, "year": films["year"], "log_revenue": films["log_revenue"]})
        .explode("name")
        .dropna(subset=["name", "log_revenue"])
    )
    out = pd.DataFrame(index=films.index, columns=["cast_prior_mean_log", "cast_prior_max_log", "cast_prior_films"], dtype=float)
    by_name = {name: g for name, g in appearances.groupby("name")}
    for idx, (names, year) in enumerate(zip(billed, films["year"])):
        priors = [
            by_name[name][by_name[name]["year"] < year]["log_revenue"]
            for name in names
            if name in by_name
        ]
        means = [p.mean() for p in priors if len(p)]
        out.iloc[idx] = [
            np.mean(means) if means else np.nan,
            max((p.max() for p in priors if len(p)), default=np.nan),
            float(sum(len(p) for p in priors)),
        ]
    return out


def competition_features(films: pd.DataFrame, is_sequel: pd.Series) -> pd.DataFrame:
    dates = films["release_date"].to_numpy()
    is_major = films["studio"].isin(MAJOR_STUDIOS).to_numpy()
    known_franchise = is_sequel.to_numpy() == 1
    window = np.timedelta64(COMPETITION_WINDOW_DAYS, "D")
    near = np.abs(dates[:, None] - dates[None, :]) <= window
    np.fill_diagonal(near, False)
    return pd.DataFrame(
        {
            "competition_major_count": (near & is_major[None, :]).sum(axis=1),
            "competition_franchise_count": (near & known_franchise[None, :]).sum(axis=1),
            "competition_total_count": near.sum(axis=1),
        },
        index=films.index,
    )


def market_features(films: pd.DataFrame, flags: pd.Series) -> pd.DataFrame:
    yearly = films[flags == 1].groupby("year")["log_revenue"].mean()
    return pd.DataFrame({"prior_year_top10_mean_log": films["year"].map(lambda y: yearly.get(y - 1, np.nan))}, index=films.index)


def build_features(films: pd.DataFrame) -> pd.DataFrame:
    """Return the feature matrix for ``films``; history for each row is limited to earlier years."""
    flags = top10_flags(films)
    franchise = prior_group_stats(films, "franchise", "franchise", flags)
    studio = prior_group_stats(films, "distributor", "distributor", flags)
    title = title_features(films)
    is_sequel = ((franchise["franchise_prior_count"] > 0) | (title["title_numbered_sequel"] == 1)).astype(int)
    parts = [
        calendar_features(films), genre_features(films), title, studio_features(films),
        animation_features(films),
        franchise, studio, cast_features(films), competition_features(films, is_sequel),
        market_features(films, flags), is_sequel.rename("is_sequel").to_frame(),
    ]
    return pd.concat(parts, axis=1)
