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


def load_all_films(resolve_missing_distributors: str | bool = "forecast") -> pd.DataFrame:
    """Load history + 2026 actuals + 2027 slate.

    resolve_missing_distributors: "forecast" (default) backfills blank BOM distributors only on rows
    with no actual revenue yet (the 2027 calendar). Blank distributors in 2010-2025 history are minor
    indies, and backfilling them degrades the 2023-2026 mean hits from 6.50 to 6.00, so history stays
    as in 913bd8a. True backfills every row; False/"none" backfills none.
    """
    films = pd.concat([load_history(), load_2026_actuals(), load_slate_2027()], ignore_index=True)
    films["release_date"] = pd.to_datetime(films["release_date"])
    films["year"] = films["release_date"].dt.year
    films["distributor"] = films["distributor"].fillna("-")
    films["genres"] = films["genres"].fillna("")
    films["cast"] = films["cast"].fillna("")
    films["franchise"] = films["title"].map(franchise_key)
    films["log_revenue"] = np.log1p(films["domestic_revenue"])
    films = attach_tmdb(films.reset_index(drop=True))
    if resolve_missing_distributors and resolve_missing_distributors != "none":
        resolved = resolve_distributors(films)
        if resolve_missing_distributors == "forecast":
            resolved = resolved.where(films["domestic_revenue"].isna(), films["distributor"])
        films["distributor"] = resolved
    films["studio"] = films["distributor"].map(studio_group)
    return films


BLANK_DISTRIBUTORS = {"", "-", "—", "nan", "none", "n/a", "unknown"}


def resolve_distributors(films: pd.DataFrame) -> pd.Series:
    """Fill blank BOM distributors with the primary TMDB production company.

    The first listed company belonging to a known studio group wins (e.g. Columbia Pictures ->
    sony group), otherwise the first listed company. Rows without TMDB companies stay "-".
    """
    def primary(names: object) -> str | None:
        companies = [c.strip() for c in str(names).split("|") if c.strip()] if pd.notna(names) else []
        known = [c for c in companies if studio_group(c) not in ("independent", "unknown")]
        return (known or companies or [None])[0]

    blank = films["distributor"].astype(str).str.strip().str.lower().isin(BLANK_DISTRIBUTORS)
    fallback = films["production_company_names"].map(primary)
    return films["distributor"].where(~blank, fallback).fillna("-")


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


TIERS = ("non_tmdb", "tmdb_v2", "tmdb_v3")


def build_features(films: pd.DataFrame, tier: str = "tmdb_v2", text_fit_year: int | None = None) -> pd.DataFrame:
    """Return the feature matrix for ``films``; history for each row is limited to earlier years.

    tier: "non_tmdb" (v1, no TMDB columns), "tmdb_v2" (the 116-feature set, default) or "tmdb_v3"
    (v2 plus the strictly < year pre-release features). ``text_fit_year`` is the first year the
    fold-local text vectorizer may NOT see; it defaults to the latest year in ``films`` (the
    evaluation/forecast year), so the TF-IDF/SVD is fit on rows with year < Y only.
    """
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    base = _build_v2_features(films, with_tmdb=tier != "non_tmdb")
    if tier != "tmdb_v3":
        return base
    return pd.concat([base, v3_features(films, base, text_fit_year)], axis=1)


def _build_v2_features(films: pd.DataFrame, with_tmdb: bool) -> pd.DataFrame:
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
    if with_tmdb:
        parts.append(tmdb_features(films, flags))
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------------------------------------
# TMDB pre-release metadata (cached by fetch_tmdb_metadata.py; no live API calls here)
# ---------------------------------------------------------------------------------------------
TMDB_CACHE = DATA_DIR / "tmdb_metadata_cache.csv"
TMDB_COLUMNS = [
    "collection_id", "director_ids", "cast_ids", "production_company_ids", "production_company_names",
    "budget", "runtime", "keywords", "tmdb_genres", "original_language", "certification", "overview",
    "tagline",
]
KEYWORD_GROUPS = {
    "kw_superhero": ("superhero", "super power", "marvel cinematic universe", "dc comics"),
    "kw_marvel_dc": ("marvel cinematic universe", "(mcu)", "dc extended universe", "dc comics", "marvel comics"),
    "kw_novel": ("based on novel", "based on young adult", "based on book", "based on children's book"),
    "kw_comic": ("based on comic", "based on graphic novel", "based on manga"),
    "kw_video_game": ("based on video game", "video game"),
    "kw_sequel": ("sequel", "prequel", "reboot", "franchise"),
    "kw_remake": ("remake", "live action remake"),
    "kw_musical": ("musical",),
    "kw_biopic": ("biography", "biopic", "based on true story", "true story"),
    "kw_scifi": ("science fiction", "space", "alien", "dystopia"),
    "kw_horror": ("horror", "slasher", "supernatural horror"),
    "kw_family": ("family", "toy", "talking animal", "children"),
}


def attach_tmdb(films: pd.DataFrame) -> pd.DataFrame:
    cache = pd.read_csv(TMDB_CACHE).rename(columns={"genres": "tmdb_genres"})
    cache = cache.drop_duplicates(["title", "release_year"])[["title", "release_year", *TMDB_COLUMNS]]
    merged = films.merge(cache, left_on=["title", "year"], right_on=["title", "release_year"], how="left")
    merged = merged.drop(columns="release_year")
    merged.index = films.index
    return merged


def _id_lists(series: pd.Series, limit: int | None = None) -> list[list[str]]:
    out = []
    for value in series:
        if pd.isna(value) or value == "":
            out.append([])
            continue
        parts = [p.split(".")[0] for p in str(value).split("|") if p]
        out.append(parts[:limit] if limit else parts)
    return out


def entity_history(films: pd.DataFrame, id_lists: list[list[str]], prefix: str, flags: pd.Series,
                   *, top3: bool = False) -> pd.DataFrame:
    """Per-film aggregates of prior (year < film year) domestic gross of every linked entity."""
    revenue = films["domestic_revenue"].to_numpy(dtype=float)
    years = films["year"].to_numpy()
    top10 = flags.to_numpy()
    appearances: dict[str, list[tuple[int, float, int]]] = {}
    for pos, ids in enumerate(id_lists):
        if np.isnan(revenue[pos]):
            continue
        for entity in ids:
            appearances.setdefault(entity, []).append((years[pos], revenue[pos], top10[pos]))
    cols = ["count", "max_log", "mean_log", "sum_log", "n100m", "n250m", "top10_hits", "last_log", "recent_sum_log"]
    out = np.full((len(films), len(cols) + (1 if top3 else 0)), np.nan)
    for pos, ids in enumerate(id_lists):
        year = years[pos]
        priors = [[a for a in appearances.get(e, []) if a[0] < year] for e in ids]
        rows = [a for p in priors for a in p]
        career_max = sorted((max(a[1] for a in p) for p in priors if p), reverse=True)
        if top3:
            out[pos, -1] = np.log1p(sum(career_max[:3])) if career_max else 0.0
        if not rows:
            out[pos, :len(cols)] = [0, np.nan, np.nan, 0, 0, 0, 0, np.nan, 0]
            continue
        rev = np.array([a[1] for a in rows])
        yrs = np.array([a[0] for a in rows])
        logs = np.log1p(rev)
        out[pos, :len(cols)] = [
            len(rows), logs.max(), logs.mean(), logs.sum(), (rev >= 1e8).sum(), (rev >= 2.5e8).sum(),
            sum(a[2] for a in rows), logs[np.argmax(yrs)],
            (logs * np.exp(-(year - yrs) / 5.0)).sum(),
        ]
    names = [f"{prefix}_prior_{c}" for c in cols] + ([f"{prefix}_prior_top3_career_log"] if top3 else [])
    return pd.DataFrame(out, columns=names, index=films.index)


def keyword_features(films: pd.DataFrame) -> pd.DataFrame:
    text = films["keywords"].fillna("").str.lower()
    out = pd.DataFrame(index=films.index)
    for name, needles in KEYWORD_GROUPS.items():
        out[name] = text.map(lambda t, n=needles: int(any(x in t for x in n)))
    genres = films["tmdb_genres"].fillna("")
    out["is_musical_genre"] = genres.str.contains("Music").astype(int)
    out["is_biopic_genre"] = genres.str.contains("History").astype(int)
    out["runtime_tmdb"] = films["runtime"].where(films["runtime"] > 0)
    out["in_collection"] = films["collection_id"].notna().astype(int)
    return out


def budget_features(films: pd.DataFrame) -> pd.DataFrame:
    """Budget <= 0 is missing (NaN); unpublished 2027 budgets stay NaN rather than 0."""
    budget = films["budget"].where(films["budget"] > 0)
    # Missing budgets (all of 2027, many small films) are imputed from the median reported budget of
    # same studio group and collection status (pre-release fields only, no targets), so that
    # "unpublished" is not read as "small film". A has_budget flag would reintroduce that
    # distribution shift (2027 is almost entirely unreported), so it is intentionally omitted.
    log_budget = np.log1p(budget)
    keys = [films["studio"], films["collection_id"].notna()]
    group_median = log_budget.groupby(keys).transform("median")
    studio_median = log_budget.groupby(films["studio"]).transform("median")
    filled = log_budget.fillna(group_median).fillna(studio_median).fillna(log_budget.median())
    out = pd.DataFrame({"log_budget": filled}, index=films.index)
    return out


def tmdb_features(films: pd.DataFrame, flags: pd.Series) -> pd.DataFrame:
    collection = [[str(int(c))] if pd.notna(c) else [] for c in films["collection_id"]]
    parts = [
        entity_history(films, collection, "collection", flags),
        entity_history(films, _id_lists(films["director_ids"]), "director", flags),
        entity_history(films, _id_lists(films["cast_ids"], 8), "tmdbcast", flags, top3=True),
        entity_history(films, _id_lists(films["production_company_ids"]), "company", flags),
        keyword_features(films), budget_features(films),
    ]
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------------------------------------
# v3 pre-release features. Every target-derived value for a film of year Y uses films with year < Y
# only; schedule/calendar features use same-year release dates (public pre-release information).
# Reported targets stay in nominal dollars: normalization is applied to *features* only.
# ---------------------------------------------------------------------------------------------
HALF_LIFE_YEARS = 4.5
TRAILING_YEARS = 5
TEXT_COMPONENTS = 8
TENTPOLE_BUDGET = 1e8
CERT_FLAGS = {"G": "cert_g", "PG": "cert_pg", "PG-13": "cert_pg13", "R": "cert_r"}
IP_PATTERNS = {
    "ip_book": r"based on (?:a |the )?(?:novel|book|young adult|children's book|short story)|\bnovel\b|bestsell",
    "ip_video_game": r"video ?game",
    "ip_tv": r"based on (?:a )?(?:tv|television|sitcom|animated series)|\btv series\b|\btv show\b",
    "ip_toy": r"based on (?:a )?(?:toy|board game)|action figure|toy line|\blego\b|\bbarbie\b|hasbro|mattel",
    "ip_comic": r"based on (?:a )?(?:comic|graphic novel|manga)|superhero|marvel|dc comics",
    "ip_true_story": r"true story|biography|biopic|real events|real-life",
}


def fit_transform_text_features(train_texts, eval_texts, n_components: int = TEXT_COMPONENTS):
    """TF-IDF + truncated SVD fit ONLY on ``train_texts``; returns (train_matrix, eval_matrix)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    train_texts, eval_texts = list(train_texts), list(eval_texts)
    out_train = np.zeros((len(train_texts), n_components))
    out_eval = np.zeros((len(eval_texts), n_components))
    if not any(t.strip() for t in train_texts):
        return out_train, out_eval
    vectorizer = TfidfVectorizer(max_features=300, stop_words="english")
    x_train = vectorizer.fit_transform(train_texts)
    svd = TruncatedSVD(n_components=min(n_components, x_train.shape[1] - 1), random_state=42)
    train_svd = svd.fit_transform(x_train)
    width = train_svd.shape[1]
    out_train[:, :width] = train_svd
    if eval_texts:
        out_eval[:, :width] = svd.transform(vectorizer.transform(eval_texts))
    return out_train, out_eval


def market_scale(films: pd.DataFrame) -> pd.DataFrame:
    """Per-year market size from realised grosses (mean top-10 log gross, median log gross)."""
    top = films[top10_flags(films) == 1].groupby("year")["log_revenue"].mean()
    median = films.groupby("year")["log_revenue"].median()
    return pd.DataFrame({"top10_mean": top, "median": median}).dropna()


def _group_arrays(films: pd.DataFrame, keys: list[list[str]], norm: np.ndarray) -> dict[str, np.ndarray]:
    """entity -> array of (year, log_gross, normalized_log_gross, is_franchise_film) for realised films."""
    rows: dict[str, list[tuple[float, float, float, float]]] = {}
    years, logs = films["year"].to_numpy(), films["log_revenue"].to_numpy()
    in_franchise = (
        films["collection_id"].notna() | films["title"].map(lambda t: bool(SEQUEL_SUFFIX.search(t.lower())))
    ).to_numpy()
    for pos, ids in enumerate(keys):
        if np.isnan(logs[pos]) or np.isnan(norm[pos]):
            continue
        for entity in ids:
            rows.setdefault(entity, []).append((years[pos], logs[pos], norm[pos], float(in_franchise[pos])))
    return {k: np.array(v) for k, v in rows.items()}


def recency_entity_features(films: pd.DataFrame, keys: list[list[str]], norm: np.ndarray, prefix: str,
                            *, top3: bool = False, nonfranchise: bool = False) -> pd.DataFrame:
    """Exponentially decayed / trailing-window power of linked entities, from years < film year."""
    table = _group_arrays(films, keys, norm)
    cols = [f"{prefix}_decay_power_max", f"{prefix}_decay_mean_max", f"{prefix}_trail5_max_norm"]
    if top3:
        cols.append(f"{prefix}_decay_power_top3_sum")
    if nonfranchise:
        cols += [f"{prefix}_nonfranchise_prior_mean_norm", f"{prefix}_nonfranchise_prior_max_norm"]
    out = np.full((len(films), len(cols)), np.nan)
    for pos, (ids, year) in enumerate(zip(keys, films["year"].to_numpy())):
        if not ids:
            continue
        powers, means, trails, pooled = [], [], [], []
        for entity in ids:
            data = table.get(entity)
            prior = data[data[:, 0] < year] if data is not None else None
            if prior is None or not len(prior):
                powers.append(0.0)
                continue
            weight = 0.5 ** ((year - prior[:, 0]) / HALF_LIFE_YEARS)
            # power: decayed sum of gross relative to that year's top-10 scale (positive, grows with hits)
            powers.append(float((weight * np.exp(prior[:, 2])).sum()))
            means.append(float((weight * prior[:, 2]).sum() / weight.sum()))
            recent = prior[prior[:, 0] >= year - TRAILING_YEARS]
            if len(recent):
                trails.append(float(recent[:, 2].max()))
            pooled.extend(prior[prior[:, 3] == 0][:, 2])
        values = [max(powers), max(means, default=np.nan), max(trails, default=np.nan)]
        if top3:
            values.append(sum(sorted(powers, reverse=True)[:3]))
        if nonfranchise:
            values += [np.mean(pooled) if pooled else np.nan, max(pooled, default=np.nan)]
        out[pos] = values
    return pd.DataFrame(out, columns=cols, index=films.index)


def franchise_momentum_features(films: pd.DataFrame, norm: np.ndarray) -> pd.DataFrame:
    """Installment number, gap, and momentum of the film's collection / title franchise (years < Y)."""
    keys = [f"c{int(c)}" if pd.notna(c) else f"t{f}" for c, f in zip(films["collection_id"], films["franchise"])]
    dates, years = films["release_date"].to_numpy(), films["year"].to_numpy()
    observed = ~np.isnan(norm)
    members: dict[str, list[int]] = {}
    for pos, key in enumerate(keys):
        if observed[pos]:
            members.setdefault(key, []).append(pos)
    out = np.full((len(films), 5), np.nan)
    for pos, key in enumerate(keys):
        prior = sorted((p for p in members.get(key, []) if years[p] < years[pos]), key=lambda p: dates[p])
        out[pos, 1] = 1 + len(prior)
        if not prior:
            continue
        last = prior[-1]
        gap = (dates[pos] - dates[last]) / np.timedelta64(1, "D") / 365.25
        out[pos, 0] = gap
        out[pos, 2] = norm[last]
        out[pos, 3] = norm[last] - np.mean([norm[p] for p in prior[:-1]]) if len(prior) > 1 else 0.0
        out[pos, 4] = 0.5 ** (gap / HALF_LIFE_YEARS)
    return pd.DataFrame(
        out, index=films.index,
        columns=["franchise_years_since_last", "franchise_installment_no", "franchise_prev_norm_log",
                 "franchise_momentum", "franchise_recency_weight"],
    )


def ip_features(films: pd.DataFrame) -> pd.DataFrame:
    text = (films["keywords"].fillna("") + " " + films["overview"].fillna("") + " " + films["tagline"].fillna("")).str.lower()
    keywords = films["keywords"].fillna("").str.lower()
    out = pd.DataFrame({name: text.str.contains(pattern, regex=True).astype(int) for name, pattern in IP_PATTERNS.items()})
    out["is_reboot"] = keywords.str.contains("reboot").astype(int)
    out["is_remake"] = keywords.str.contains("remake").astype(int)
    out["is_adaptation"] = (out.drop(columns="ip_true_story").any(axis=1) | keywords.str.contains("based on")).astype(int)
    return out


def holiday_flags(films: pd.DataFrame) -> pd.DataFrame:
    from dateutil.easter import easter

    dates = films["release_date"]
    years = dates.dt.year
    memorial = years.map(lambda y: max(d for d in pd.date_range(f"{y}-05-01", f"{y}-05-31") if d.weekday() == 0))
    easter_day = years.map(lambda y: pd.Timestamp(easter(int(y))))
    thanks = years.map(thanksgiving)
    days = lambda ref: (dates - ref).dt.days  # noqa: E731
    out = pd.DataFrame(index=films.index)
    out["hol_memorial_day"] = days(memorial).between(-10, 3).astype(int)
    out["hol_july4"] = holiday_distance(dates, 7, 4).le(5).astype(int)
    out["hol_thanksgiving"] = days(thanks).between(-7, 3).astype(int)
    out["hol_christmas"] = ((dates.dt.month == 12) & (dates.dt.day >= 18)).astype(int)
    out["hol_easter_spring_break"] = days(easter_day).between(-14, 7).astype(int)
    return out


def schedule_features(films: pd.DataFrame, is_sequel: pd.Series) -> pd.DataFrame:
    """Same-year competition density and nearest competing releases (release dates only, no targets)."""
    dates = films["release_date"].to_numpy()
    years = films["year"].to_numpy()
    gap = np.abs((dates[:, None] - dates[None, :]) / np.timedelta64(1, "D"))
    other = (years[:, None] == years[None, :]) & ~np.eye(len(films), dtype=bool)
    budget = films["budget"].fillna(0).to_numpy()
    tentpole = (
        films["studio"].isin(MAJOR_STUDIOS).to_numpy() | (is_sequel.to_numpy() == 1) | (budget >= TENTPOLE_BUDGET)
    )
    out = pd.DataFrame(index=films.index)
    for window in (7, 14, 28):
        out[f"tentpole_density_{window}d"] = ((gap <= window) & other & tentpole[None, :]).sum(axis=1)
    genre = np.array([[int(g in s.split(",")) for g in GENRES if g != "Drama"] for s in films["genres"]])
    shared = (genre @ genre.T) > 0
    studio = films["studio"].to_numpy()
    same_studio = (studio[:, None] == studio[None, :]) & ~np.isin(studio, ["independent", "unknown"])[:, None]
    cap = 180.0
    out["days_to_same_genre_release"] = np.where(other & shared, gap, cap).min(axis=1)
    out["days_to_same_studio_release"] = np.where(other & same_studio, gap, cap).min(axis=1)
    return out


def metadata_features(films: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=films.index)
    cert = films["certification"].fillna("")
    for rating, name in CERT_FLAGS.items():
        out[name] = (cert == rating).astype(int)
    out["cert_unknown"] = (~cert.isin(list(CERT_FLAGS))).astype(int)  # includes NC-17 and unrated
    lang = films["original_language"].fillna("")
    out["is_en"] = (lang == "en").astype(int)
    counts = films.assign(lang=lang).groupby(["year", "lang"]).size().unstack(fill_value=0).cumsum()
    totals = counts.sum(axis=1)
    freq = []
    for year, language in zip(films["year"], lang):
        earlier = year - 1  # languages seen in years < film year only
        if earlier not in counts.index:
            freq.append(np.nan)
        else:
            seen = counts.loc[earlier, language] if language in counts.columns else 0
            freq.append(seen / totals.loc[earlier])
    out["lang_freq"] = freq
    runtime = films["runtime"].where(films["runtime"] > 0)
    out["runtime_short"] = (runtime < 90).astype(int)
    out["runtime_mid"] = runtime.between(90, 109.99).astype(int)
    out["runtime_long"] = runtime.between(110, 129.99).astype(int)
    out["runtime_epic"] = (runtime >= 130).astype(int)
    out["runtime_unknown"] = runtime.isna().astype(int)
    return out


def text_features(films: pd.DataFrame, fit_year: int) -> pd.DataFrame:
    """Overview+tagline SVD; the vectorizer is fit only on rows with year < ``fit_year``."""
    texts = (films["overview"].fillna("") + " " + films["tagline"].fillna("")).str.strip()
    train = (films["year"] < fit_year).to_numpy()
    train_part, eval_part = fit_transform_text_features(texts[train], texts[~train], TEXT_COMPONENTS)
    out = np.zeros((len(films), TEXT_COMPONENTS))
    out[train], out[~train] = train_part, eval_part
    return pd.DataFrame(out, columns=[f"text_svd_{i}" for i in range(TEXT_COMPONENTS)], index=films.index)


def v3_features(films: pd.DataFrame, base: pd.DataFrame, text_fit_year: int | None = None) -> pd.DataFrame:
    scale = market_scale(films)
    norm = (films["log_revenue"] - films["year"].map(scale["top10_mean"])).to_numpy()
    fit_year = int(films["year"].max()) if text_fit_year is None else text_fit_year
    prior_year = films["year"] - 1
    market = pd.DataFrame({
        "market_prior_scale": prior_year.map(scale["top10_mean"]),
        "market_prior_spread": prior_year.map(scale["top10_mean"] - scale["median"]),
    }, index=films.index)
    parts = [
        franchise_momentum_features(films, norm),
        ip_features(films),
        recency_entity_features(films, _id_lists(films["director_ids"]), norm, "director", nonfranchise=True),
        recency_entity_features(films, _id_lists(films["cast_ids"], 8), norm, "billed_cast", top3=True),
        recency_entity_features(films, _id_lists(films["production_company_ids"]), norm, "company"),
        market,
        holiday_flags(films),
        schedule_features(films, base["is_sequel"]),
        metadata_features(films),
        text_features(films, fit_year),
    ]
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------------------------------------
# Franchise / studio fatigue trajectory features (opt-in; not part of any tier). For a film of
# year Y every value uses only realised films with year < Y.
# ---------------------------------------------------------------------------------------------
FATIGUE_FEATURES = (
    "collection_last_minus_max_log", "collection_last_minus_prev_log",
    "distributor_recent3_minus_lifetime_log", "company_recent3_minus_lifetime_log",
)


def _recent_minus_lifetime(films: pd.DataFrame, keys: pd.Series) -> pd.Series:
    """Mean log gross over years [Y-3, Y-1] minus the mean over all years < Y for the film's key."""
    out = pd.Series(np.nan, index=films.index)
    observed = films.assign(key=keys)[films["log_revenue"].notna() & keys.notna()]
    for _, group in films.assign(key=keys)[keys.notna()].groupby("key"):
        history = observed[observed["key"] == group["key"].iloc[0]]
        for idx, year in group["year"].items():
            prior = history[history["year"] < year]
            recent = prior[prior["year"] >= year - RECENT_YEARS]
            if len(recent):
                out[idx] = recent["log_revenue"].mean() - prior["log_revenue"].mean()
    return out


def fatigue_features(films: pd.DataFrame) -> pd.DataFrame:
    """Decline of the latest installment vs the franchise peak / previous installment, and of the
    distributor / primary production company's trailing 3-year form vs its lifetime form."""
    out = pd.DataFrame(np.nan, index=films.index, columns=list(FATIGUE_FEATURES))
    observed = films[films["collection_id"].notna() & films["log_revenue"].notna()].sort_values("release_date")
    for _, group in films[films["collection_id"].notna()].groupby("collection_id"):
        history = observed[observed["collection_id"] == group["collection_id"].iloc[0]]
        for idx, year in group["year"].items():
            logs = history.loc[history["year"] < year, "log_revenue"].to_numpy()
            if len(logs):
                out.loc[idx, "collection_last_minus_max_log"] = logs[-1] - logs.max()
            if len(logs) > 1:
                out.loc[idx, "collection_last_minus_prev_log"] = logs[-1] - logs[-2]
    out["distributor_recent3_minus_lifetime_log"] = _recent_minus_lifetime(films, films["distributor"])
    primary_company = pd.Series([ids[0] if ids else None for ids in _id_lists(films["production_company_ids"], 1)],
                                index=films.index)
    out["company_recent3_minus_lifetime_log"] = _recent_minus_lifetime(films, primary_company)
    return out
