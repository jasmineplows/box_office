"""Fetch 2026 US domestic actuals and the 2027 release slate from Box Office Mojo.

Writes data/bom_2026_actuals.csv and data/slate_2027.csv. Re-releases (BOM's "Re-release" tag) and event-cinema distributors are excluded. Release dates come from
the BOM release calendar, which carries full dates, genres, cast and scale; the
yearly chart supplies the domestic gross and is joined on the BOM release id.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from box_office_features import is_event_distributor

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
BASE_URL = "https://www.boxofficemojo.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; box-office-research)"}
REQUEST_PAUSE_SECONDS = 1.0
MAX_ATTEMPTS = 4
RELEASE_ID = re.compile(r"/release/(rl\d+)")
RUNTIME = re.compile(r"(?:(\d+) hr)?\s*(?:(\d+) min)?$")


def get_html(url: str) -> str:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        response = requests.get(url, headers=HEADERS, timeout=30)
        if response.ok:
            time.sleep(REQUEST_PAUSE_SECONDS)
            return response.text
        if attempt == MAX_ATTEMPTS:
            response.raise_for_status()
        time.sleep(REQUEST_PAUSE_SECONDS * 2**attempt)


def parse_runtime_minutes(text: str) -> float:
    match = RUNTIME.search(text.strip())
    if not match or not any(match.groups()):
        return float("nan")
    hours, minutes = (int(g) if g else 0 for g in match.groups())
    return float(hours * 60 + minutes)


def parse_calendar_page(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    rows, current_date = [], None
    for tr in soup.select("table tr"):
        label = tr.select_one(".mojo-group-label-text")
        if label:
            current_date = pd.to_datetime(label.get_text(strip=True), format="%a %b %d, %Y")
            continue
        details = tr.select_one(".mojo-schedule-release-details")
        link = tr.select_one("a[href*='/release/']")
        cells = tr.select("td")
        if details is None or link is None or len(cells) < 3 or current_date is None:
            continue
        genres_div = details.select_one(".mojo-schedule-genres")
        genres = [g.split()[0] for g in genres_div.get_text().split("·") if g.strip()] if genres_div else []
        cast, runtime = "", float("nan")
        for section in details.select("div.a-section"):
            text = section.get_text(" ", strip=True)
            if text.startswith("With:"):
                cast = text.removeprefix("With:").strip()
            elif re.fullmatch(r"(\d+ hr)?\s*(\d+ min)?", text) and text:
                runtime = parse_runtime_minutes(text)
        rows.append(
            {
                "bom_release_id": RELEASE_ID.search(link["href"]).group(1),
                "title": details.select_one("h3").get_text(strip=True),
                "release_date": current_date.strftime("%Y-%m-%d"),
                "distributor": cells[1].get_text(" ", strip=True),
                "scale": cells[2].get_text(strip=True),
                "genres": ",".join(genres),
                "cast": cast,
                "runtime_min": runtime,
                "is_rerelease": "Re-release" in details.get_text(),
            }
        )
    return rows


def fetch_calendar(year: int) -> pd.DataFrame:
    rows = []
    for month in range(1, 13):
        html = get_html(f"{BASE_URL}/calendar/{year}-{month:02d}-01/")
        rows.extend(parse_calendar_page(html))
    calendar = pd.DataFrame(rows).drop_duplicates("bom_release_id")
    in_year = calendar["release_date"].str.startswith(f"{year}-")
    keep = in_year & ~calendar["is_rerelease"] & ~is_event_distributor(calendar["distributor"])
    return calendar[keep].drop(columns="is_rerelease").reset_index(drop=True)


def fetch_year_chart(year: int) -> pd.DataFrame:
    html = get_html(f"{BASE_URL}/year/{year}/")
    chart = pd.read_html(io.StringIO(html))[0]
    ids = [
        RELEASE_ID.search(a["href"]).group(1)
        for a in BeautifulSoup(html, "lxml").select("table a[href*='/release/']")
    ]
    chart = chart.assign(bom_release_id=ids)
    chart["domestic_revenue"] = pd.to_numeric(
        chart["Total Gross"].str.replace(r"[$,]", "", regex=True), errors="coerce"
    )
    chart["theaters"] = pd.to_numeric(chart["Theaters"], errors="coerce")
    return chart.rename(columns={"Rank": "rank"})[
        ["bom_release_id", "rank", "domestic_revenue", "theaters"]
    ]


def build_actuals_2026() -> pd.DataFrame:
    actuals = fetch_calendar(2026).merge(fetch_year_chart(2026), on="bom_release_id")
    actuals = actuals[actuals["domestic_revenue"] > 0]
    return actuals.sort_values("rank").reset_index(drop=True)


def build_slate_2027() -> pd.DataFrame:
    return fetch_calendar(2027).sort_values(["release_date", "title"]).reset_index(drop=True)


def main() -> None:
    actuals = build_actuals_2026()
    slate = build_slate_2027()
    actuals.to_csv(DATA_DIR / "bom_2026_actuals.csv", index=False)
    slate.to_csv(DATA_DIR / "slate_2027.csv", index=False)
    print(f"2026 actuals: {len(actuals)} films; 2027 slate: {len(slate)} films "
          f"({(slate['scale'] == 'Wide').sum()} wide)")


if __name__ == "__main__":
    main()
