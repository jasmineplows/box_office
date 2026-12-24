#!/usr/bin/env python
"""Pass A (data only): pre-release book-popularity features for literary-source films.

Outputs (compact, committed):
    data/book_popularity_cache.csv      one row per target film (2010-2027)
    data/book_popularity_coverage.json  counts, resolution methods, dump info, sanity titles

Sources
-------
* Wikipedia book-page views (Wikimedia Pageviews REST API). Source literary work is
  resolved via the film's Wikidata entity (TMDB id P4947 -> P144 "based on", with a
  second hop so film -> musical -> novel works), then verified on Wikipedia
  (description / lead / categories must say book-like and not film). Fallback is
  direct "(novel)/(book)/..." titles, then Wikipedia search, with the same verification.
  Views = sum of monthly views in calendar year Y-1 (window ends (Y-1)-12-31).
* Open Library reading-log dump, streamed once, counting only shelf events dated
  before Y-01-01. NEVER live snapshot totals.

Intermediate caches (API responses, OL work-key mappings) live in /tmp/book_pop_work so
reruns do not re-query. The raw OL dump stays in /tmp and is never committed.

Usage:
    /tmp/box_office_venv/bin/python code/fetch_book_popularity.py [--dump /tmp/ol_reading_log.txt.gz]
"""
import argparse
import csv
import gzip
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent.parent
TMDB_CSV = ROOT / "data" / "tmdb_metadata_cache.csv"
OUT_CSV = ROOT / "data" / "book_popularity_cache.csv"
OUT_JSON = ROOT / "data" / "book_popularity_coverage.json"
WORK = Path("/tmp/book_pop_work")
DUMP_URL = "https://openlibrary.org/data/ol_dump_reading-log_latest.txt.gz"
UA = "box-office-research/1.0 (https://github.com/jasmineplows/box_office)"

KW_NOVEL = ["based on novel", "based on young adult", "based on book", "based on children's book"]
KW_EXTRA = ["based on short story", "based on memoir or autobiography", "based on fairy tale",
            "based on myths, legends or folklore", "based on song, poem or rhyme"]

BOOK_RE = re.compile(r"\b(novel|novella|short stor(?:y|ies)|memoir|autobiograph\w*|biograph\w*|poem|poetry|epic|"
                     r"fairy tale|fable|non-?fiction|book|folk ?tale|story collection|collection of (?:short )?stories)\b", re.I)
NONBOOK_RE = re.compile(r"\b(film|movie|television|tv series|miniseries|video game|musical|album|song|"
                        r"graphic novel|comic|comics|manga|anime|disambiguation|franchise|character)\b", re.I)

WORKERS = 4
S = requests.Session()
S.headers.update({"User-Agent": UA})


# ----------------------------------------------------------------- helpers
def jload(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def jsave(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def http_json(url, params=None, data=None, headers=None, tries=5, timeout=60, ok404=False):
    """GET/POST JSON with exponential backoff on 429/5xx/network errors."""
    last = None
    for i in range(tries):
        try:
            r = S.post(url, data=data, headers=headers, timeout=timeout) if data is not None else \
                S.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 404 and ok404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}"
                time.sleep(min(60, 2 ** i * 2))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 2 ** i * 2))
    raise RuntimeError(last)


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def strip_paren(t):
    return re.sub(r"\s*\([^)]*\)\s*$", "", t or "").strip()


def has_kw(kws, needles):
    k = kws.lower() if isinstance(kws, str) else ""
    return any(n in k for n in needles)


# ----------------------------------------------------------------- targets
def load_targets():
    df = pd.read_csv(TMDB_CSV, usecols=["tmdb_id", "title", "release_year", "keywords"])
    df = df[(df.release_year >= 2010) & (df.release_year <= 2027)].copy()
    df["kw_novel"] = df.keywords.map(lambda k: int(has_kw(k, KW_NOVEL)))
    df["kw_literary_extra"] = df.keywords.map(lambda k: int(has_kw(k, KW_EXTRA)))
    df = df[(df.kw_novel == 1) | (df.kw_literary_extra == 1)].copy()
    df = df.rename(columns={"release_year": "film_year"})
    return df.drop(columns="keywords").reset_index(drop=True), pd.read_csv(TMDB_CSV, usecols=["tmdb_id", "title", "release_year", "keywords"])


# ----------------------------------------------------------------- Wikipedia verification
def wp_info(titles):
    """Return {requested_title: info|None} with canonical title, description, lead, categories."""
    out = {}
    titles = list(dict.fromkeys(titles))
    for i in range(0, len(titles), 15):
        batch = titles[i:i + 15]
        j = http_json("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "format": "json", "titles": "|".join(batch), "redirects": 1,
            "prop": "description|extracts|categories|pageprops", "exintro": 1, "explaintext": 1,
            "exsentences": 2, "exlimit": "max", "cllimit": "max", "ppprop": "disambiguation"})
        time.sleep(0.15)
        q = j.get("query", {})
        alias = {}
        for n in q.get("normalized", []):
            alias[n["from"]] = n["to"]
        redir = {r["from"]: r["to"] for r in q.get("redirects", [])}
        pages = {p["title"]: p for p in q.get("pages", {}).values() if "missing" not in p}
        for t in batch:
            t1 = alias.get(t, t)
            t2 = redir.get(t1, t1)
            p = pages.get(t2)
            out[t] = None if p is None else {
                "title": p["title"], "desc": p.get("description", ""), "lead": p.get("extract", ""),
                "cats": " ".join(c["title"] for c in p.get("categories", [])),
                "disambig": "pageprops" in p and "disambiguation" in p["pageprops"]}
    return out


def verify_book(info, film_year):
    """True if the article is a literary work (not a film/musical/etc.) published before film_year."""
    if not info or info["disambig"]:
        return False
    desc, lead, cats = info["desc"], info["lead"], info["cats"]
    first = re.split(r"(?<=[a-z\)])\.\s", lead, maxsplit=1)[0][:300]
    if desc:
        if NONBOOK_RE.search(desc) or not BOOK_RE.search(desc):
            return False
    else:
        # no short description: require lead sentence + a book-ish category, and no film wording
        if NONBOOK_RE.search(first) or not BOOK_RE.search(first):
            return False
        if not re.search(r"(novels|books|short stories|poems|memoirs|fairy tales|fables|epic|literature|nonfiction)", cats, re.I):
            return False
    if re.search(r"Category:[^ ]*\bfilms\b", cats) and not BOOK_RE.search(desc or first):
        return False
    m = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", desc or "")
    if m and int(m.group(1)) >= film_year:
        return False
    return True


# ----------------------------------------------------------------- Wikidata + resolution
def sparql_batch(ids):
    vals = " ".join(f'"{i}"' for i in ids)
    q = f"""SELECT ?tmdb ?wT ?wA ?w2T ?w2A WHERE {{
  VALUES ?tmdb {{ {vals} }}
  ?film wdt:P4947 ?tmdb . ?film wdt:P144 ?w .
  OPTIONAL {{ ?s1 schema:about ?w ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?wT }}
  OPTIONAL {{ ?w wdt:P50 ?a . ?a rdfs:label ?wA FILTER(lang(?wA)="en") }}
  OPTIONAL {{ ?w wdt:P144 ?w2 .
    OPTIONAL {{ ?s2 schema:about ?w2 ; schema:isPartOf <https://en.wikipedia.org/> ; schema:name ?w2T }}
    OPTIONAL {{ ?w2 wdt:P50 ?a2 . ?a2 rdfs:label ?w2A FILTER(lang(?w2A)="en") }} }}
}}"""
    j = http_json("https://query.wikidata.org/sparql", data={"query": q, "format": "json"},
                  headers={"Accept": "application/sparql-results+json"}, tries=4, timeout=90)
    time.sleep(1.0)
    return j["results"]["bindings"]


def resolve_books(targets):
    path = WORK / "wiki_resolution.json"
    cache = jload(path, {})
    todo = targets[targets.tmdb_id.astype(str).map(lambda i: cache.get(i) is None)]
    print(f"[wiki] resolving {len(todo)} films ({len(cache)} cached)")
    if len(todo):
        # 1) Wikidata P144 (+1 hop)
        cands = defaultdict(list)  # tmdb -> [(title, author, method)]
        ids = [str(i) for i in todo.tmdb_id]
        for i in range(0, len(ids), 40):
            for b in sparql_batch(ids[i:i + 40]):
                v = lambda k: b.get(k, {}).get("value")
                t = v("tmdb")
                if v("wT"):
                    cands[t].append((v("wT"), v("wA"), "wikidata_p144"))
                if v("w2T"):
                    cands[t].append((v("w2T"), v("w2A") or v("wA"), "wikidata_p144_hop2"))
        alltitles = {c[0] for cs in cands.values() for c in cs}
        info = wp_info(sorted(alltitles)) if alltitles else {}
        for _, r in todo.iterrows():
            tid = str(r.tmdb_id)
            res = None
            # prefer first-hop candidates, then second hop
            for title, author, method in sorted(cands.get(tid, []), key=lambda c: c[2] == "wikidata_p144_hop2"):
                inf = info.get(title)
                if verify_book(inf, int(r.film_year)):
                    res = {"title": inf["title"], "method": method, "author": author}
                    break
            cache[tid] = res
        # 2) fallback for unresolved
        for _, r in todo.iterrows():
            tid = str(r.tmdb_id)
            if cache[tid]:
                continue
            cache[tid] = fallback_resolve(r.title, int(r.film_year)) or {"title": None, "method": "unresolved", "author": None}
            jsave(path, cache)
        for tid, v in cache.items():
            if v is None:
                cache[tid] = {"title": None, "method": "unresolved", "author": None}
        jsave(path, cache)
    return cache


def fallback_resolve(title, year):
    t = re.sub(r"\s*[:\-–].*$", "", title) if False else title
    sfx = ["(novel)", "(book)", "(novella)", "(short story)", "(memoir)", "(poem)", "(fairy tale)", ""]
    direct = [f"{t} {s}".strip() for s in sfx]
    info = wp_info(direct)
    for s, d in zip(sfx, direct):
        if verify_book(info.get(d), year):
            return {"title": info[d]["title"], "method": f"direct_title{(':' + s) if s else ':bare'}", "author": None}
    nt = norm(t)
    for q in (f"{t} novel", f"{t} book", f"{t} short story", f"{t} memoir"):
        j = http_json("https://en.wikipedia.org/w/api.php", params={
            "action": "query", "format": "json", "list": "search", "srsearch": q, "srlimit": 5, "srnamespace": 0})
        time.sleep(0.15)
        hits = [h["title"] for h in j.get("query", {}).get("search", []) if norm(strip_paren(h["title"])).startswith(nt) or nt.startswith(norm(strip_paren(h["title"])))]
        if not hits:
            continue
        inf = wp_info(hits)
        for h in hits:
            if verify_book(inf.get(h), year):
                return {"title": inf[h]["title"], "method": "wikipedia_search", "author": None}
    return None


# ----------------------------------------------------------------- pageviews
def wiki_views(title, year):
    """(views, months) for calendar year Y-1, or (None, 0)."""
    start = "20150701" if year - 1 == 2015 else f"{year - 1}0101"
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
           f"{quote(title.replace(' ', '_'), safe='')}/monthly/{start}/{year - 1}1231")
    j = http_json(url, ok404=True)
    time.sleep(0.1)
    if not j or not j.get("items"):
        return None, 0
    return sum(i["views"] for i in j["items"]), len(j["items"])


# ----------------------------------------------------------------- Open Library
def ol_lookup(title, author, year):
    """Return dict(status, work_key, first_publish_year, method, reason). 2 attempts per request."""
    bt = strip_paren(title)
    nt = norm(bt)
    for use_author in ([True, False] if author else [False]):
        params = {"title": bt, "fields": "key,title,author_name,first_publish_year", "limit": 20}
        if use_author:
            params["author"] = author
        try:
            j = http_json("https://openlibrary.org/search.json", params=params, tries=2, timeout=45)
        except RuntimeError as e:
            return {"status": "unavailable", "reason": f"search.json failed after 2 attempts: {e}"}
        time.sleep(0.4)
        best = None
        for rank, d in enumerate(j.get("docs", [])):
            fy = d.get("first_publish_year")
            if fy is None or fy >= year:
                continue
            ot = norm(d.get("title"))
            exact = ot == nt
            sub = norm((d.get("title") or "").split(":")[0]) == nt or ot.split(" ")[:len(nt.split())] == nt.split() and False
            if not (exact or sub):
                continue
            a_ok = bool(author) and any(norm(author).split()[-1:] and norm(author).split()[-1] in norm(a)
                                        for a in d.get("author_name", []))
            score = (a_ok, exact, -rank)
            if best is None or score > best[0]:
                best = (score, d, a_ok, exact)
        if best:
            _, d, a_ok, exact = best
            return {"status": "ok", "work_key": d["key"], "first_publish_year": d["first_publish_year"],
                    "method": ("exact" if exact else "subtitle") + ("_author" if a_ok else "")}
    return {"status": "no_match", "reason": "no title match with first_publish_year < film year"}


# ----------------------------------------------------------------- dump
def scan_dump(dump, needs):
    """needs: {work_key: [(tmdb_id, year), ...]}. Single streaming pass."""
    counts = defaultdict(lambda: {"want_to_read": 0, "already_read": 0, "currently_reading": 0, "total": 0, "max": ""})
    info = {"lines": 0, "min_date": None, "max_date": None, "shelves": Counter(), "header_ok": False}
    cutoff = {}
    with gzip.open(dump, "rt", encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f):
            p = line.rstrip("\n").split("\t")
            if n < 5 and len(p) != 4:
                raise RuntimeError(f"unexpected dump format at line {n}: {len(p)} columns")
            if len(p) != 4:
                continue
            wk, _, shelf, date = p
            if n == 0 and not wk.startswith("/works/"):
                raise RuntimeError(f"unexpected first column: {wk!r}")
            info["lines"] += 1
            if n < 200000:
                info["shelves"][shelf] += 1
            d = date[:10]
            if info["min_date"] is None or d < info["min_date"]:
                info["min_date"] = d
            if info["max_date"] is None or d > info["max_date"]:
                info["max_date"] = d
            lst = needs.get(wk)
            if not lst:
                continue
            sh = shelf.strip().lower().replace(" ", "_")
            for tid, y in lst:
                if d >= f"{y}-01-01":
                    continue
                c = counts[(tid, y)]
                if sh in ("want_to_read", "already_read", "currently_reading"):
                    c[sh] += 1
                c["total"] += 1
                if d > c["max"]:
                    c["max"] = d
    info["header_ok"] = info["lines"] > 0
    info["shelves"] = dict(info["shelves"])
    return counts, info


# ----------------------------------------------------------------- main
def lg(x):
    return math.log1p(x) if x is not None and not (isinstance(x, float) and math.isnan(x)) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="/tmp/ol_reading_log.txt.gz")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    t, full = load_targets()
    n_nov, n_ext = int(t.kw_novel.sum()), int(t.kw_literary_extra.sum())
    n_both = int(((t.kw_novel == 1) & (t.kw_literary_extra == 1)).sum())
    print(f"targets={len(t)} kw_novel={n_nov} kw_literary_extra={n_ext} overlap={n_both}")

    res = resolve_books(t)

    # --- pageviews (small thread pool; each request still backs off on 429/5xx)
    pv_path = WORK / "pageviews.json"
    pv = jload(pv_path, {})
    rows = []
    for _, r in t.iterrows():
        y = int(r.film_year)
        rr = res[str(r.tmdb_id)]
        rows.append(dict(tmdb_id=int(r.tmdb_id), title=r.title, film_year=y, kw_novel=int(r.kw_novel),
                         kw_literary_extra=int(r.kw_literary_extra), wiki_book_title=rr["title"],
                         wiki_resolution_method=rr["method"], wiki_views_prev_yr=float("nan"),
                         wiki_views_window_months=0, wiki_book_views_available=0, _author=rr.get("author")))

    def _pv(key):
        title, y = key.rsplit("|", 1)
        try:
            return key, wiki_views(title, int(y))
        except RuntimeError as e:
            print(f"[pageviews] {title} failed: {e}")
            return key, None

    need_pv = sorted({f"{r['wiki_book_title']}|{r['film_year']}" for r in rows
                      if r["wiki_book_title"] and r["film_year"] >= 2016} - set(pv))
    print(f"[pageviews] fetching {len(need_pv)} ({len(pv)} cached)")
    with ThreadPoolExecutor(WORKERS) as ex:
        for i, (k, v) in enumerate(ex.map(_pv, need_pv)):
            if v is not None:  # never cache failures
                pv[k] = list(v)
            if i % 50 == 49:
                jsave(pv_path, pv)
    jsave(pv_path, pv)
    for row in rows:
        if row["wiki_book_title"] and row["film_year"] >= 2016:
            v, m = pv.get(f"{row['wiki_book_title']}|{row['film_year']}", [None, 0])
            if v is not None:
                row.update(wiki_views_prev_yr=v, wiki_views_window_months=m, wiki_book_views_available=1)

    # --- Open Library mapping
    map_path = WORK / "ol_map.json"
    omap = jload(map_path, {})
    okey = lambda row: f"{row['wiki_book_title']}|{row['_author']}|{row['film_year']}"
    need_ol = {okey(r): r for r in rows if r["wiki_book_title"]
               and (okey(r) not in omap or omap[okey(r)].get("status") == "unavailable")}
    print(f"[ol] mapping {len(need_ol)} books ({len(omap)} cached)")

    def _ol(item):
        k, r = item
        return k, ol_lookup(r["wiki_book_title"], r["_author"], r["film_year"])

    with ThreadPoolExecutor(WORKERS) as ex:
        for i, (k, v) in enumerate(ex.map(_ol, need_ol.items())):
            omap[k] = v
            if i % 50 == 49:
                jsave(map_path, omap)
    jsave(map_path, omap)
    for row in rows:
        row["_ol"] = omap[okey(row)] if row["wiki_book_title"] else \
            {"status": "no_book_title", "reason": "no source book resolved"}

    # --- dump scan
    needs = defaultdict(list)
    for row in rows:
        if row["_ol"]["status"] == "ok":
            needs[row["_ol"]["work_key"]].append((row["tmdb_id"], row["film_year"]))
    dump_info, counts = None, {}
    dump_err = None
    if needs:
        try:
            print(f"[dump] scanning {args.dump} for {len(needs)} work keys")
            counts, dump_info = scan_dump(args.dump, needs)
        except (OSError, RuntimeError, EOFError) as e:
            dump_err = f"{type(e).__name__}: {e}"
            print("[dump] FAILED:", dump_err)

    out = []
    for row in rows:
        o = row.pop("_ol")
        row.pop("_author")
        y = row["film_year"]
        row["wiki_book_views_prev_yr_log"] = lg(row["wiki_views_prev_yr"])
        row.update(ol_work_key=None, ol_first_publish_year=None, ol_want_to_read_pre_y=float("nan"),
                   ol_already_read_pre_y=float("nan"), ol_currently_reading_pre_y=float("nan"),
                   ol_total_logs_pre_y=float("nan"), max_log_date=None,
                   ol_status=o["status"], ol_match_method=o.get("method"), ol_unavailable_reason=o.get("reason"))
        if o["status"] == "ok":
            row.update(ol_work_key=o["work_key"], ol_first_publish_year=o["first_publish_year"])
            if dump_err:
                row.update(ol_status="unavailable", ol_unavailable_reason=f"reading-log dump unusable: {dump_err}")
            else:
                c = counts.get((row["tmdb_id"], y), {"want_to_read": 0, "already_read": 0, "currently_reading": 0, "total": 0, "max": ""})
                row.update(ol_want_to_read_pre_y=c["want_to_read"], ol_already_read_pre_y=c["already_read"],
                           ol_currently_reading_pre_y=c["currently_reading"], ol_total_logs_pre_y=c["total"],
                           max_log_date=c["max"] or None)
                if c["max"]:
                    assert int(c["max"][:4]) < y, f"leak: {row['title']} max_log_date {c['max']} >= {y}"
        for k_src, k_dst in (("ol_want_to_read_pre_y", "ol_want_to_read_pre_y_log"),
                             ("ol_already_read_pre_y", "ol_already_read_pre_y_log"),
                             ("ol_total_logs_pre_y", "ol_total_logs_pre_y_log")):
            row[k_dst] = lg(row[k_src])
        out.append(row)

    cols = ["tmdb_id", "title", "film_year", "kw_novel", "kw_literary_extra", "wiki_book_title",
            "wiki_resolution_method", "wiki_views_prev_yr", "wiki_views_window_months",
            "wiki_book_views_prev_yr_log", "wiki_book_views_available", "ol_work_key", "ol_first_publish_year",
            "ol_want_to_read_pre_y", "ol_already_read_pre_y", "ol_currently_reading_pre_y", "ol_total_logs_pre_y",
            "ol_want_to_read_pre_y_log", "ol_already_read_pre_y_log", "ol_total_logs_pre_y_log", "max_log_date",
            "ol_status", "ol_match_method", "ol_unavailable_reason"]
    df = pd.DataFrame(out)[cols]
    df.to_csv(OUT_CSV, index=False, float_format="%.6g")
    # hard leak check on the written file
    chk = df.dropna(subset=["max_log_date"])
    assert (chk.max_log_date.str[:4].astype(int) < chk.film_year).all()

    # --- coverage JSON + sanity
    named = [("Dune", "startswith"), ("Project Hail Mary", "startswith"), ("The Hunger Games", "startswith"),
             ("Wicked", "startswith"), ("Oppenheimer", "startswith"), ("The Odyssey", "startswith"),
             ("Treasure Island", "startswith"), ("The Magician's Nephew", "contains"),
             ("The Nightingale", "startswith"), ("Tomorrow, and Tomorrow, and Tomorrow", "startswith"),
             ("The Hunt for Gollum", "contains")]
    full["kn"] = full.keywords.map(lambda k: int(has_kw(k, KW_NOVEL)))
    full["ke"] = full.keywords.map(lambda k: int(has_kw(k, KW_EXTRA)))
    full["nt"] = full.title.map(norm)
    sanity = []
    for pat, mode in named:
        p = norm(pat)
        m = full[full.nt.str.startswith(p)] if mode == "startswith" else full[full.nt.str.contains(p, regex=False)]
        if m.empty:
            sanity.append({"query": pat, "found": False})
        for _, r in m.iterrows():
            rec = df[df.tmdb_id == r.tmdb_id]
            d = rec.iloc[0].to_dict() if len(rec) else {}
            sanity.append({"query": pat, "found": True, "tmdb_id": int(r.tmdb_id), "title": r.title,
                           "film_year": int(r.release_year), "kw_novel": int(r.kn), "kw_literary_extra": int(r.ke),
                           "in_targets": bool(len(rec)),
                           **{k: d.get(k) for k in ("wiki_book_title", "wiki_resolution_method", "wiki_views_prev_yr",
                                                    "wiki_views_window_months", "ol_work_key", "ol_status",
                                                    "ol_want_to_read_pre_y", "ol_already_read_pre_y",
                                                    "ol_total_logs_pre_y", "max_log_date")}})
    resolved = int(df.wiki_book_title.notna().sum())
    cov = {
        "n_targets": len(df), "kw_novel": n_nov, "kw_literary_extra": n_ext, "kw_overlap": n_both,
        "union": len(df),
        "wiki_resolution_method_counts": df.wiki_resolution_method.value_counts().to_dict(),
        "wiki_resolved": resolved, "wiki_match_rate": round(resolved / len(df), 4),
        "wiki_views_available": int(df.wiki_book_views_available.sum()),
        "wiki_window_months_counts": {str(k): int(v) for k, v in df.wiki_views_window_months.value_counts().items()},
        "wiki_views_note": "2010-2015 unavailable (API starts 2015-07); 2016 covers Jul-Dec 2015 only (6 months)",
        "ol_status_counts": df.ol_status.value_counts().to_dict(),
        "ol_match_method_counts": df.ol_match_method.value_counts(dropna=True).to_dict(),
        "ol_unavailable_reasons": sorted({str(x) for x in df.ol_unavailable_reason.dropna()})[:10],
        "ol_dump": {"url": DUMP_URL, "error": dump_err, **(dump_info or {})},
        "max_log_date_year_lt_film_year_all_rows": True,
        "ol_note": ("Counts use reading-log events dated before Y-01-01 only. Dump rows carry each user's latest "
                    "shelf date, so a book re-shelved later is excluded from earlier years (undercount, never leak)."),
        "sanity_titles": sanity,
    }
    OUT_JSON.write_text(json.dumps(cov, indent=2, default=str))
    print(json.dumps({k: v for k, v in cov.items() if k != "sanity_titles"}, indent=2, default=str))
    print("\n== sanity titles ==")
    for s in sanity:
        print(s)


if __name__ == "__main__":
    sys.exit(main())
