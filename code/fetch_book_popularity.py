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

AUDIT_JSON = ROOT / "data" / "book_popularity_audit.json"
OL_WORK_RE = re.compile(r"^/works/OL\d+W$")  # work keys only; /M (edition) keys are never valid

# --------------------------------------------------------------------------------------------
# Reviewed, deterministic override map (audit of every row resolved by a non-P144 fallback).
# Keyed by (tmdb_id, film_year). A string is the exact, verified English-Wikipedia book article;
# None means unresolved (film mis-tagged as literary, or the real source has no standalone
# English-Wikipedia book article). Applied AFTER resolution; fallback rules above are unchanged.
# Evidence: the film's Wikipedia lead ("based on ..."), Wikidata P144, TMDB overview/keywords.
# --------------------------------------------------------------------------------------------
WIKI_BOOK_OVERRIDES = {
    # replaced with the verified source work
    (257445, 2015): "Goosebumps",                       # film based on R. L. Stine's Goosebumps books (P144 -> series)
    (328387, 2016): "Nerve (Ryan novel)",               # Jeanne Ryan's 2012 YA novel, not Dick Francis's Nerve
    (353491, 2017): "The Dark Tower (series)",          # film adapts the series, not volume VII
    (400650, 2018): "Mary Poppins (book series)",       # Wikidata P144 target; "(character)" is not a book
    (491584, 2018): "The Elephant Vanishes",            # Murakami's "Barn Burning" is collected here (film lead)
    (559907, 2021): "Sir Gawain and the Green Knight",  # Wikidata P144; "(novel)" was Iris Murdoch's unrelated book
    (1706702, 2026): "Book of Daniel",                  # Daniel 3 (fiery furnace); "Daniel (biblical figure)" is a person
    # unresolved: wrong match, mis-tagged, or source book has no standalone enwiki article
    (23168, 2010): None, (41210, 2010): None, (70670, 2012): None, (112205, 2013): None,
    (119283, 2013): None, (224141, 2014): None, (449856, 2017): None, (457136, 2018): None,
    (399402, 2018): None, (489928, 2018): None, (433501, 2021): None, (1016084, 2023): None,
    (1086747, 2024): None, (507241, 2024): None, (1032472, 2024): None, (1087891, 2025): None,
    (1214931, 2025): None, (1146058, 2026): None, (1302904, 2026): None, (1195803, 2026): None,
    (1397485, 2026): None, (1482214, 2027): None, (1658611, 2027): None, (1755624, 2027): None,
    (1611116, 2027): None,
}

# Verified Open Library work keys: (work_key, first_publish_year), or None = no canonical OL work
# (series, folk tale or many competing translations) -> OL fields left empty rather than guessed.
OL_WORK_KEY_OVERRIDES = {
    (1368337, 2026): ("/works/OL26446888W", 1946),  # Homer, The Odyssey (118 editions; 129 pre-2026 logs). Old key had 0
    (1242434, 2025): ("/works/OL167051W", 1959),    # Ed McBain / Evan Hunter, King's Ransom (old key was an /M edition)
    (758866, 2021): ("/works/OL34944508W", 2017),   # Murakami, Men Without Women (old key was Hemingway's 1927 book)
    (1033148, 2025): ("/works/OL17867077W", 2012),  # Ariana Harwicz, Mátate, amor (old key was Kathryn Casey's book)
    (328387, 2016): ("/works/OL16486386W", 2012),   # Jeanne Ryan, Nerve
    (400650, 2018): ("/works/OL262141W", 1934),     # P. L. Travers, Mary Poppins
    (150689, 2015): None,                           # Cinderella: old key was a Marcia Brown picture book
    (420817, 2019): None,                           # Aladdin: old key was a Lucy Kincaid retelling
    (257445, 2015): None,                           # Goosebumps: series, no single work
    (353491, 2017): None,                           # The Dark Tower: series, no single work
    (559907, 2021): None,                           # Gawain: many competing translation works
    (491584, 2018): None,                           # The Elephant Vanishes: only an audio edition record exists
    (1706702, 2026): None,                          # Book of Daniel: only unrelated Doctorow/commentary works match
}

AUDIT_REASONS = {
    23168: "Film adapts Chuck Hogan's 2004 novel Prince of Thieves (film lead); 'The Town (Faulkner novel)' is an unrelated 1957 book. Prince of Thieves has no standalone enwiki article (only a disambiguation entry).",
    41210: "Film is inspired by Jeffrey Eugenides's short story 'Baster' (film lead); 'The Switch (novel)' is unrelated. 'Baster' has no enwiki article (redirects to the Basters ethnic group).",
    58595: "TMDB keyword 'based on fairy tale'; the film retells the Grimm fairy tale, enwiki 'Snow White' (German fairy tale). Folk-tale source accepted.",
    70670: "Film is based on Jo Nesbo's 2008 novel Hodejegerne; 'Headhunters (novel)' is John King's unrelated 1990s novel. Nesbo's novel has no enwiki article (only a disambiguation entry).",
    112205: "Film is based on Tonino Benacquista's 2004 novel Malavita (Badfellas); 'The Family (Puzo novel)' is unrelated. Malavita novel has no enwiki article (disambiguation only).",
    119283: "Film is adapted from Richard Stark's Flashfire (Parker novel 19); 'Parker's Back' is a different book. The Stark Flashfire novel has no standalone enwiki article ('Flashfire (novel)' is a 2006 David Sherman book).",
    224141: "Film is based on the Sondheim/Lapine 1987 musical (film lead), not a book; 'Into the Woods (novel)' is Lyn Gardner's unrelated 2006 children's novel. Musical source is not a standalone book.",
    150689: "Disney live-action retelling of the Cinderella folk tale (TMDB 'based on fairy tale'); enwiki 'Cinderella' (European folk tale) is the source. Old OL key was an arbitrary picture book, cleared.",
    257445: "Film is built on R. L. Stine's Goosebumps book series (Wikidata P144 -> enwiki 'Goosebumps'); 'Goosebumps HorrorLand' is one sub-series. OL: series, no single work.",
    259316: "Wikidata P144 chain: film -> screenplay -> 2001 book Fantastic Beasts and Where to Find Them (enwiki '(book)'); OL work is J. K. Rowling's.",
    328387: "Film is based on Jeanne Ryan's 2012 YA novel Nerve (enwiki 'Nerve (Ryan novel)'); 'Nerve (Francis novel)' is Dick Francis's unrelated 1964 book. OL key was Dick Francis's work; fixed.",
    321612: "Live-action remake of Disney's film; underlying source is the fairy tale (Wikidata P144 La Belle et la Bete; TMDB 'based on fairy tale'); enwiki 'Beauty and the Beast'.",
    353491: "Film adapts the Dark Tower series as a whole (Wikidata P144 -> series); 'The Dark Tower VII' is a single later volume. OL: series, no single work.",
    449856: "TMDB 'Lucky' (2017, Castellitto) is the Italian film Fortunata (enwiki 'Fortunata (film)', no source book credited); 'Lucky (memoir)' is Alice Sebold's unrelated memoir. Mis-tagged.",
    400650: "Wikidata P144 -> Mary Poppins book series by P. L. Travers (enwiki 'Mary Poppins (book series)'); '(character)' is not a book.",
    457136: "Film is based on John Guy's 2004 biography Queen of Scots: The True Life of Mary Stuart (film lead); 'Mary Queen of Scots (Fraser book)' is Antonia Fraser's different 1969 book. Guy's book has no enwiki article.",
    399402: "Film is based on the 2012 novel Firing Point by Don Keith and George Wallace (film lead); 'Hunter (Pierce novel)' is unrelated and enwiki 'Firing Point' is Mike Maden's 2020 Clancy novel. No article for the Keith/Wallace novel.",
    491584: "Film is based on Murakami's short story 'Barn Burning' from The Elephant Vanishes (film lead); 'Capitol (short story collection)' is unrelated. Replaced with the collection article.",
    489928: "Film is adapted from Sybil Rosen's memoir Living in the Woods in a Tree (film lead); 'Blaze (novel)' is Stephen King's unrelated book. The memoir has no enwiki article.",
    420817: "Aladdin is the Arabian Nights folk tale (TMDB 'based on myths, legends or folklore'; enwiki 'Aladdin', Middle-Eastern folk tale). Old OL key was an arbitrary retelling, cleared.",
    596161: "Film is based on Larry Watson's 2013 novel Let Him Go (film lead); enwiki 'Let Him Go (novel)' is that book; OL work is Watson's.",
    559907: "Film is based on the Middle English romance (Wikidata P144 -> 'Sir Gawain and the Green Knight'); 'The Green Knight (novel)' is Iris Murdoch's unrelated novel. OL key was Murdoch's; cleared (many competing translation works).",
    758866: "Film is based on Murakami's short story 'Drive My Car' from Men Without Women (2014); the enwiki collection article is correct. OL key was Hemingway's 1927 Men Without Women; fixed to Murakami's work.",
    433501: "Film is based on Randall Sullivan's 2002 book LAbyrinth (film lead); 'City of Lies (novel)' is Ramita Navai's unrelated book. LAbyrinth has no enwiki article.",
    791177: "Film is based on Camille DeAngelis's 2015 novel Bones & All (Wikidata P144); enwiki 'Bones & All (novel)'; OL work is DeAngelis's.",
    980078: "Film is a horror reinterpretation of A. A. Milne's 1926 Winnie-the-Pooh book (public-domain entry; TMDB 'based on children's book'); enwiki 'Winnie-the-Pooh (book)'.",
    1016084: "Film is loosely adapted from McNish and Silcoff's Losing the Signal (film lead); 'Blackberry Wine' is Joanne Harris's unrelated novel. Losing the Signal has no enwiki article.",
    1086747: "Film is based on A. M. Shine's novel The Watchers (film lead); the mapped surveillance-state nonfiction book is unrelated. The novel has no enwiki article.",
    839033: "Film expands Appendix A of The Lord of the Rings (Wikidata P144 -> Appendices); appendices are part of the novel, so enwiki 'The Lord of the Rings' is accepted.",
    507241: "Film is based on Jay Bonansinga's 1997 novel The Killer's Game (film lead); 'The Killer (short story)' is unrelated. The novel has no enwiki article.",
    1032472: "Film is based on Olafur Johann Olafsson's novel Touch (film lead); 'Touch Me (novel)' is Lucy Monroe's unrelated book. Olafsson's novel has no enwiki article.",
    1087891: "Film is based on Robert Littell's 1981 novel The Amateur (film lead); 'The Amateur Gentleman' is Jeffery Farnol's 1913 novel. Littell's novel has no enwiki article.",
    1083433: "Film is a legacy sequel to the 1997 film adapted from Lois Duncan's 1973 novel I Know What You Did Last Summer (TMDB 'based on novel'); enwiki '(novel)' and OL work are Duncan's.",
    1214931: "Film is based on Jack El-Hai's 2013 book The Nazi and the Psychiatrist (film lead); 'Nuremberg and Vietnam' is Telford Taylor's unrelated book. El-Hai's book has no enwiki article.",
    1033148: "Film is based on Ariana Harwicz's 2012 novel Die, My Love (Wikidata P144); enwiki 'Die, My Love' correct. OL key was Kathryn Casey's 2007 book; fixed to Harwicz's work.",
    1242434: "Film remakes High and Low, itself based on Ed McBain's 1959 novel King's Ransom (film lead); enwiki 'King's Ransom (novel)' is correct. OL key was an /M edition key; fixed to the work key.",
    1146058: "Film is based on Deborah Diesen's children's book The Pout-Pout Fish, but enwiki 'The Pout-Pout Fish' redirects to the author page 'Deborah Diesen', which is not a book article.",
    1302904: "Film is based on Alice Hoffman's 2021 novel The Book of Magic (film lead), not Practical Magic (1995). The Book of Magic has no enwiki article.",
    1195803: "Film is based on the short story 'The Wicker Husband' by Ursula Wills (film lead); 'Cast of Shadows' is Kevin Guilfoile's unrelated novel. Story has no enwiki article.",
    1706702: "Biblical narrative (Daniel 3, fiery furnace; TMDB overview); 'Daniel (biblical figure)' is a person page. Replaced with enwiki 'Book of Daniel'. OL: only unrelated works match, cleared.",
    1397485: "Film is based on Hayley Kiyoko's own song/music video and 2023 book of the same name (film lead); enwiki 'Girls Like Girls' is the song, 'Girl (short story)' is unrelated. No book article.",
    1482214: "Film is based on Philip Fracassi's short story 'Fail-Safe' (film lead); 'Skeletons on the Zahara' is Dean King's unrelated nonfiction. Story has no enwiki article.",
    1646360: "Film adapts Lynn Painter's 2025 YA novel Fake Skating (enwiki 'Fake Skating', published 2025-09-30); OL work is Painter's.",
    1658611: "Film is based on Dave Eggers's short story 'The Comebacker' (film lead); 'The Comeback (novel)' is Ella Berman's unrelated novel. Story has no enwiki article (page is the film).",
    1755624: "Film is based on an original story by Bryce McGuire (film lead), not a book; 'Sleepovers (novel)' is Jacqueline Wilson's unrelated novel. Mis-tagged.",
    1284510: "Film adapts Gabrielle Zevin's 2022 novel (TMDB 'based on novel'); enwiki '(novel)' and OL work are Zevin's.",
    1611116: "Film is adapted from Freida McFadden's 2023 novel The Housemaid's Secret (film lead); 'The Housemaid (novel)' is the first book, adapted by the 2025 film. The sequel novel has no enwiki article.",
}

AUDIT_NOTES = {
    "the_odyssey": ("tmdb 1368337 (2026): old ol_work_key /works/OL40486321W (first_publish_year 2017, a recent edition-style record) had 0 pre-2026 logs. "
                    "Open Library search for Homer 'The Odyssey' returns canonical work /works/OL26446888W (first_publish_year 1946, 118 editions) "
                    "with 129 reading-log events dated before 2026-01-01 in the dump. Added as OL_WORK_KEY_OVERRIDES. Many other translation works exist "
                    "(e.g. OL17812254W 49 logs), so the count is an undercount of total Odyssey interest, never a leak."),
    "lotr_hunt_for_gollum": ("tmdb 1090869 (2027): left unresolved. Wikipedia describes it as 'based on characters created by J. R. R. Tolkien' with material from "
                             "the appendices of The Lord of the Rings; there is no genuine single standalone source book (Wikidata has no P144 target)."),
    "highest_2_lowest": ("tmdb 1242434 (2025): old ol_work_key /works/OL12729381M was an edition key (King's Ransom, Evan Hunter/Rosaly Kerr, 2000 edition; type /type/edition). "
                         "Replaced by the work key /works/OL167051W (King's Ransom, Evan Hunter/Ed McBain, first published 1959); enwiki title 'King's Ransom (novel)' confirmed."),
    "other_ol_key_fixes": ("Drive My Car (OL63000W was Hemingway's 1927 Men Without Women -> Murakami's /works/OL34944508W); Die My Love (Kathryn Casey -> Ariana Harwicz "
                           "/works/OL17867077W); Nerve (Dick Francis -> Jeanne Ryan /works/OL16486386W); Cinderella and Aladdin keys were arbitrary retellings and are cleared."),
}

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


def apply_wiki_overrides(targets, res):
    """Apply WIKI_BOOK_OVERRIDES on a copy of `res` (the /tmp cache is never rewritten).

    Returns (new_res, audit_rows). Audit covers every film resolved by a non-P144 fallback
    (anything but wikidata_p144 / unresolved); replaced titles must exist on enwiki, be non-disambiguation
    pages and match the override string exactly (no silent redirects).
    """
    new = {k: dict(v) for k, v in res.items()}
    tkey = {(int(r.tmdb_id), int(r.film_year)): r for _, r in targets.iterrows()}
    for key in WIKI_BOOK_OVERRIDES:
        assert key in tkey, f"override key {key} is not a target film"
    repl = sorted({t for t in WIKI_BOOK_OVERRIDES.values() if t})
    info = wp_info(repl) if repl else {}
    for t in repl:
        assert info.get(t) and not info[t]["disambig"] and info[t]["title"] == t, f"override title not an exact enwiki article: {t}"
    audit = []
    for (tid, yr), r in tkey.items():
        old = res[str(tid)]
        if old["method"] in ("wikidata_p144", "unresolved"):
            assert (tid, yr) not in WIKI_BOOK_OVERRIDES, f"override on non-audited row {(tid, yr)}"
            continue
        assert tid in AUDIT_REASONS, f"missing audit reason for {(tid, yr)}"
        if (tid, yr) in WIKI_BOOK_OVERRIDES:
            title = WIKI_BOOK_OVERRIDES[(tid, yr)]
            if title is None:
                new[str(tid)] = {"title": None, "method": "unresolved", "author": None}
                decision = "unresolved"
            else:
                new[str(tid)] = {"title": title, "method": "manual_override", "author": None}
                decision = "replaced"
        else:
            decision = "confirmed_correct"
        audit.append({"tmdb_id": tid, "title": r.title, "film_year": yr, "method": old["method"],
                      "old_wiki_book_title": old["title"], "new_wiki_book_title": new[str(tid)]["title"],
                      "decision": decision, "reason": AUDIT_REASONS[tid]})
    audit.sort(key=lambda a: (a["film_year"], a["tmdb_id"]))
    return new, audit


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
    res, audit_rows = apply_wiki_overrides(t, res)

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
    ol_ovr = lambda row: (row["tmdb_id"], row["film_year"]) in OL_WORK_KEY_OVERRIDES
    need_ol = {okey(r): r for r in rows if r["wiki_book_title"] and not ol_ovr(r)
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
        if not row["wiki_book_title"]:
            row["_ol"] = {"status": "no_book_title", "reason": "no source book resolved"}
        elif ol_ovr(row):
            ov = OL_WORK_KEY_OVERRIDES[(row["tmdb_id"], row["film_year"])]
            if ov is None:
                row["_ol"] = {"status": "no_match", "reason": "manual override: no canonical Open Library work (series, folk tale or competing translations)"}
            else:
                assert OL_WORK_RE.match(ov[0]) and ov[1] < row["film_year"], f"bad OL override {ov}"
                row["_ol"] = {"status": "ok", "work_key": ov[0], "first_publish_year": ov[1], "method": "manual_override"}
        else:
            row["_ol"] = omap[okey(row)]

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
            assert OL_WORK_RE.match(o["work_key"]), f"non-work OL key for {row['title']}: {o['work_key']}"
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
    # nullable integer: exact view counts (float_format="%.6g" would round >6-digit counts); schema unchanged
    df["wiki_views_prev_yr"] = df["wiki_views_prev_yr"].round().astype("Int64")
    df.to_csv(OUT_CSV, index=False, float_format="%.6g")

    # --- audit of all fallback-resolved rows (decision per row + notes)
    summary = Counter(a["decision"] for a in audit_rows)
    for k in ("confirmed_correct", "replaced", "unresolved"):
        summary.setdefault(k, 0)
    assert len(audit_rows) == 47 and sum(summary.values()) == 47, f"expected 47 audited rows, got {len(audit_rows)}"
    for a in audit_rows:
        a["new_ol_work_key"] = df.loc[df.tmdb_id == a["tmdb_id"], "ol_work_key"].iloc[0]
        a["new_ol_work_key"] = None if pd.isna(a["new_ol_work_key"]) else a["new_ol_work_key"]
    AUDIT_JSON.write_text(json.dumps({"summary": dict(summary), "notes": AUDIT_NOTES, "rows": audit_rows}, indent=2, default=str))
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
        "wiki_override_audit": {"file": "data/book_popularity_audit.json", **{k: int(v) for k, v in summary.items()},
                                "ol_work_key_overrides": len(OL_WORK_KEY_OVERRIDES),
                                "ol_work_keys_all_end_in_W": bool(df.ol_work_key.dropna().str.endswith("W").all())},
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
