"""OEIS local mirror: bulk dumps, candidate JSON/text fetch, lazy b-files."""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

from data.config_loader import load_config
from data.parse_signature import parse_signature_from_entry
from data.rec_index import load_candidates

STRIPPED_URL = "https://oeis.org/stripped.gz"
NAMES_URL = "https://oeis.org/names.gz"


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sequences (
            a_num TEXT PRIMARY KEY,
            name TEXT,
            offset INTEGER,
            keywords TEXT,
            terms_main TEXT,
            bfile_terms TEXT,
            formula_raw TEXT,
            recurrence_signature TEXT,
            created TEXT,
            modified TEXT,
            internal_raw TEXT,
            fetched_json INTEGER DEFAULT 0,
            fetched_text INTEGER DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_sequences_created ON sequences(created);
        """
    )
    conn.commit()


def _client(user_agent: str) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent},
        timeout=120.0,
        follow_redirects=True,
    )


def fetch_bulk(conn: sqlite3.Connection, cache_dir: Path, user_agent: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with _client(user_agent) as client:
        for url, kind in [(STRIPPED_URL, "stripped"), (NAMES_URL, "names")]:
            path = cache_dir / Path(url).name
            if not path.exists():
                print(f"downloading {url} ...")
                resp = client.get(url)
                resp.raise_for_status()
                path.write_bytes(resp.content)
            if kind == "stripped":
                _load_stripped(conn, path)
            else:
                _load_names(conn, path)
    conn.commit()


def _load_stripped(conn: sqlite3.Connection, path: Path) -> None:
    count = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in tqdm(f, desc="stripped.gz"):
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            a_raw, terms_str = parts[0], parts[1]
            a_num = a_raw if a_raw.startswith("A") else f"A{a_raw}"
            terms = [t.strip() for t in terms_str.split(",") if t.strip()]
            conn.execute(
                """
                INSERT INTO sequences (a_num, terms_main)
                VALUES (?, ?)
                ON CONFLICT(a_num) DO UPDATE SET terms_main=excluded.terms_main
                """,
                (a_num, json.dumps(terms)),
            )
            count += 1
    print(f"loaded {count} stripped entries")


def _load_names(conn: sqlite3.Connection, path: Path) -> None:
    count = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in tqdm(f, desc="names.gz"):
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                continue
            a_raw, name = parts[0], parts[1]
            a_num = a_raw if a_raw.startswith("A") else f"A{a_raw}"
            conn.execute(
                """
                INSERT INTO sequences (a_num, name) VALUES (?, ?)
                ON CONFLICT(a_num) DO UPDATE SET name=excluded.name
                """,
                (a_num, name),
            )
            count += 1
    print(f"loaded {count} names")


def fetch_candidates(
    conn: sqlite3.Connection,
    candidates: dict[str, list[int]],
    user_agent: str,
    throttle: float,
) -> None:
    pending: list[str] = []
    for a in candidates:
        row = conn.execute(
            "SELECT fetched_json FROM sequences WHERE a_num=?",
            (a,),
        ).fetchone()
        if row is None or row[0] == 0:
            pending.append(a)
    if not pending:
        pending = list(candidates.keys())

    with _client(user_agent) as client:
        for a_num in tqdm(pending, desc="fetch candidates"):
            time.sleep(throttle)
            _fetch_json(conn, client, a_num)
            time.sleep(throttle)
            _fetch_text(conn, client, a_num)
            sig = candidates.get(a_num)
            if sig:
                conn.execute(
                    "UPDATE sequences SET recurrence_signature=? WHERE a_num=?",
                    (json.dumps(sig), a_num),
                )
            conn.commit()


def _fetch_json(conn: sqlite3.Connection, client: httpx.Client, a_num: str) -> None:
    num = a_num.lstrip("A")
    url = f"https://oeis.org/search?q=id:A{num}&fmt=json"
    try:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        print(f"warn json {a_num}: {e}")
        return

    results = data.get("results", [])
    if not results:
        return
    entry = results[0]
    created = entry.get("created") or entry.get("date")
    modified = entry.get("time") or entry.get("modified")
    offset = _parse_offset(entry)
    keywords = entry.get("keyword") or entry.get("keywords") or ""
    if isinstance(keywords, list):
        keywords = ", ".join(keywords)
    formula_raw = entry.get("formula") or entry.get("f") or []
    if isinstance(formula_raw, str):
        formula_raw = [formula_raw]
    xref = entry.get("xref") or entry.get("h") or []
    if isinstance(xref, str):
        xref = [xref]
    internal_lines = _json_entry_to_internal(entry)
    sig = parse_signature_from_entry(internal_lines, xref)

    conn.execute(
        """
        INSERT INTO sequences (
            a_num, offset, keywords, formula_raw, recurrence_signature,
            created, modified, internal_raw, fetched_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
        ON CONFLICT(a_num) DO UPDATE SET
            offset=COALESCE(excluded.offset, sequences.offset),
            keywords=COALESCE(excluded.keywords, sequences.keywords),
            formula_raw=COALESCE(excluded.formula_raw, sequences.formula_raw),
            recurrence_signature=COALESCE(excluded.recurrence_signature, sequences.recurrence_signature),
            created=COALESCE(excluded.created, sequences.created),
            modified=COALESCE(excluded.modified, sequences.modified),
            internal_raw=COALESCE(excluded.internal_raw, sequences.internal_raw),
            fetched_json=1
        """,
        (
            a_num,
            offset,
            keywords,
            json.dumps(formula_raw),
            json.dumps(sig) if sig else None,
            created,
            modified,
            "\n".join(internal_lines),
        ),
    )


def _fetch_text(conn: sqlite3.Connection, client: httpx.Client, a_num: str) -> None:
    num = a_num.lstrip("A")
    url = f"https://oeis.org/search?q=id:A{num}&fmt=text"
    try:
        resp = client.get(url)
        resp.raise_for_status()
        text = resp.text
    except httpx.HTTPError as e:
        print(f"warn text {a_num}: {e}")
        return

    lines = text.splitlines()
    sig = parse_signature_from_entry(lines)
    offset = _parse_offset_from_text(lines)
    conn.execute(
        """
        UPDATE sequences SET
            internal_raw=COALESCE(?, internal_raw),
            recurrence_signature=COALESCE(?, recurrence_signature),
            offset=COALESCE(?, offset),
            fetched_text=1
        WHERE a_num=?
        """,
        (
            text,
            json.dumps(sig) if sig else None,
            offset,
            a_num,
        ),
    )


def _parse_offset(entry: dict[str, Any]) -> int | None:
    o = entry.get("offset") or entry.get("o")
    if o is None:
        return None
    if isinstance(o, list) and o:
        return int(o[0])
    if isinstance(o, str):
        return int(o.split(",")[0].strip())
    return int(o)


def _parse_offset_from_text(lines: list[str]) -> int | None:
    for line in lines:
        if line.startswith("%O"):
            rest = line[2:].strip()
            return int(rest.split(",")[0].strip())
    return None


def _json_entry_to_internal(entry: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    if entry.get("name") or entry.get("n"):
        lines.append(f"%N {entry.get('name') or entry.get('n')}")
    if entry.get("offset") or entry.get("o"):
        o = entry.get("offset") or entry.get("o")
        lines.append(f"%O {o}")
    for f in entry.get("formula") or entry.get("f") or []:
        lines.append(f"%F {f}")
    for h in entry.get("xref") or entry.get("h") or []:
        lines.append(f"%H {h}")
    return lines


def fetch_bfile(
    conn: sqlite3.Connection,
    a_num: str,
    user_agent: str,
    cache_dir: Path,
) -> list[str] | None:
    row = conn.execute(
        "SELECT bfile_terms FROM sequences WHERE a_num=?", (a_num,)
    ).fetchone()
    if row and row["bfile_terms"]:
        return json.loads(row["bfile_terms"])

    num = a_num.lstrip("A")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "bfiles" / f"b{num}.txt"
    url = f"https://oeis.org/A{num}/b{num}.txt"

    if cache_path.exists():
        terms = _parse_bfile(cache_path.read_text())
    else:
        with _client(user_agent) as client:
            try:
                resp = client.get(url)
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(resp.text)
                terms = _parse_bfile(resp.text)
            except httpx.HTTPError:
                return None

    conn.execute(
        "UPDATE sequences SET bfile_terms=? WHERE a_num=?",
        (json.dumps(terms), a_num),
    )
    conn.commit()
    return terms


def _parse_bfile(text: str) -> list[str]:
    terms: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if " " in line:
            _, val = line.split(None, 1)
            terms.append(val.strip())
        else:
            terms.append(line)
    return terms


def get_sequence(conn: sqlite3.Connection, a_num: str) -> dict | None:
    row = conn.execute("SELECT * FROM sequences WHERE a_num=?", (a_num,)).fetchone()
    if not row:
        return None
    d = dict(row)
    for key in ("terms_main", "bfile_terms", "formula_raw", "recurrence_signature"):
        if d.get(key):
            d[key] = json.loads(d[key])
    return d


def iter_candidates_with_signature(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        """
        SELECT * FROM sequences
        WHERE recurrence_signature IS NOT NULL
          AND terms_main IS NOT NULL
        """
    ).fetchall()
    out = []
    for row in rows:
        d = dict(row)
        d["recurrence_signature"] = json.loads(d["recurrence_signature"])
        d["terms_main"] = json.loads(d["terms_main"])
        if d.get("bfile_terms"):
            d["bfile_terms"] = json.loads(d["bfile_terms"])
        out.append(d)
    return out


def stats(conn: sqlite3.Connection) -> None:
    total = conn.execute("SELECT COUNT(*) FROM sequences").fetchone()[0]
    with_terms = conn.execute(
        "SELECT COUNT(*) FROM sequences WHERE terms_main IS NOT NULL"
    ).fetchone()[0]
    with_sig = conn.execute(
        "SELECT COUNT(*) FROM sequences WHERE recurrence_signature IS NOT NULL"
    ).fetchone()[0]
    with_json = conn.execute(
        "SELECT COUNT(*) FROM sequences WHERE fetched_json=1"
    ).fetchone()[0]
    with_created = conn.execute(
        "SELECT COUNT(*) FROM sequences WHERE created IS NOT NULL"
    ).fetchone()[0]
    print(f"total sequences: {total}")
    print(f"with terms_main: {with_terms}")
    print(f"with recurrence_signature: {with_sig}")
    print(f"fetched json: {with_json}")
    print(f"with created date: {with_created}")


def main() -> None:
    cfg = load_config()
    mirror_cfg = cfg.get("mirror", {})
    db_path = Path(mirror_cfg.get("db_path", "./storage/mirror/oeis.db"))
    cache_dir = Path(mirror_cfg.get("cache_dir", "./storage/cache"))
    candidates_path = cache_dir / "rec_index" / "candidates.txt"
    user_agent = mirror_cfg.get("user_agent", "oeis-discover-research/0.1")
    throttle = float(mirror_cfg.get("throttle_seconds", 1.0))

    ap = argparse.ArgumentParser(description="OEIS mirror")
    ap.add_argument(
        "command",
        choices=["fetch-bulk", "fetch-candidates", "fetch-bfile", "stats"],
    )
    ap.add_argument("--a-num", dest="a_num", default=None)
    args = ap.parse_args()

    conn = connect(db_path)

    if args.command == "fetch-bulk":
        fetch_bulk(conn, cache_dir, user_agent)
    elif args.command == "fetch-candidates":
        candidates = load_candidates(candidates_path)
        if not candidates:
            print(f"no candidates at {candidates_path}; run rec_index crawl first")
            return
        fetch_candidates(conn, candidates, user_agent, throttle)
    elif args.command == "fetch-bfile":
        if not args.a_num:
            ap.error("--a-num required")
        terms = fetch_bfile(conn, args.a_num.upper(), user_agent, cache_dir)
        print(f"b-file terms: {len(terms) if terms else 0}")
    elif args.command == "stats":
        stats(conn)

    conn.close()


if __name__ == "__main__":
    main()
