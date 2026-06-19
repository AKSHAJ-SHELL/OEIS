"""Bootstrap Tier-A candidate A-numbers from OEIS /index/Rec."""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import httpx
from tqdm import tqdm

from data.config_loader import load_config, repo_root

REC_INDEX_URL = "https://oeis.org/index/Rec"
A_NUM_RE = re.compile(r"A(\d{6})", re.IGNORECASE)
SIGNATURE_RE = re.compile(
    r"signature\s*\(([0-9,\s\-]+)\)",
    re.IGNORECASE,
)


def _client(user_agent: str) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": user_agent},
        timeout=60.0,
        follow_redirects=True,
    )


def fetch_rec_pages(user_agent: str, throttle: float) -> dict[str, list[int]]:
    """Return {a_num: signature} for entries found on Rec index pages."""
    candidates: dict[str, list[int]] = {}
    with _client(user_agent) as client:
        pages = [REC_INDEX_URL]
        for order in range(2, 25):
            pages.append(f"{REC_INDEX_URL}#order_{order:02d}")

        seen_pages: set[str] = set()
        for url in pages:
            if url in seen_pages:
                continue
            seen_pages.add(url)
            time.sleep(throttle)
            try:
                resp = client.get(url)
                resp.raise_for_status()
            except httpx.HTTPError as e:
                print(f"warn: failed {url}: {e}")
                continue
            text = resp.text
            for m in A_NUM_RE.finditer(text):
                a_num = f"A{m.group(1)}"
                sig = _extract_signature_near(text, m.start())
                if sig and a_num not in candidates:
                    candidates[a_num] = sig
    return candidates


def _extract_signature_near(text: str, pos: int) -> list[int] | None:
    window = text[max(0, pos - 200) : pos + 400]
    m = SIGNATURE_RE.search(window)
    if not m:
        return None
    return parse_signature_string(m.group(1))


def parse_signature_string(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [int(p) for p in parts]


def crawl(output: Path, user_agent: str, throttle: float) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    candidates = fetch_rec_pages(user_agent, throttle)
    lines = [f"{a}\t{','.join(map(str, sig))}" for a, sig in sorted(candidates.items())]
    output.write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"wrote {len(lines)} candidates to {output}")
    return output


def load_candidates(path: Path) -> dict[str, list[int]]:
    if not path.exists():
        return {}
    out: dict[str, list[int]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        a_num = parts[0].strip().upper()
        if not a_num.startswith("A"):
            a_num = f"A{a_num}"
        sig = parse_signature_string(parts[1]) if len(parts) > 1 else []
        out[a_num] = sig
    return out


def main() -> None:
    cfg = load_config()
    mirror_cfg = cfg.get("mirror", {})
    cache_dir = Path(mirror_cfg.get("cache_dir", "./storage/cache"))
    default_out = cache_dir / "rec_index" / "candidates.txt"

    ap = argparse.ArgumentParser(description="OEIS /index/Rec bootstrap")
    ap.add_argument("command", choices=["crawl", "stats"])
    ap.add_argument("--output", type=Path, default=default_out)
    args = ap.parse_args()

    if args.command == "crawl":
        crawl(
            args.output,
            mirror_cfg.get("user_agent", "oeis-discover-research/0.1"),
            float(mirror_cfg.get("throttle_seconds", 1.0)),
        )
    elif args.command == "stats":
        c = load_candidates(args.output)
        print(f"candidates: {len(c)}")
        if c:
            orders = sorted(len(v) for v in c.values())
            print(f"signature orders: min={orders[0]} max={orders[-1]}")


if __name__ == "__main__":
    main()
