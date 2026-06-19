"""Parse linear recurrence signatures from OEIS %H / index lines."""
from __future__ import annotations

import re

SIGNATURE_RE = re.compile(
    r"signature\s*\(([0-9,\s\-]+)\)",
    re.IGNORECASE,
)
REC_INDEX_RE = re.compile(r"/index/Rec", re.IGNORECASE)


def parse_signature_string(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [int(p) for p in parts]


def parse_signature_from_entry(
    lines: list[str],
    xref: list[str] | None = None,
) -> list[int] | None:
    """Extract signature from %H lines or xref list."""
    search_lines = list(lines)
    if xref:
        for h in xref:
            search_lines.append(f"%H {h}" if not str(h).startswith("%") else str(h))

    for line in search_lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue
        if line_stripped.startswith("%H") or REC_INDEX_RE.search(line_stripped):
            m = SIGNATURE_RE.search(line_stripped)
            if m:
                return parse_signature_string(m.group(1))
    return None
