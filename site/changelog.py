"""Read release facts from CHANGELOG.md, so the website never needs editing by hand.

- releases():      [(version, date)] newest first; "Unreleased" has date None
- film release:    {film_id: version}, the oldest section that names the film
                   (a film first released in 0.1.0 and rebuilt in 0.2.0 stays 0.1.0)
- order:           film ids newest release first, in the order each section lists them
"""
from __future__ import annotations

import re
from pathlib import Path

FILM_ID = re.compile(r"\b(NN|[A-Z])\.(\d{2})\b")
HEAD = re.compile(r"^## \[([^\]]+)\](?:\s*-\s*(\d{4}-\d{2}-\d{2}))?", re.M)


def _sections(text: str):
    heads = list(HEAD.finditer(text))
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        yield h.group(1), h.group(2), text[h.end():end]


def parse(path: Path):
    text = path.read_text(encoding="utf-8")
    releases, film_release, seen = [], {}, {}
    for version, date, body in _sections(text):  # newest section first
        releases.append((version, date))
        ids = []
        for m in FILM_ID.finditer(body):
            fid = f"{m.group(1)}.{m.group(2)}"
            if fid not in ids:
                ids.append(fid)
        seen[version] = ids
        for fid in ids:
            film_release[fid] = version  # older sections overwrite: the oldest mention wins
    order = [fid for version, _ in releases for fid in seen[version] if film_release[fid] == version]
    return releases, film_release, order


def latest_release(path: Path):
    """The newest released version and its date, skipping Unreleased."""
    for version, date in parse(path)[0]:
        if version.lower() != "unreleased":
            return version, date
    return "0.0.0", None
