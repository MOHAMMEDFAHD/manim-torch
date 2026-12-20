r"""List rendered long-form films in the DeepManim video gallery.

Reads a folder laid out the way ``scripts/build_web.py`` writes it::

    <folder>/t04_strides/video.mp4
    <folder>/t04_strides/captions.vtt

and, for every film in it:

- reads the video's length from the ``.mp4`` file itself (no ffmpeg needed),
- copies its captions to ``site/videos/<id>.vtt``,
- adds or updates its entry in ``site/videos.json``.

The video files themselves are not copied: upload them to the video host
(AWS S3 behind CloudFront) as ``<package>/<id>.mp4``. The id is the folder
name with ``_`` turned into ``-``, the same as the film's page address.

Run it from the repository root::

    python scripts/add_long_videos.py C:/Users/me/Documents/deepmanim-videos \\
        --base-url https://d1234abcd.cloudfront.net/

Existing entries keep their published date, title and summary; only the
length, the address and the captions are refreshed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "site" / "videos.json"
LOCAL = REPO / "site" / "videos"
FILM_DIR = re.compile(r"^([tld])(\d\d)_[a-z0-9_]+$")
CONTAINERS = {b"moov", b"trak", b"mdia"}


def mp4_seconds(path: Path) -> int:
    """Return the length of an .mp4 file in whole seconds, from its ``mvhd`` box."""
    with path.open("rb") as f:
        end = path.stat().st_size

        def walk(start: int, stop: int) -> int | None:
            pos = start
            while pos + 8 <= stop:
                f.seek(pos)
                size, kind = struct.unpack(">I4s", f.read(8))
                head = 8
                if size == 1:
                    size = struct.unpack(">Q", f.read(8))[0]
                    head = 16
                elif size == 0:
                    size = stop - pos
                if size < head:
                    return None
                if kind == b"mvhd":
                    version = f.read(1)[0]
                    f.read(3)
                    if version == 1:
                        f.read(16)
                        scale, length = struct.unpack(">IQ", f.read(12))
                    else:
                        f.read(8)
                        scale, length = struct.unpack(">II", f.read(8))
                    return round(length / scale) if scale else None
                if kind in CONTAINERS:
                    found = walk(pos + head, pos + size)
                    if found:
                        return found
                pos += size
            return None

        seconds = walk(0, end)
    if not seconds:
        raise ValueError(f"could not read the length of {path}")
    return seconds


def main() -> int:
    """Add or update one videos.json entry per rendered film in the folder."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", type=Path, help="folder with one sub-folder per film")
    ap.add_argument("--base-url", help="https address the videos are served from, ending in /")
    ap.add_argument(
        "--package", default="manim-torch", choices=["manim-torch", "ml-manim", "dl-manim"]
    )
    ap.add_argument(
        "--published", default=dt.date.today().isoformat(), help="date for new entries, YYYY-MM-DD"
    )
    args = ap.parse_args()

    if not args.folder.is_dir():
        sys.exit(f"not a folder: {args.folder}")
    data = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    if args.base_url:
        if not re.match(r"^https://\S+/$", args.base_url):
            sys.exit("--base-url must be an https address ending in /")
        data["base_url"] = args.base_url
    if not data.get("base_url"):
        sys.exit("give --base-url the first time, for example https://d1234abcd.cloudfront.net/")

    entries = {v["id"]: v for v in data.get("videos", [])}
    LOCAL.mkdir(parents=True, exist_ok=True)
    added = updated = 0
    for d in sorted(args.folder.iterdir()):
        m = FILM_DIR.match(d.name)
        video = d / "video.mp4"
        if not (d.is_dir() and m and video.is_file()):
            continue
        vid = d.name.replace("_", "-")
        entry = entries.get(vid, {"id": vid, "package": args.package, "published": args.published})
        entry["film"] = f"{m.group(1).upper()}.{m.group(2)}"
        entry["src"] = f"{args.package}/{vid}.mp4"
        entry["duration"] = mp4_seconds(video)
        captions = d / "captions.vtt"
        if captions.is_file():
            shutil.copyfile(captions, LOCAL / f"{vid}.vtt")
            entry["captions"] = f"{vid}.vtt"
        if vid in entries:
            updated += 1
        else:
            added += 1
        entries[vid] = entry
        print(
            f"{vid:24} {entry['film']}  {entry['duration'] // 60}:{entry['duration'] % 60:02d}"
            f"  {'captions' if captions.is_file() else 'no captions'}"
        )

    order = {"t": 0, "l": 1, "d": 2}
    videos = sorted(entries.values(), key=lambda v: (order.get(v["id"][0], 9), v["id"]))
    rest = {k: v for k, v in data.items() if k not in ("base_url", "videos")}
    data = {"base_url": data["base_url"], **rest, "videos": videos}
    MANIFEST.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    where = MANIFEST.relative_to(REPO)
    print(f"\n{added} added, {updated} updated, {len(data['videos'])} videos in {where}")
    print(f"Upload the videos as {data['base_url']}{args.package}/<id>.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
