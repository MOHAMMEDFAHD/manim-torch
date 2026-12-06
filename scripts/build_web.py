"""Build the files the project website needs, one folder per film.

For each film in the gallery this writes ``<out>/<film_id>/``:

- ``video.mp4``: the film, at 1080p unless ``--quality`` says otherwise
- ``poster.png``: the moment the film marks with ``mark_poster()``, or its last frame
- ``captions.vtt``: the subtitles, timed to the video
- ``trace.json``: every value the film shows, as described in docs/trace_schema.md

and ``<out>/index.json``, which lists the films and their files.

Run it from the repository root:

    python scripts/build_web.py                 # all films, 1080p, into web/
    python scripts/build_web.py --quality l     # a quick 480p build
    python scripts/build_web.py --only t04_strides d08_reverse_mode
    python scripts/build_web.py --trace-only    # traces only, no rendering
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gallery"))

from _films import FILMS, FilmEntry  # noqa: E402
from manim_torch.core.trace import write_trace  # noqa: E402

QUALITIES = {"l": "low_quality", "m": "medium_quality", "h": "high_quality"}


def build_trace(entry: FilmEntry, folder: Path) -> dict[str, Any]:
    """Write ``trace.json`` for one film and return it."""
    _, numbers = entry.load()
    return write_trace(folder / "trace.json", entry.film_id, **numbers())


def build_video(entry: FilmEntry, folder: Path, quality: str) -> dict[str, Any]:
    """Render one film, then copy its video, captions and last frame into ``folder``."""
    from manim import tempconfig
    from PIL import Image

    scene, _ = entry.load()
    with (
        tempfile.TemporaryDirectory() as media,
        tempconfig(
            {
                "quality": QUALITIES[quality],
                "media_dir": media,
                "disable_caching": True,
                "verbosity": "WARNING",
                "progress_bar": "none",
            }
        ),
    ):
        film = scene()
        film.render()
        movie = Path(film.renderer.file_writer.movie_file_path)
        shutil.copyfile(movie, folder / "video.mp4")
        shutil.copyfile(movie.with_suffix(".vtt"), folder / "captions.vtt")
        frame = film.poster if film.poster is not None else film.renderer.get_frame()
        Image.fromarray(frame).convert("RGB").save(folder / "poster.png")
        height, width = frame.shape[:2]
        return {
            "title": film.title,
            "width": width,
            "height": height,
            "duration": round(film.renderer.time, 3),
            "poster_from": "marked" if film.poster is not None else "last_frame",
            "poster_time": round(
                film.poster_time if film.poster_time is not None else film.renderer.time, 3
            ),
        }


def build(out: Path, only: list[str] | None, quality: str, trace_only: bool) -> dict[str, Any]:
    """Build the chosen films into ``out`` and write ``out/index.json``."""
    known = {entry.film_id: entry for entry in FILMS}
    unknown = sorted(set(only or []) - set(known))
    if unknown:
        raise SystemExit(f"unknown film id: {', '.join(unknown)}; known: {', '.join(known)}")
    chosen = [known[film_id] for film_id in only] if only else list(FILMS)

    out.mkdir(parents=True, exist_ok=True)
    films = []
    for entry in chosen:
        folder = out / entry.film_id
        folder.mkdir(exist_ok=True)
        print(f"{entry.film_id}: trace", flush=True)
        build_trace(entry, folder)
        record: dict[str, Any] = {"film_id": entry.film_id, "files": {"trace": "trace.json"}}
        if not trace_only:
            print(f"{entry.film_id}: rendering", flush=True)
            record.update(build_video(entry, folder, quality))
            record["files"].update(
                {"video": "video.mp4", "poster": "poster.png", "captions": "captions.vtt"}
            )
        films.append(record)

    index = {"films": films}
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return index


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Parse the command line and build."""
    parser = argparse.ArgumentParser(description="Build web/<film_id>/ for every gallery film.")
    parser.add_argument("--out", type=Path, default=ROOT / "web", help="output folder (web/)")
    parser.add_argument("--only", nargs="+", metavar="FILM_ID", help="build only these films")
    parser.add_argument(
        "--quality", choices=sorted(QUALITIES), default="h", help="l 480p, m 720p, h 1080p (h)"
    )
    parser.add_argument("--trace-only", action="store_true", help="write traces, skip videos")
    args = parser.parse_args(argv)
    return build(args.out, args.only, args.quality, args.trace_only)


if __name__ == "__main__":
    main()
