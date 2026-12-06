"""Make the small previews the docs gallery and the README show.

For each film in a folder made by ``build_web.py`` this writes, into
``docs/_static/gallery/``:

- ``<film_id>.gif``: a few seconds leading up to the film's poster moment,
  small and looping
- ``<film_id>.png``: the poster, scaled down

Run ``build_web.py`` first (720p is plenty), then this, from the repository root:

    python scripts/build_web.py --quality m --out /tmp/web
    python scripts/build_previews.py --web /tmp/web
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import av
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 480
FPS = 6
SECONDS = 12.0


def gif_frames(video: Path, end: float, seconds: float, fps: int, width: int) -> list[Image.Image]:
    """Frames from ``end - seconds`` to ``end``, ``fps`` per second, ``width`` pixels wide."""
    start = max(0.0, end - seconds)
    wanted = [start + k / fps for k in range(int((end - start) * fps) + 1)]
    frames: list[Image.Image] = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        container.seek(int(start / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time is None or frame.time + 1e-6 < wanted[len(frames)]:
                continue
            image = frame.to_image()
            height = round(image.height * width / image.width)
            frames.append(image.resize((width, height), Image.Resampling.LANCZOS))
            if len(frames) == len(wanted):
                break
    if not frames:
        raise SystemExit(f"{video}: no frames between {start:.2f}s and {end:.2f}s")
    return frames


def write_gif(frames: list[Image.Image], path: Path, fps: int) -> None:
    """Save frames as a looping GIF with one shared palette, which keeps it small."""
    palette = frames[-1].convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
    paletted = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    paletted[0].save(
        path,
        save_all=True,
        append_images=paletted[1:],
        duration=round(1000 / fps),
        loop=0,
        optimize=True,
    )


def build(web: Path, out: Path, seconds: float = SECONDS) -> list[dict[str, Any]]:
    """Write a GIF and a poster for every film listed in ``web/index.json``."""
    index_path = web / "index.json"
    if not index_path.exists():
        raise SystemExit(f"{index_path} not found; run scripts/build_web.py first")
    films = json.loads(index_path.read_text(encoding="utf-8"))["films"]
    out.mkdir(parents=True, exist_ok=True)
    made = []
    for film in films:
        if "video" not in film["files"]:
            raise SystemExit(f"{film['film_id']} has no video; build it without --trace-only")
        folder = web / film["film_id"]
        frames = gif_frames(folder / "video.mp4", film["poster_time"], seconds, FPS, WIDTH)
        gif = out / f"{film['film_id']}.gif"
        write_gif(frames, gif, FPS)
        with Image.open(folder / "poster.png") as poster:
            height = round(poster.height * 2 * WIDTH / poster.width)
            png = out / f"{film['film_id']}.png"
            poster.convert("RGB").resize((2 * WIDTH, height), Image.Resampling.LANCZOS).save(
                png, optimize=True
            )
        made.append({"film_id": film["film_id"], "gif": gif, "png": png, "frames": len(frames)})
        print(
            f"{film['film_id']}: {len(frames)} frames, {gif.stat().st_size // 1024} KB", flush=True
        )
    return made


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    """Parse the command line and build."""
    parser = argparse.ArgumentParser(description="Make the docs gallery previews.")
    parser.add_argument("--web", type=Path, default=ROOT / "web", help="a build_web.py folder")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "docs" / "_static" / "gallery", help="where to write"
    )
    parser.add_argument("--seconds", type=float, default=SECONDS, help="GIF length (12)")
    args = parser.parse_args(argv)
    return build(args.web, args.out, args.seconds)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
