import sys
from pathlib import Path

import pytest
from PIL import Image, ImageSequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import build_previews
import build_web


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    out = tmp_path_factory.mktemp("web")
    build_web.main(["--out", str(out), "--only", "d08_reverse_mode", "--quality", "l"])
    return out


def test_previews_for_a_built_film(web, tmp_path):
    (made,) = build_previews.main(["--web", str(web), "--out", str(tmp_path), "--seconds", "4"])
    with Image.open(made["gif"]) as gif:
        assert gif.width == build_previews.WIDTH
        assert gif.info["loop"] == 0
        # Pillow merges repeated frames into longer ones, so check the play time.
        total = sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif))
    assert made["frames"] == 4 * build_previews.FPS + 1
    # GIF stores times in hundredths of a second, so allow a little rounding.
    assert total == pytest.approx(made["frames"] * 1000 / build_previews.FPS, rel=0.05)
    with Image.open(made["png"]) as png:
        assert png.width == 2 * build_previews.WIDTH


def test_missing_inputs_are_explained(web, tmp_path):
    with pytest.raises(SystemExit, match=r"run scripts/build_web\.py first"):
        build_previews.main(["--web", str(tmp_path / "nowhere"), "--out", str(tmp_path)])
    traces = tmp_path / "traces"
    build_web.main(["--out", str(traces), "--only", "t04_strides", "--trace-only"])
    with pytest.raises(SystemExit, match="has no video"):
        build_previews.main(["--web", str(traces), "--out", str(tmp_path)])
