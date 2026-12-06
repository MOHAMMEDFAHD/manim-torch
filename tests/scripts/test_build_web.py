import json
import sys
from pathlib import Path

import jsonschema
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import build_web

from manim_torch.core.trace import trace_schema


def test_trace_only_build_writes_every_film(tmp_path):
    index = build_web.main(["--out", str(tmp_path), "--trace-only"])
    assert [f["film_id"] for f in index["films"]] == [e.film_id for e in build_web.FILMS]
    validator = jsonschema.Draft202012Validator(trace_schema())
    for film in index["films"]:
        validator.validate(json.loads((tmp_path / film["film_id"] / "trace.json").read_text()))
        assert not (tmp_path / film["film_id"] / "video.mp4").exists()
    assert json.loads((tmp_path / "index.json").read_text()) == index


def test_a_full_build_of_one_film(tmp_path):
    index = build_web.main(["--out", str(tmp_path), "--only", "d08_reverse_mode", "--quality", "l"])
    (film,) = index["films"]
    folder = tmp_path / "d08_reverse_mode"
    assert film["files"] == {
        "trace": "trace.json",
        "video": "video.mp4",
        "poster": "poster.png",
        "captions": "captions.vtt",
    }
    assert (folder / "video.mp4").stat().st_size > 10_000
    assert (folder / "captions.vtt").read_text().startswith("WEBVTT")
    with Image.open(folder / "poster.png") as poster:
        assert poster.size == (film["width"], film["height"]) == (854, 480)
    assert film["title"].startswith("D.08")
    assert film["poster_from"] == "marked"
    assert 0 < film["poster_time"] < film["duration"]
    assert film["duration"] > 30


def test_unknown_films_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown film id: nope"):
        build_web.main(["--out", str(tmp_path), "--only", "nope", "--trace-only"])
