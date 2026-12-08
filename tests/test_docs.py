"""The README and the docs gallery match the code."""

import json
import re
import sys
from pathlib import Path

from manim import tempconfig
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gallery"))

from _films import FILMS  # noqa: E402

COLAB = (
    "https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/{}.ipynb"
)


def test_the_readme_example_renders():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (code,) = re.findall(r"```python\n(.*?)```", readme, flags=re.S)
    assert len(code.strip().splitlines()) <= 16
    namespace: dict = {}
    exec(code, namespace)
    with tempconfig({"dry_run": True, "quality": "low_quality", "verbosity": "ERROR"}):
        scene = namespace["TransposeIsAView"]()
        scene.render()
    assert len(scene.mobjects) == 4


def test_the_readme_works_on_pypi():
    # PyPI shows the README without the repository, so links and images must
    # be full URLs, and every image must exist in the repository.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)]+)\)", readme)
    assert targets
    assert all(t.startswith("https://") for t in targets), [
        t for t in targets if not t.startswith("https://")
    ]
    raw = "https://raw.githubusercontent.com/MOHAMMEDFAHD/manim-torch/main/"
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme)
    links += re.findall(r'<img src="([^"]+)"', readme)
    images = [t for t in links if t.startswith(raw)]
    assert any(t.endswith("logo-readme.png") for t in images)
    assert images
    for url in images:
        assert (ROOT / url.removeprefix(raw)).exists(), url


def test_the_logo_files_are_there_and_see_through():
    conf = (ROOT / "docs" / "conf.py").read_text(encoding="utf-8")
    static = ROOT / "docs" / "_static"
    for name in ("logo-light.png", "logo-dark.png", "favicon.png", "icon.png"):
        if name != "icon.png":
            assert name in conf, name
        with Image.open(static / name) as im:
            assert im.mode == "RGBA", name
            assert im.getpixel((0, 0))[3] == 0, name  # the corner is transparent
    with Image.open(static / "favicon.png") as im:
        assert im.size == (64, 64)


def test_every_film_has_a_gallery_entry_with_previews():
    gallery = (ROOT / "docs" / "gallery.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for entry in FILMS:
        film_id = entry.film_id
        assert f"_static/gallery/{film_id}.gif" in gallery, film_id
        assert f"scene `{entry.scene}`" in gallery, film_id
        assert COLAB.format(film_id) in gallery, film_id
        assert COLAB.format(film_id) in readme, film_id
        for suffix in (".gif", ".png"):
            with Image.open(ROOT / "docs" / "_static" / "gallery" / f"{film_id}{suffix}") as im:
                assert im.width in (480, 960)


def test_every_notebook_links_to_itself_on_colab():
    for entry in FILMS:
        nb = json.loads((ROOT / "notebooks" / f"{entry.film_id}.ipynb").read_text("utf-8"))
        first = "".join(nb["cells"][0]["source"])
        assert COLAB.format(entry.film_id) in first, entry.film_id
        assert all(not cell.get("outputs") for cell in nb["cells"]), "keep outputs cleared"
