"""The contributor guide, the issue forms and the notebooks' setup cells."""

import json
import re
import sys
from pathlib import Path

import yaml
from manim import tempconfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gallery"))


def test_the_example_film_in_the_guide_renders():
    guide = (ROOT / "docs" / "adding_a_film.md").read_text(encoding="utf-8")
    (code,) = re.findall(r"```python\n(.*?)```", guide, flags=re.S)
    namespace: dict = {}
    exec(code, namespace)
    n = namespace["x00_numbers"]()
    assert n["shape"] == (2, 3) and n["stride"] == (3, 1) and n["numel"] == 6
    with tempconfig({"dry_run": True, "quality": "low_quality", "verbosity": "ERROR"}):
        film = namespace["ExampleFilm"]()
        film.render()
    words = " ".join(w for _, w in film.captions)
    assert "6 numbers in a grid of shape (2, 3)." in words
    assert "(3, 1)" in words
    assert film.poster is not None


def test_issue_forms_are_valid():
    forms = sorted((ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
    names = {f.stem for f in forms}
    assert {"bug_report", "film_request", "feature_request", "config"} <= names
    for form in forms:
        data = yaml.safe_load(form.read_text(encoding="utf-8"))
        if form.stem == "config":
            assert data["blank_issues_enabled"] is False
            assert all(link["url"].startswith("https://") for link in data["contact_links"])
            continue
        assert data["name"] and data["description"] and data["body"]
        ids = [item["id"] for item in data["body"] if "id" in item]
        assert len(ids) == len(set(ids)), form.name
        assert any(item.get("validations", {}).get("required") for item in data["body"])


def test_contributing_names_every_label_the_forms_use():
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for form in (ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"):
        for label in yaml.safe_load(form.read_text(encoding="utf-8")).get("labels", []):
            assert f"`{label}`" in contributing, label


def test_every_notebook_hides_the_pydub_warnings_before_anything_else():
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        first_code = next(c for c in cells if c["cell_type"] == "code")
        assert "warnings.filterwarnings" in "".join(first_code["source"]), path.name
