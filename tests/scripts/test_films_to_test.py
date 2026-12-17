import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from films_to_test import ALL, ALWAYS, pick  # noqa: E402

TESTS = [
    "tests/gallery/test_l09_solve.py",
    "tests/gallery/test_l07_condition.py",
    "tests/gallery/test_traces.py",
    "tests/gallery/test_film.py",
]


def test_a_new_film_tests_only_itself():
    changed = [
        "gallery/l09_solve.py",
        "gallery/_films.py",
        "tests/gallery/test_l09_solve.py",
        "notebooks/l09_solve.ipynb",
        "docs/gallery.md",
        "CHANGELOG.md",
    ]
    assert pick("pull_request", changed, TESTS) == [*ALWAYS, "tests/gallery/test_l09_solve.py"]


def test_two_films_test_both():
    changed = ["gallery/l09_solve.py", "tests/gallery/test_l07_condition.py"]
    assert pick("pull_request", changed, TESTS) == [
        *ALWAYS,
        "tests/gallery/test_l09_solve.py",
        "tests/gallery/test_l07_condition.py",
    ]


def test_shared_changes_test_every_film():
    for path in (
        "src/manim_torch/theme.py",
        "gallery/_film.py",
        "pyproject.toml",
        "tests/conftest.py",
    ):
        assert pick("pull_request", [path, "gallery/l09_solve.py"], TESTS) == [ALL]


def test_docs_only_still_runs_the_quick_checks():
    assert pick("pull_request", ["README.md"], TESTS) == ALWAYS


def test_a_push_to_main_tests_only_what_it_changed():
    assert pick("push", ["gallery/l09_solve.py"], TESTS) == [
        *ALWAYS,
        "tests/gallery/test_l09_solve.py",
    ]
    assert pick("push", ["src/manim_torch/theme.py"], TESTS) == [ALL]


def test_weekly_and_manual_runs_test_every_film():
    assert pick("schedule", [], TESTS) == [ALL]
    assert pick("workflow_dispatch", [], TESTS) == [ALL]


def test_unknown_changes_test_every_film():
    assert pick("push", None, TESTS) == [ALL]


def run_script(*args):
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts/films_to_test.py"), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.strip()


def test_the_script_runs_from_the_command_line():
    assert run_script("schedule", "") == ALL
    # A brand-new branch has no "before": git pushes forty zeros.
    assert run_script("push", "0" * 40) == ALL
    # A base git doesn't know.
    assert run_script("push", "f" * 40) == ALL
    # HEAD against itself: nothing changed, only the quick checks.
    assert run_script("push", "HEAD") == " ".join(ALWAYS)
