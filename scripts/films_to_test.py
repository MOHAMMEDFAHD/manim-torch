"""Print the gallery tests a CI run needs, as one line of paths.

On a pull request, or a push to main, that only adds or changes films,
only those films are rendered and checked. Anything shared, such as the
library, the Film base class or the test setup, means every film is tested.
The weekly run and manual runs always test every film.

python scripts/films_to_test.py EVENT BASE_SHA
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALL = "tests/gallery"
# Events that test only what changed.
SELECTIVE = ("pull_request", "push")
# Quick checks over every film's numbers, kept in every run.
ALWAYS = ["tests/gallery/test_traces.py", "tests/gallery/test_film.py"]
# A change to any of these can change every film.
SHARED = (
    "src/",
    "gallery/_film.py",
    "tests/conftest.py",
    "tests/gallery/conftest.py",
    "tests/gallery/test_film.py",
    "pyproject.toml",
)
FILM = re.compile(r"^(?:gallery/|tests/gallery/test_)([a-z]\d\d_\w+)\.py$")


def pick(event: str, changed: Iterable[str] | None, tests: Iterable[str]) -> list[str]:
    """The test paths to run, given the event and the changed files.

    Args:
        event: The GitHub event name, such as ``pull_request`` or ``push``.
        changed: Paths changed by the pull request or push, relative to the
            repository. ``None`` means they are not known, and every film is
            tested.
        tests: The gallery test files that exist, relative to the repository.

    Example:
        >>> tests = ["tests/gallery/test_l09_solve.py"]
        >>> pick("pull_request", ["gallery/l09_solve.py"], tests)[-1]
        'tests/gallery/test_l09_solve.py'

        >>> pick("schedule", [], [])
        ['tests/gallery']
    """
    if event not in SELECTIVE or changed is None:
        return [ALL]
    changed = list(changed)
    if any(path.startswith(SHARED) for path in changed):
        return [ALL]
    existing = set(tests)
    chosen = list(ALWAYS)
    for path in changed:
        match = FILM.match(path)
        test = f"tests/gallery/test_{match.group(1)}.py" if match else ""
        if test in existing and test not in chosen:
            chosen.append(test)
    return chosen


def changed_since(base: str) -> list[str] | None:
    """Files changed between base and HEAD, from git.

    ``None`` if git can't tell: no base (a new branch pushes forty zeros), or
    a base that isn't in the clone.
    """
    if not base or set(base) == {"0"}:
        return None
    out = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if out.returncode != 0:
        return None
    return [line for line in out.stdout.splitlines() if line]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python scripts/films_to_test.py EVENT BASE_SHA")
    event, base = sys.argv[1], sys.argv[2]
    changed = changed_since(base) if event in SELECTIVE else None
    tests = [p.relative_to(ROOT).as_posix() for p in (ROOT / "tests/gallery").glob("test_*.py")]
    print(" ".join(pick(event, changed, tests)))
