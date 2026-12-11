import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import release_notes  # noqa: E402

import manim_torch  # noqa: E402


def test_changelog_citation_and_version_agree():
    version = manim_torch.__version__
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{version}] - " in changelog
    assert (
        f"[{version}]: https://github.com/MOHAMMEDFAHD/manim-torch/releases/tag/v{version}"
        in changelog
    )
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'version: "{version}"' in citation
    released = re.search(r"## \[" + re.escape(version) + r"\] - (\d{4}-\d{2}-\d{2})", changelog)
    assert released is not None
    assert f'date-released: "{released.group(1)}"' in citation


def test_release_notes_are_the_versions_section():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    notes = release_notes.notes(manim_torch.__version__, text)
    first_line = text.split(f"## [{manim_torch.__version__}] - ")[1].split("\n\n")[1].split("\n")[0]
    assert notes.startswith(first_line)
    assert "## [" not in notes
    assert "releases/tag" not in notes


def test_release_notes_for_a_missing_version():
    with pytest.raises(SystemExit, match=r"no section for 9\.9\.9"):
        release_notes.notes("9.9.9", "## [Unreleased]\n\n## [0.1.0] - 2026-12-07\n\nText\n")
    with pytest.raises(SystemExit, match="no section"):
        release_notes.notes("0.2.0", "## [0.2.0] - 2027-01-01\n\n## [0.1.0] - 2026-12-07\n")
