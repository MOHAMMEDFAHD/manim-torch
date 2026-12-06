"""manim_torch.core must never import manim (non-negotiable rule 2)."""

import ast
import pathlib
import subprocess
import sys

CORE = pathlib.Path(__file__).resolve().parents[2] / "src" / "manim_torch" / "core"


def test_importing_core_does_not_load_manim() -> None:
    code = (
        "import sys, importlib, pkgutil, manim_torch.core as c\n"
        "for m in pkgutil.walk_packages(c.__path__, c.__name__ + '.'):\n"
        "    importlib.import_module(m.name)\n"
        "bad = sorted(n for n in sys.modules if n == 'manim' or n.startswith('manim.'))\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"core loaded manim modules: {out.stdout.strip()}"


def test_no_core_source_file_mentions_a_manim_import() -> None:
    offenders = []
    for path in CORE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(n == "manim" or n.startswith("manim.") for n in names):
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == []
