from importlib.metadata import entry_points, version

import manim_torch


def test_version_matches_installed_metadata() -> None:
    assert manim_torch.__version__ == version("manim-torch")


def test_registered_as_a_manim_plugin() -> None:
    names = {ep.name: ep.value for ep in entry_points(group="manim.plugins")}
    assert names.get("manim_torch") == "manim_torch"


def test_supported_versions() -> None:
    import manim
    import torch

    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    assert (major, minor) >= (2, 14)
    assert manim.__version__.startswith("0.22.")


def test_importing_the_package_does_not_load_manim() -> None:
    import subprocess
    import sys

    code = "import sys, manim_torch; print('manim' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
