"""Shared test settings."""

import os

import pytest
from hypothesis import settings

# PyTorch's first call in a process can take over a second, so Hypothesis's
# per-example deadline would fail tests for warm-up time, not for bugs.
settings.register_profile("default", deadline=None)
# In CI the examples are derived from each test's name instead of drawn at
# random, so a failure there repeats exactly on the next run.
settings.register_profile("ci", deadline=None, derandomize=True, print_blob=True)
settings.load_profile("ci" if os.environ.get("CI") else "default")


@pytest.fixture(scope="session", autouse=True)
def _own_media_folder(tmp_path_factory):
    """Give each test process its own Manim media folder.

    Manim caches the pictures of Text objects in media/texts. When tests run
    in parallel (pytest -n auto), two processes can write and read the same
    file at once and one of them reads half a file. A folder per process
    avoids that.
    """
    from manim import config

    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker:
        config.media_dir = str(tmp_path_factory.mktemp(f"media-{worker}"))
    yield
