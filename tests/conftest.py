"""Shared test settings."""

import os

from hypothesis import settings

# PyTorch's first call in a process can take over a second, so Hypothesis's
# per-example deadline would fail tests for warm-up time, not for bugs.
settings.register_profile("default", deadline=None)
# In CI the examples are derived from each test's name instead of drawn at
# random, so a failure there repeats exactly on the next run.
settings.register_profile("ci", deadline=None, derandomize=True, print_blob=True)
settings.load_profile("ci" if os.environ.get("CI") else "default")
