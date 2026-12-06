# Design decisions

Choices the engineering prompt left open, with the reason for each.

## D1. Build backend: hatchling (M0)

Hatchling reads the version from `src/manim_torch/__init__.py`, supports the
`src/` layout and PEP 639 licence metadata without extra plugins.

## D2. Supported versions (M0)

Checked on PyPI on 6 December 2026: PyTorch 2.15.0 is the newest release and
2.14.1 the newest of the previous minor, so CI tests `torch` 2.14.1 and 2.15.0.
Manim Community 0.22.1 is the newest release, so the dependency is
`manim>=0.22,<0.23`. Python 3.11–3.13 is tested.

## D3. CPU-only PyTorch in CI (M0)

CI installs PyTorch from the CPU wheel index. Films and tests need no GPU, and
the CUDA wheels are several gigabytes.

## D4. Package name (M0)

`pip index versions manim-torch` finds no distribution and the PyPI project
page does not exist, so the name looks free. It is not reserved until the first
upload, which waits for approval at M6.

## D5. Smaller CI matrix on pull requests (M0)

The repository is private until M6, and private repositories have a limited
monthly allowance of GitHub Actions minutes. Pull requests therefore test two
pairs, the oldest (Python 3.11, PyTorch 2.14.1) and the newest (Python 3.13,
PyTorch 2.15.0). Pushes to `main` and manual runs test all six pairs, so a
problem with a middle pair is still caught before a release.

## D6. Sphinx with MyST and Furo for documentation (M0)

Manim Community documents itself with Sphinx and ships a directive that renders
scenes into the pages, so manim-torch uses Sphinx too. Pages are written in
Markdown through MyST, and Furo is the theme. CI builds the documentation with
warnings treated as errors. Where it is hosted is decided at M5.

## D7. Coverage gate on the core (M1)

CI fails if `manim_torch.core` falls below 95% branch coverage. The drawing
layers are measured but not gated, because frame tests cover them better
than line counts do.
