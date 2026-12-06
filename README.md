# manim-torch

A [Manim Community](https://www.manim.community/) plugin that animates what happens
inside PyTorch: tensor memory and views, broadcasting, reductions, linear maps and
autograd. Every number on screen is computed by PyTorch when the scene renders.

> **Status: in development (milestone M0, scaffold).** Nothing is released yet.
> The first release, 0.1.0, will render six pilot films: T.04 strides, T.08
> broadcasting, L.03 matrix as a linear map, L.13 eigenvectors, D.08 reverse mode
> and D.10 backpropagation through a small MLP.

## Design rules

1. Every number on screen comes from PyTorch at render time; the only change allowed
   is display rounding by one function, `manim_torch.core.format.fmt`.
2. All computation lives in `manim_torch.core`, which never imports Manim. Drawing
   code only turns its results into shapes.
3. Unsupported input raises a clear `ValueError` instead of drawing something
   misleading.

## Install

Not on PyPI yet. The first release, 0.1.0, will be installable with
`pip install manim-torch`.

## Develop

Requirements: Python 3.11–3.13, the system libraries Manim needs (Cairo, Pango,
FFmpeg; see the [Manim installation guide](https://docs.manim.community/en/stable/installation.html)).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
ruff check . && ruff format --check .
mypy
pytest
```

To check that Manim sees the plugin: `manim plugins --list` should list `manim_torch`.

## Roadmap

| Milestone | Content |
| --- | --- |
| M0 | Scaffold: packaging, CI, lint, type check |
| M1 | Pure tensor core: layout, storage, broadcast, reduce, format |
| M2 | Tensor mobjects; films and notebooks T.04, T.08 |
| M3 | Autograd recorder and graph; film and notebook D.08 |
| M4 | Linear-map scene and MLP diagram; L.03, L.13, D.10 |
| M5 | Code panels, notebook CI, web trace export, docs |
| M6 | Release 0.1.0 |

Design choices are recorded in [docs/decisions.md](docs/decisions.md).

## Licence

MIT. See [LICENSE](LICENSE).
