# manim-torch

Animations of what PyTorch does inside, made with
[Manim Community](https://www.manim.community/).

How does a tensor sit in memory? Why does `t.T` cost nothing? What does
broadcasting actually stretch? Where do gradients go on the way back?
manim-torch draws these things, and every number you see on screen comes
from PyTorch itself when the scene renders.

> **Status:** in development, not released yet. Five of the six films
> render, each with a Colab notebook: T.04, T.08, D.08, L.03 and L.13.
> D.10 comes next.

## What it will show first

The first release, 0.1.0, comes with six short films:

| ID | Topic |
| --- | --- |
| T.04 | Strides and memory layout |
| T.08 | Broadcasting |
| L.03 | A matrix as a linear map |
| L.13 | Eigenvalues and eigenvectors |
| D.08 | Reverse-mode differentiation |
| D.10 | Backpropagation through a small network |

## Three rules the code keeps

1. Numbers come from PyTorch. The only change on the way to the screen is
   rounding, done in one place: `manim_torch.core.format.fmt`.
2. The maths lives in `manim_torch.core`, which never imports Manim. The
   drawing code only turns its results into shapes.
3. If the library can't draw something correctly, it says so with a clear
   `ValueError` instead of drawing something wrong.

## Install

Not on PyPI yet. Once 0.1.0 is out:

```bash
pip install manim-torch
```

## Work on it

You need Python 3.11 to 3.13 and the system libraries Manim uses (Cairo,
Pango and FFmpeg; see the
[Manim installation guide](https://docs.manim.community/en/stable/installation.html)).

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest
```

`manim plugins --list` should now show `manim_torch`. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the full set of checks.

## Roadmap

| Step | What it adds |
| --- | --- |
| M0 | Project setup and CI |
| M1 | The tensor core: layout, storage, broadcasting, reductions |
| M2 | Tensor drawings, and the T.04 and T.08 films |
| M3 | Autograd, and the D.08 film |
| M4 | Linear maps and a small network: L.03, L.13, D.10 |
| M5 | Code panels, trace files and documentation |
| M6 | Release 0.1.0 |

Why things are built the way they are: [docs/decisions.md](docs/decisions.md).

## Licence

MIT. See [LICENSE](LICENSE).
