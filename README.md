# manim-torch

Animations of what PyTorch does inside, made with
[Manim Community](https://www.manim.community/).

How does a tensor sit in memory? Why does `t.T` cost nothing? What does
broadcasting actually stretch? Where do gradients go on the way back?
manim-torch draws these things, and every number you see on screen comes
from PyTorch itself when the scene renders.

![The L.03 film: a matrix moves the plane, and x lands on A @ x](docs/_static/gallery/l03_linear_map.gif)

> **Status:** in development, not released yet. All six films render, each
> with a Colab notebook. The Colab links work once the repository is public.

## The films

| ID | Film | Notebook |
| --- | --- | --- |
| T.04 | [Strides and memory layout](gallery/t04_strides.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t04_strides.ipynb) |
| T.08 | [Broadcasting](gallery/t08_broadcasting.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t08_broadcasting.ipynb) |
| L.03 | [A matrix as a linear map](gallery/l03_linear_map.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l03_linear_map.ipynb) |
| L.13 | [Eigenvalues and eigenvectors](gallery/l13_eigen.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l13_eigen.ipynb) |
| D.08 | [Reverse-mode differentiation](gallery/d08_reverse_mode.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d08_reverse_mode.ipynb) |
| D.10 | [Backpropagation through a small network](gallery/d10_backprop_mlp.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d10_backprop_mlp.ipynb) |

See the [gallery](docs/gallery.md) for what each one shows.

## A short example

```python
import torch
from manim import DOWN, UP, Create, Scene

from manim_torch import MemoryRibbon, ShapeBadge, TensorGrid, ViewLink


class TransposeIsAView(Scene):
    def construct(self):
        x = torch.arange(6).reshape(2, 3)
        grid = TensorGrid(x.T).shift(UP * 1.2)  # the transpose, 3 x 2
        ribbon = MemoryRibbon(x).shift(DOWN * 1.8)  # the memory both share
        badge = ShapeBadge(x.T).to_edge(UP)  # shape, strides, offset
        self.add(grid, ribbon, badge)
        self.play(Create(ViewLink(grid, ribbon)))  # one wire per element
```

Save it as `example.py` and run `manim -ql example.py TransposeIsAView`.
The wires show `x.T` reading the same six numbers in a different order:
nothing is copied.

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

Until then, install it from this repository (you need access while it is
private):

```bash
pip install "manim-torch @ git+https://github.com/MOHAMMEDFAHD/manim-torch"
```

Manim needs a few system libraries (Cairo, Pango and FFmpeg); see the
[Manim installation guide](https://docs.manim.community/en/stable/installation.html).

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

| Step | What it adds | |
| --- | --- | --- |
| M0 | Project setup and CI | done |
| M1 | The tensor core: layout, storage, broadcasting, reductions | done |
| M2 | Tensor drawings, and the T.04 and T.08 films | done |
| M3 | Autograd, and the D.08 film | done |
| M4 | Linear maps and a small network: L.03, L.13, D.10 | done |
| M5 | Code panels, trace files and documentation | done |
| M6 | Release 0.1.0 | next |

Why things are built the way they are: [docs/decisions.md](docs/decisions.md).

## Licence

MIT. See [LICENSE](LICENSE).
