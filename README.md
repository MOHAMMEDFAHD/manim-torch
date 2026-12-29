# manim-torch

<p align="center">
  <img src="https://raw.githubusercontent.com/MOHAMMEDFAHD/manim-torch/main/docs/_static/logo-readme.png" width="320" alt="manim-torch logo">
</p>

Animations of what PyTorch does inside, made with
[Manim Community](https://www.manim.community/).

How does a tensor sit in memory? Why does `t.T` cost nothing? What does
broadcasting actually stretch? Where do gradients go on the way back?
manim-torch draws these things, and every number you see on screen comes
from PyTorch itself when the scene renders.

![The L.03 film: a matrix moves the plane, and x lands on A @ x](https://raw.githubusercontent.com/MOHAMMEDFAHD/manim-torch/main/docs/_static/gallery/l03_linear_map.gif)

> **Status:** 0.4.0. It is alpha software: the drawings
> work and are tested, but their options may still change.

## The films

| ID | Film | Notebook |
| --- | --- | --- |
| T.01 | [Tensor as an n-dimensional array](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t01_tensor.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t01_tensor.ipynb) |
| T.02 | [Creation sequences](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t02_creation.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t02_creation.ipynb) |
| T.03 | [Shape, rank and number of elements](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t03_shape.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t03_shape.ipynb) |
| T.04 | [Strides and memory layout](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t04_strides.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t04_strides.ipynb) |
| T.05 | [Views: reshape, transpose, permute](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t05_views.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t05_views.ipynb) |
| T.06 | [Basic indexing and slicing](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t06_slicing.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t06_slicing.ipynb) |
| T.07 | [Gather, scatter and advanced indexing](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t07_gather.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t07_gather.ipynb) |
| T.08 | [Broadcasting](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t08_broadcasting.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t08_broadcasting.ipynb) |
| T.09 | [Concatenate, stack and split](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t09_cat_stack.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t09_cat_stack.ipynb) |
| T.10 | [Element-wise and special functions](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t10_elementwise.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t10_elementwise.ipynb) |
| T.11 | [Reductions along an axis](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t11_reductions.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t11_reductions.ipynb) |
| T.12 | [Scans (prefix operations)](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t12_scans.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t12_scans.ipynb) |
| T.13 | [Sorting, top-k and quantiles](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t13_sort.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t13_sort.ipynb) |
| T.14 | [Comparison, where and clamp](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t14_where.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t14_where.ipynb) |
| T.15 | [Sliding windows](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t15_unfold.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t15_unfold.ipynb) |
| T.16 | [Histograms, bincount and unique](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t16_histogram.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t16_histogram.ipynb) |
| T.17 | [Type promotion and dtypes](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/t17_dtypes.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/t17_dtypes.ipynb) |
| L.01 | [Dot product, cosine similarity, cross product](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l01_dot_product.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l01_dot_product.ipynb) |
| L.02 | [Outer and Kronecker products](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l02_outer.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l02_outer.ipynb) |
| L.03 | [A matrix as a linear map](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l03_linear_map.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l03_linear_map.ipynb) |
| L.04 | [Matrix multiplication and batching](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l04_matmul.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l04_matmul.ipynb) |
| L.05 | [Einsum and tensor contraction](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l05_einsum.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l05_einsum.ipynb) |
| L.06 | [Vector norms](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l06_vector_norms.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l06_vector_norms.ipynb) |
| L.07 | [Matrix norms and the condition number](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l07_condition.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l07_condition.ipynb) |
| L.08 | [Determinant and log-determinant](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l08_determinant.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l08_determinant.ipynb) |
| L.09 | [Linear systems and the inverse](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l09_solve.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l09_solve.ipynb) |
| L.10 | [LU factorization with partial pivoting](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l10_lu.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l10_lu.ipynb) |
| L.11 | [Cholesky factorization](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l11_cholesky.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l11_cholesky.ipynb) |
| L.12 | [QR factorization](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l12_qr.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l12_qr.ipynb) |
| L.13 | [Eigenvalues and eigenvectors](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l13_eigen.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l13_eigen.ipynb) |
| L.14 | [Power iteration](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l14_power_iteration.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l14_power_iteration.ipynb) |
| L.15 | [Singular value decomposition and rank](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l15_svd.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l15_svd.ipynb) |
| L.16 | [Pseudoinverse and least squares](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l16_pinv.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l16_pinv.ipynb) |
| L.17 | [Matrix exponential and powers](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/l17_matrix_exp.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/l17_matrix_exp.ipynb) |
| D.01 | [The derivative and finite differences](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d01_derivative.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d01_derivative.ipynb) |
| D.02 | [Partial and directional derivatives](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d02_directional.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d02_directional.ipynb) |
| D.03 | [Gradient and gradient fields](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d03_gradient.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d03_gradient.ipynb) |
| D.04 | [The Jacobian matrix](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d04_jacobian.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d04_jacobian.ipynb) |
| D.05 | [The Hessian and curvature](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d05_hessian.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d05_hessian.ipynb) |
| D.06 | [The computational graph](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d06_graph.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d06_graph.ipynb) |
| D.07 | [The multivariate chain rule](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d07_chain_rule.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d07_chain_rule.ipynb) |
| D.08 | [Reverse-mode differentiation](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d08_reverse_mode.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d08_reverse_mode.ipynb) |
| D.09 | [Forward mode and dual numbers](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d09_forward_mode.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d09_forward_mode.ipynb) |
| D.10 | [Backpropagation through a small network](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d10_backprop_mlp.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d10_backprop_mlp.ipynb) |
| D.11 | [Graph control: leaves, accumulation, detach and no-grad](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d11_graph_control.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d11_graph_control.ipynb) |
| D.12 | [Custom autograd functions and gradient checking](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d12_gradcheck.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d12_gradcheck.ipynb) |
| D.13 | [Higher-order derivatives and Hessian-vector products](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d13_hessian_vector.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d13_hessian_vector.ipynb) |
| D.14 | [Numerical integration](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/gallery/d14_integration.py) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MOHAMMEDFAHD/manim-torch/blob/main/notebooks/d14_integration.ipynb) |

See the [gallery](https://deepmanim.org/manim-torch/) for what each one shows.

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

```bash
pip install manim-torch
```

This installs PyTorch and Manim Community too, if you don't have them. For a
smaller PyTorch without GPU support, install it first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Manim needs a few system libraries (Cairo, Pango and FFmpeg); see the
[Manim installation guide](https://docs.manim.community/en/stable/installation.html).

### On Google Colab and Linux

On Windows and on Apple Silicon Macs, `pip install manim-torch` is all you
need. On Linux, including Colab, PyPI has no ready-built ManimPango or
pycairo (two packages Manim uses), so pip builds them, and that needs the
Pango and Cairo headers. pip can't install system libraries, so install them
first. In a Colab cell:

```text
!apt-get -qq install -y libcairo2-dev libpango1.0-dev pkg-config
!pip install manim-torch
```

On Debian or Ubuntu:

```bash
sudo apt-get install -y libcairo2-dev libpango1.0-dev pkg-config ffmpeg
pip install manim-torch
```

Without these libraries pip stops with
`Failed to build 'manimpango' when getting requirements to build wheel`.
You don't need to install `manim` or `manimpango` yourself: installing
manim-torch brings them.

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
[CONTRIBUTING.md](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/CONTRIBUTING.md) for the full set of checks.

## Roadmap

| Step | What it adds | |
| --- | --- | --- |
| M0 | Project setup and CI | done |
| M1 | The tensor core: layout, storage, broadcasting, reductions | done |
| M2 | Tensor drawings, and the T.04 and T.08 films | done |
| M3 | Autograd, and the D.08 film | done |
| M4 | Linear maps and a small network: L.03, L.13, D.10 | done |
| M5 | Code panels, trace files and documentation | done |
| M6 | Release 0.1.0 | done |
| M7 | Release 0.2.0: all 14 D films, and `TextAxes`, `BracketMatrix` and `CodeLines` | done |
| M8 | Release 0.3.0: Volume 1 complete, all 48 T, L and D films, and the website deepmanim.org | done |
| M9 | Release 0.4.0: 15 Volume 1 films rebuilt to the film standard, and the long-form video gallery | done |

Why things are built the way they are: [the design decisions](https://deepmanim.org/docs/decisions).

## Contributing

Films for more of the encyclopedia's 196 concepts are the most useful help.
Start with an issue labelled
[good first issue](https://github.com/MOHAMMEDFAHD/manim-torch/labels/good%20first%20issue)
or [film](https://github.com/MOHAMMEDFAHD/manim-torch/labels/film), read
[Adding a film](https://deepmanim.org/docs/adding-a-film),
and ask anything in [Discussions](https://github.com/MOHAMMEDFAHD/manim-torch/discussions).
The setup and checks are in
[CONTRIBUTING.md](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/CONTRIBUTING.md).

## Licence

MIT. See [LICENSE](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/LICENSE).
