# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-30

Fifteen films of Volume 1 are rebuilt to the film standard: each now runs
about five minutes, with a worked example done by hand, an edge case, a
misconception and a second deep-learning use. The website gains a gallery of
the complete long-form films.

### Changed
- Film T.02 rebuilt to meet the film standard. It adds arange's index and
  count worked out, integer and float arange, linspace's step and a count of
  2, logspace as powers of a linspace and with base 2, safe ways around the
  float-step trap, eye, full and the *_like functions drawn as grids, and the
  waves of a position encoding.
- Film T.03 rebuilt to meet the film standard. It adds two -1s in a reshape,
  squeeze, unsqueeze and flatten, a squeeze that silently does nothing, a
  0-dim tensor whose numel is 1, len, and a batch of images and a conv
  layer counted by hand.
- Film T.06 rebuilt to meet the film standard. It adds the count of a slice
  worked out, a clone with memory of its own, assigning to a slice, left-out
  parts, negative indices, a stop past the end and an empty slice, select and
  Ellipsis, the address of one element of a 2-D slice worked out by hand, and
  the last time step of a sequence model.
- Film T.07 rebuilt to meet the film standard. It adds gather with dim=0,
  an index out of range, assigning with a list, a mask and index_put_, two
  index lists read as pairs, index_select and take_along_dim, and an
  embedding lookup with its gradient.
- Film T.09 rebuilt to meet the film standard. It adds cat with tensors of
  different lengths and dtypes, stack along dim 1 worked out row by row,
  hstack, vstack and dstack, split by a list of sizes, why cat in a loop is
  slow, and q, k and v cut from one projection with chunk.
- Film T.10 rebuilt to meet the film standard. It adds two-input functions,
  exp of an int tensor, a backward pass through erf worked out by hand,
  log1p, expm1 and softplus as the stable versions, and binary cross-entropy
  from logits.
- Film T.12 rebuilt to meet the film standard. It adds the sum of a stretch
  as the difference of two totals, the exclusive scan and start offsets,
  cumsum along each axis of a grid, a scan run backwards with flip, the extra
  work a parallel scan does, and position ids counted from a mask.
- Film T.13 rebuilt to meet the film standard. It adds ranks as argsort of
  argsort, sorting each row of a grid, the smallest values, kthvalue and k
  too large, quantile's interpolation modes and several q at once, and a
  mixture-of-experts router picking its top 2 experts.
- Film T.14 rebuilt to meet the film standard. It adds masks combined with
  &, | and ~ and counted with sum, Python's and failing on a tensor, where
  with one argument, the gradient of where worked out by hand, clamp with a
  rail per element and rails the wrong way round, and attention masking.
- Film D.06 rebuilt to meet the film standard. It adds the gradients worked
  out by hand, the values each node saves and an in-place change that breaks
  them, a non-leaf's .grad, and gradients adding up until zero_grad.
- Film D.07 rebuilt to meet the film standard. It adds the Jacobian of a
  tanh layer worked out by hand, backward as a vector-Jacobian product,
  detach cutting a path and x · x · x as three paths, and a residual
  connection keeping a deep gradient alive.
- Film D.09 rebuilt to meet the film standard. It adds a dual-number pass
  worked out by hand, a seed in any direction, a finite difference as h
  shrinks, and a softmax's sensitivity to its temperature from one jvp.
- Film D.11 rebuilt to meet the film standard. It adds set_to_none=False,
  the micro-batch scaling worked out by hand and what forgetting it does, an
  int tensor that can't require grad, and freezing a layer with
  requires_grad_(False).
- Film D.12 rebuilt to meet the film standard. It adds two cells of the
  softmax Jacobian worked out by hand, a backward returning one gradient too
  many, gradcheck with no input that requires grad, and a straight-through
  estimator that gradcheck fails on purpose.
- Film D.14 rebuilt to meet the film standard. It adds the trapezoid sum
  worked out by hand, Simpson's rule on the same points, trapezoid without x,
  uneven spacing and a batch of curves, and a check that a density
  integrates to 1.
- The website has a video gallery at https://deepmanim.org/gallery/ with
  the complete long-form version of every Volume 1 film, and each film page
  links to its full film. The players start with captions off, since the
  films draw their narration on screen.
- The navigation names the project's packages: manim-torch, ML-manim and
  DL-manim.

### Added
- An install guide for Google Colab and Linux, in the README and the docs.

## [0.3.0] - 2026-12-19

Volume 1 is complete: all 48 films for tensors, linear algebra and
differentiation are in, each with its notebook. The project now has its own
home at https://deepmanim.org.

### Changed
- The project's home is now https://deepmanim.org: the film gallery at
  /manim-torch/, the documentation at /docs/. The old GitHub Pages addresses
  redirect there, and the package links on PyPI point there.
- The website is built from this repository and published on every merge to main.
- Every GitHub Action is pinned to a full commit SHA and runs on Node 24.
- CI renders the films in their own Films job, in parallel. On a pull request
  only the films it adds or changes are rendered, so checks stay short as the
  gallery grows. Pushes to `main` do the same; every film is rendered once a
  week and on manual runs.
- CI no longer cancels a run on `main` when the next merge arrives, so every
  merge gets a complete result. Failed films are listed by name at the end of
  the log.
- `apt-get` retries in CI when the package server does not answer.

### Added
- Film L.02, outer and Kronecker products, with its notebook.
- Film T.17, type promotion and dtypes, with its notebook.
- Film T.16, histograms, bincount and unique, with its notebook.
- Film T.15, sliding windows with unfold, with its notebook.
- Film T.14, comparison, where and clamp, with its notebook.
- Film T.13, sorting, top-k and quantiles, with its notebook.
- Film T.12, scans (prefix operations), with its notebook.
- Film T.10, element-wise and special functions, with its notebook.
- Film T.09, concatenate, stack and split, with its notebook.
- Film T.07, gather, scatter and advanced indexing, with its notebook.
- Film T.06, basic indexing and slicing, with its notebook.
- Film T.02, creation sequences, with its notebook.
- Film L.17, matrix exponential and powers, with its notebook.
- Film L.16, pseudoinverse and least squares, with its notebook.
- Film L.14, power iteration, with its notebook.
- Film L.11, Cholesky factorization, with its notebook.
- Film L.10, LU factorization with partial pivoting, with its notebook.
- Film L.09, linear systems and the inverse, with its notebook.
- Film L.07, matrix norms and the condition number, with its notebook.
- Film L.15, singular value decomposition and rank, with its notebook.
- Film L.12, QR factorization, with its notebook.
- Film L.05, einsum and tensor contraction, with its notebook.

## [0.2.0] - 2026-12-12

All fourteen Differentiation films are in, with their notebooks, and the
library gains three drawings for plots, matrices and code.

### Added
- `TextAxes`: axes whose tick labels are plain text, so plots render without
  LaTeX, and a label can be any string, such as `π/2`.
- `BracketMatrix`: a matrix between square brackets, every number written by
  `fmt`, with `row`, `column`, `boxes` to mark cells, and `update_values`.
- `CodeLines`: a few lines of code in a monospace font, coloured by line, that
  shrink together to fit a width.
- A film standard (`docs/film_standard.md`): what every film must cover,
  how it is paced, and when it counts as done.
- Film D.14, numerical integration, with its notebook.
- Film D.13, higher-order derivatives and Hessian-vector products, with its
  notebook.
- Film D.12, custom autograd functions and gradient checking, with its notebook.
- Film D.11, graph control: leaves, accumulation, detach and no-grad, with its
  notebook.
- Film D.09, forward mode and dual numbers, with its notebook.
- Film D.07, the multivariate chain rule, with its notebook.
- Film D.06, the computational graph, with its notebook.
- Film D.05, the Hessian and curvature, with its notebook.
- Film D.04, the Jacobian matrix, with its notebook.
- Film D.03, gradient and gradient fields, with its notebook.
- Film D.02, partial and directional derivatives, with its notebook.
- Film D.01, the derivative and finite differences, with its notebook.
- Film L.08, determinant and log-determinant, with its notebook.
- Film L.06, vector norms, with its notebook.
- Film L.04, matrix multiplication and batching, with its notebook.
- Film L.01, dot product, cosine similarity and cross product, with its notebook.
- Film T.11, reductions along an axis, with its notebook.
- Film T.05, views: reshape, transpose and permute, with its notebook.
- Film T.03, shape, rank and number of elements, with its notebook.
- Film T.01, a tensor as an n-dimensional array, with its notebook. It picks
  one element at each rank, and covers an empty tensor, a batch of images as
  rank 4, and dtype and device.
- A guide to adding a film (`docs/adding_a_film.md`), with a small example
  film that the tests render.
- A Film request issue form, a sharper bug form, and links to Discussions and
  the security policy instead of blank issues.
- A "Ways to help" section and the meaning of each label in `CONTRIBUTING.md`,
  and a Contributing section in the README.

### Changed
- Film D.10 rebuilt to meet the film standard. It adds a batch of 4, with
  the gradients as matrix products checked against `loss.backward()`, tanh
  saturating on large inputs, and gradient size by depth in a 10-layer tanh
  network.
- Film D.08 rebuilt to meet the film standard. It adds the saved tensors,
  the graph freed after backward, .grad accumulating, vector-Jacobian
  products checked against the full Jacobian, and one backward for every
  parameter of a layer.
- Film L.13 rebuilt to meet the film standard. It adds eigenvectors as
  directions, power iteration and exploding or vanishing growth, and a shear
  with one direction. The rotation step now turns the plane back.
- Film L.03 rebuilt to meet the film standard. It adds linearity checked
  with numbers, composition as A @ B, why stacked linear layers need an
  activation, nn.Linear's bias as an affine shift, and a projection that
  cannot be undone.
- Film T.08 rebuilt to meet the film standard. It adds the bias of
  nn.Linear, expand against repeat, an outer product, in-place and write
  errors, and the (N,) against (N, 1) loss bug.
- Film T.04 rebuilt to meet the film standard. It adds offsets, stepped
  slices, overlapping windows as a 1-D convolution, and strides in elements
  against NumPy's bytes.
- Pull requests now test every supported Python and PyTorch pair.
- The notebooks hide pydub's harmless escape-sequence warnings on Python 3.13.

## [0.1.0] - 2026-12-07

The first release. Every number a manim-torch scene shows comes from PyTorch
when it renders.

### Films

Six short films in `gallery/`, each with subtitles saved as a WebVTT caption
file, and a Colab notebook in `notebooks/` that checks the same ideas with
real PyTorch and draws your own version:

- **T.04 Strides and memory layout**: finding `x[1, 2, 3]` in memory with its
  strides, what each stride counts, and `channels_last`.
- **T.08 Broadcasting**: shapes lined up from the right, size-1 dims
  stretching with stride 0, gradients adding up, and a shape PyTorch refuses.
- **L.03 A matrix as a linear map**: the columns are where the basis vectors
  land, `A @ x` as a sum of scaled columns, and a rotation, a scaling and a
  projection.
- **L.13 Eigenvalues and eigenvectors**: the arrows a matrix keeps on their
  lines, a rotation's complex eigenvalues, and why the gradient of `eigh`
  grows as eigenvalues get close.
- **D.08 Reverse-mode differentiation**: a recorded graph walked back one
  backward function at a time.
- **D.10 Backpropagation through a small network**: forward and backward
  through a 3-5-3 network, checked against `loss.backward()`, and one SGD
  step.

### Drawings

- `TensorGrid`: a tensor of any rank as cells with its values; large tensors
  become a heat map with a caption.
- `MemoryRibbon`, `ViewLink` and `ShapeBadge`: the storage behind a tensor, a
  wire from each element of a view to the cell it reads, and shape, strides,
  offset and dtype in one line.
- `CompGraph`: a recorded computation as boxes and arrows, with dots running
  forward and back and the gradient under each box.
- `MLPDiagram`: a small network with line thickness from the weights, values
  and δ in the neurons, and lines redrawn by the weight gradients.
- `CodePanel`: code on screen, a note beside each line, and the output the
  code really prints.
- `TorchLinearMapScene`: Manim's linear transformation scene driven by torch
  matrices, with undo and eigenvector lines. It works around a Manim 0.22.1
  bug where a second matrix in a row crashed.
- `Theme`, `get_theme` and `set_theme`, with a colour-blind-safe palette.

### The core

`manim_torch.core` never imports Manim, and the tests check it against
PyTorch with full branch coverage:

- `fmt`, the one place numbers are rounded for display.
- Grid layout, storage addresses, broadcasting and reduction plans.
- `OpRecorder` and graph layout: a block of PyTorch code recorded as a graph,
  with gradients from autograd and a check against autograd's own graph.
- Linear maps, eigenvalues, and one example traced through a small network.
- `run_snippet`, which runs a code snippet and keeps what it printed.
- `export_trace`: every value a film shows as JSON, with a JSON Schema
  shipped in the package and described in `docs/trace_schema.md`.

### Tools

- `scripts/build_web.py` renders every film and writes the video, poster,
  captions and trace for the project website.
- `scripts/build_previews.py` makes the gallery previews.
- Documentation with a gallery, the API reference, the trace format and the
  design decisions.

[Unreleased]: https://github.com/MOHAMMEDFAHD/manim-torch/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/MOHAMMEDFAHD/manim-torch/releases/tag/v0.4.0
[0.3.0]: https://github.com/MOHAMMEDFAHD/manim-torch/releases/tag/v0.3.0
[0.2.0]: https://github.com/MOHAMMEDFAHD/manim-torch/releases/tag/v0.2.0
[0.1.0]: https://github.com/MOHAMMEDFAHD/manim-torch/releases/tag/v0.1.0
