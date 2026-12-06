# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- A docs gallery with a short looping preview of each film, what it shows,
  and links to its source and notebook. `scripts/build_previews.py` makes
  the previews from a `build_web.py` folder.
- Open-in-Colab badges in the README, the gallery and every notebook.
- The README shows a film, the six films, and a short example that the
  tests render.
- `CodePanel`: code on screen with a note beside each line, `focus(i)` to
  light up a line, and `output()` to show what the code really printed. The
  D.10 film's code beat now uses it.
- `core.snippet.run_snippet`: runs a code snippet in a fresh namespace and
  captures its output.
- `core.trace.export_trace`: every value a film shows as JSON for the
  project website, with a JSON Schema shipped in the package and described
  in `docs/trace_schema.md`.
- `scripts/build_web.py`: renders each film and writes
  `web/<film_id>/{video.mp4, poster.png, captions.vtt, trace.json}` and
  `web/index.json`.
- `MLPDiagram`: a small network as circles and lines, with line thickness
  from the weights, values and δ in the neurons, forward and backward
  animations, and lines redrawn by the weight gradients.
- `core.mlp`: one example forward and backward through an `nn.Sequential`
  of `nn.Linear` layers with tanh, ReLU or sigmoid, with every δ and
  gradient from autograd, and `sgd_step`.
- The D.10 film, Backpropagation through a small network
  (`gallery/d10_backprop_mlp.py`), and its notebook.
- `TorchLinearMapScene.show_eigenvectors`: a dashed line for each real
  eigenvector, labelled with its eigenvalue. For complex eigenvalues it says
  why there is nothing to draw.
- `core.eigen`: eigenvalues and eigenvectors of a 2 x 2 matrix (`eigh` for
  symmetric ones, `eig` otherwise), and which vectors stay on their line.
- The L.13 film, Eigenvalues and eigenvectors (`gallery/l13_eigen.py`), and
  its notebook.
- `TorchLinearMapScene`: Manim's linear transformation scene, driven by torch
  matrices. It checks each matrix, can undo the last one, and draws the
  matrix with each column in its basis vector's colour. It also works around
  a Manim 0.22.1 bug where a second matrix in a row crashed.
- `core.linear_map`: the columns, determinant and rank of a 2 x 2 matrix,
  and `A @ x` split into scaled columns, all from PyTorch.
- The L.03 film, A matrix as a linear map (`gallery/l03_linear_map.py`),
  and its notebook.
- `Theme.i_hat_color` and `Theme.j_hat_color` for the basis vectors.
- The D.08 Reverse-mode differentiation film (`gallery/d08_reverse_mode.py`)
  and its notebook: record y = sin(x * w) + x, then walk back from y one
  backward function at a time, with x collecting gradients from two paths.
- `OpRecorder`: run PyTorch code inside `with OpRecorder() as rec:` and get
  the operations back as a graph with real values. `rec.graph.backward(y)`
  asks autograd for every gradient, and `check_against_autograd()` checks
  the recorded edges against autograd's own graph.
- `core.graph_layout`: places a recorded graph in columns so every arrow
  points right. The same graph always gets the same picture.
- `CompGraph`: draws a recorded graph as boxes and arrows, with dots that
  run forward and then back, and the gradient under each box.
- Colab notebooks for T.04 and T.08 (`notebooks/`): check the ideas with
  real PyTorch, then draw your own tensor. CI runs both top to bottom and
  saves a wheel for Colab while the repository is private.
- The T.08 Broadcasting film (`gallery/t08_broadcasting.py`): lining shapes up
  from the right, size-1 dims stretching with stride 0, gradients adding up
  over the stretched rows, and a case PyTorch refuses.
- `TensorGrid.repeated_cells()`: the cells that only repeat storage another
  cell already reads, drawn as faint copies in the films.
- The first film, T.04 Strides and memory layout (`gallery/t04_strides.py`):
  finding `x[1, 2, 3]` in memory with its strides, what each stride counts,
  and the same tensor in `channels_last` order. Subtitles are saved as a
  WebVTT caption file next to the video.
- `TensorGrid(..., layers="side_by_side")` puts the layers of a 3-D tensor in
  a row, so every number is visible.
- `MemoryRibbon`: the flat storage behind a tensor, with addresses, the
  cells a view skips drawn dim, and an arrow at the storage offset.
- `ViewLink`: a wire from every element of a view to the storage cell it
  reads, so `t.T`, slices and `expand` can be seen sharing memory.
- `ShapeBadge`: shape, strides, offset, dtype and contiguity in one line,
  following a tensor as a scene changes it.
- `core.storage.summarize_layout`, the data behind `ShapeBadge`.
- `TensorGrid`: draws a tensor of any rank as cells, with its values, axis
  arrows, a highlight animation and an animation for new values. Large
  tensors become a heat map with a caption.
- `Theme`, `get_theme` and `set_theme`: sizes, fonts and a colour-blind-safe
  palette shared by every drawing.
- The tensor core, `manim_torch.core`, checked against PyTorch:
  `format.fmt` rounds every number for display; `layout.grid_layout` places
  the elements of a tensor of any rank in a grid; `storage.storage_map` and
  `storage.storage_values` give the storage address of every element of a
  strided view; `broadcast.broadcast_plan` and `broadcast.expanded_strides`
  explain broadcasting; `reduce.reduction_plan` lists what each output of a
  reduction combines.
- CI requires 95% branch coverage of the core.
- Package scaffold: `manim-torch` registered as a Manim plugin through the
  `manim.plugins` entry point, ruff and mypy configuration (strict on `core`),
  and a test that keeps `manim_torch.core` free of Manim imports.
- Continuous integration: lint, type check, tests and a plugin check on Python
  3.11-3.13 with PyTorch 2.14 and 2.15; pre-commit hooks; Dependabot for
  workflow updates.
- Contributing guide, code of conduct, security policy, citation file, issue
  and pull-request templates, and a documentation skeleton built in CI.
