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

## D5. Which pairs CI tests (M0, changed at M7)

CI tests three Python versions (3.11 to 3.13) with the two newest PyTorch
releases (2.14 and 2.15). While the repository was private, Actions minutes
were limited, so pull requests tested only the oldest and newest pair. Since
the repository became public at 0.1.0, Actions minutes are free, so pull
requests test all six pairs too, and a problem with a middle pair is caught
before merging.

## D6. Sphinx with MyST and Furo for documentation (M0)

Manim Community documents itself with Sphinx and ships a directive that renders
scenes into the pages, so manim-torch uses Sphinx too. Pages are written in
Markdown through MyST, and Furo is the theme. CI builds the documentation with
warnings treated as errors. It is published to GitHub Pages (see D13).

## D7. Coverage gate on the core (M1)

CI fails if `manim_torch.core` falls below 95% branch coverage. The drawing
layers are measured but not gated, because frame tests cover them better
than line counts do.

## D8. Our own list of mobjects that move with the plane (M4)

In Manim 0.22.1, `LinearTransformationScene` keeps the mobjects that travel
with the plane in `self.moving_mobjects`. The renderer uses the same attribute
for the mobjects that change during an animation, and fills it with the whole
scene after each `play`. The next `apply_matrix` then tries to move every
mobject to a stale target and fails with
`zip() argument 3 is longer than arguments 1-2`. So in plain Manim, two
matrices in a row crash.

`TorchLinearMapScene` keeps its own list, `carried`, and overrides
`add_moving_mobject` and `get_moving_mobject_movement` to use it. It also
makes a fresh target for every matrix. A test applies two matrices in a row
and checks where a carried dot ends up. Remove this once Manim fixes it.

## D9. Basis vector colours (M4)

Manim draws î in green and ĵ in red, which many people with colour blindness
can't tell apart. `TorchLinearMapScene` uses the theme's `i_hat_color` (sky
blue) and `j_hat_color` (orange) instead, and gives the columns of a matrix
the same colours, so the link between ĵ and the second column holds. Labels
always say which is which too.

## D10. One example, cross-entropy, for networks (M4)

`mlp_trace` and `MLPDiagram` follow one example through the network, so
each neuron holds one number that can be written inside it. The loss is
cross-entropy against one class, the case the D.10 film teaches. Batches are
covered in the D.10 notebook, where δ is divided by the batch size and
`∂L/∂W = Δᵀ X`. The supported layers are `nn.Linear` with tanh, ReLU or
sigmoid; anything else raises an error instead of being drawn wrong. A layer
may have at most 8 neurons, so every number stays readable.

## D11. Equations as text, not LaTeX (M4)

The D.10 storyboard suggested `MathTex` lines with `TransformMatchingTex`.
The films use `Text` with Unicode (δ², a¹ᵀ, ⊙) instead, so neither the films
nor the notebooks need a LaTeX install, which keeps Colab setup fast. The
current line lights up while the diagram shows that step.

## D12. CodePanel runs its code (M5)

A code panel's output must be the real output, so `CodePanel` runs its
snippet with `exec` when it is made, in a fresh namespace, and shows what it
printed. That means a panel runs whatever code it is given, exactly like a
Python file would. Films only use code written in this repository. The notes
beside the lines are `Text`, not `MathTex`, for the reason in D11.

## D13. How releases and the docs site work (M6)

Releases are published from a tag by `.github/workflows/release.yml`, using
PyPI trusted publishing, so no PyPI token is stored in the repository or its
settings. The publish job runs in a `pypi` environment that needs the
maintainer's approval, and only after the built wheel has been installed in a
clean environment and has rendered a scene. The documentation is built and
published to GitHub Pages by `.github/workflows/docs.yml` on every push to
`main`. The steps a maintainer does by hand are in `RELEASING.md`.

The source archive on PyPI holds the package, its tests and the project
files. The films, notebooks, docs and previews stay in the repository.
