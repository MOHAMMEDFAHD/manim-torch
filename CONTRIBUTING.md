# Contributing to manim-torch

Thanks for helping. This page covers setting up, making a change, and what
a pull request needs before it's merged.

Anyone is welcome to open issues and pull requests.

## Ways to help

- **Make a film.** The encyclopedia has 196 concepts, and a few of them have
  films so far. Pick an open issue labelled `film`, or open a Film request for
  the concept you'd like to make.
  [Adding a film](https://mohammedfahd.github.io/manim-torch/adding_a_film.html)
  walks through the steps, and the
  [film standard](https://mohammedfahd.github.io/manim-torch/film_standard.html)
  says what a finished film must be.
- **Start small.** Issues labelled `good first issue` are short and say which
  files to change.
- **Report what looks wrong.** A number on screen that differs from PyTorch
  is a bug, and so is anything that overlaps or is hard to read.
- **Ask.** Questions and half-formed ideas are welcome in
  [Discussions](https://github.com/MOHAMMEDFAHD/manim-torch/discussions).

### Labels

| Label | Means |
| --- | --- |
| `good first issue` | Small and well described: a good way in |
| `help wanted` | Bigger, and nobody is working on it yet |
| `film` | A film for one of the encyclopedia's concepts |
| `core` | Maths in `manim_torch.core` |
| `drawing` | A drawing in `manim_torch.mobjects` or `manim_torch.scenes` |
| `notebooks` | The Colab notebooks |
| `docs` | Documentation |
| `bug` | Something is wrong |
| `enhancement` | A new feature or option |

## Ground rules

Every change keeps the project's three rules:

1. Every number on screen is computed by PyTorch at render time. Display
   rounding happens only in `manim_torch.core.format.fmt`.
2. `manim_torch.core` never imports Manim. A test enforces this.
3. If the library can't draw something correctly, it raises a clear `ValueError`.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Set up

You need Python 3.11, 3.12 or 3.13 and the system libraries Manim uses
(Cairo, Pango and FFmpeg; see the
[Manim installation guide](https://docs.manim.community/en/stable/installation.html)).

```bash
git clone https://github.com/MOHAMMEDFAHD/manim-torch.git
cd manim-torch
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pre-commit install
```

## Check your work

Run the same checks as CI before you push:

```bash
ruff check .
ruff format --check .
mypy
pytest -n auto
```

`-n auto` runs the tests on every CPU core. Rendering every film takes a
while; to check one film, run its test file, such as
`pytest tests/gallery/test_l09_solve.py`.

If you add a function to `manim_torch.core`, test it against what PyTorch
computes.

## Make a change

1. For anything bigger than a small fix, open an issue first so we can agree
   on the approach before you write code.
2. Create a branch from `main` named after the kind of change:
   `feat/tensor-grid`, `fix/broadcast-error`, `docs/install-guide`.
3. Keep each pull request to one change, and add a line to `CHANGELOG.md`
   under "Unreleased".
4. Open the pull request. CI runs on every supported Python and PyTorch
   pair, and once it's green and the change is reviewed, it's merged with
   **Squash and merge**.

## Commit messages

Commits and pull-request titles follow
[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
type(scope): summary in the imperative, lower case, no full stop
```

- **type**: `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`
  or `chore`.
- **scope** (optional): `core`, `mobjects`, `anim`, `scenes`, `trace`,
  `gallery`, `docs` or `ci`.
- **summary**: at most 72 characters.
- **body** (optional, after a blank line): why the change was made.
- **footer**: `Closes #12`, or `BREAKING CHANGE:` with what users must change.

Examples:

```text
feat(core): compute storage addresses for strided views
fix(core): reject broadcasting of zero-size dims with a clear error
docs: add installation guide for Windows
```

## Report a bug or ask for a feature

Use the issue forms on GitHub: Bug report, Film request or Feature idea. For
a question, use Discussions. For a security problem, don't open an issue;
follow [SECURITY.md](SECURITY.md) instead.

## Releases

Maintainers: how to make a release is in [RELEASING.md](RELEASING.md).
