# Contributing to manim-torch

Thank you for helping. This guide explains how to set up the project, how
changes are made, and what a pull request needs before it is merged.

The repository is private while the first release is prepared. Once it is
public, everyone is welcome to open issues and pull requests.

## Ground rules

Every change must keep the project's three design rules:

1. Every number on screen is computed by PyTorch at render time. Display
   rounding happens only in `manim_torch.core.format.fmt`.
2. `manim_torch.core` never imports Manim. A test enforces this.
3. Input the library cannot draw correctly raises a clear `ValueError`.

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
pytest
```

Any function you add to `manim_torch.core` needs tests that compare its result
with what PyTorch computes.

## Make a change

1. Open an issue first for anything larger than a small fix, so the approach
   can be agreed before you write code.
2. Create a branch from `main` named after the kind of change:
   `feat/tensor-grid`, `fix/broadcast-error`, `docs/install-guide`.
3. Keep each pull request to one change, and add a line to `CHANGELOG.md`
   under "Unreleased".
4. Open the pull request. It is merged with **Squash and merge** once CI is
   green and it has been reviewed.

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

Use the issue forms on GitHub. For a security problem, do not open an issue;
follow [SECURITY.md](SECURITY.md) instead.
