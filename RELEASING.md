# Releasing manim-torch

A release is a tag. Pushing a tag such as `v0.1.0` starts the Release
workflow (`.github/workflows/release.yml`), which:

1. checks that the tag matches `__version__` and that `CHANGELOG.md` has a
   section for it, then builds the wheel and the source archive;
2. installs the wheel in a clean environment and renders a small scene;
3. waits for you to approve the `pypi` environment, then publishes to PyPI
   with trusted publishing (no API token is stored anywhere);
4. creates the GitHub release, with that version's changelog section as the
   notes and the built files attached.

## One-time setup

Do these once, before the first release. GitHub and PyPI sometimes move their
menus around; the names below are the ones to look for.

### 1. Make the repository public

Settings → General → Danger Zone → Change visibility → Public.

Every commit in the history is yours, so there is nothing to clean up first.
Making it public also turns on the Open in Colab links and gives Actions
unlimited free minutes.

### 2. Protect `main`

Settings → Rules → Rulesets → New branch ruleset, for the default branch:

- Restrict deletions, and block force pushes.
- Require a pull request before merging.
- Require status checks to pass: Lint and format, Documentation, Films,
  Notebooks, Wheel, and the six Test jobs, Test (Python 3.11, PyTorch 2.14.1)
  to Test (Python 3.13, PyTorch 2.15.0).

And in Settings → General → Pull Requests, allow squash merging only.

### 3. Publish the docs

The documentation is part of <https://deepmanim.org/>, built and uploaded by the
Website workflow (see `site/README.md` for its secrets). GitHub Pages only
redirects the old addresses there: Settings → Pages → Build and deployment →
Source: GitHub Actions, then run the Docs site workflow once.

### 4. Add the `pypi` environment

Settings → Environments → New environment, named `pypi`:

- Required reviewers: yourself. Nothing reaches PyPI until you approve.
- Deployment branches and tags: only tags matching `v*`.

### 5. Tell PyPI to trust the workflow

On pypi.org, sign in, then Account settings → Publishing → Add a new pending
publisher (GitHub):

| Field | Value |
| --- | --- |
| PyPI project name | `manim-torch` |
| Owner | `MOHAMMEDFAHD` |
| Repository name | `manim-torch` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

A pending publisher lets the first upload create the project, so the name is
claimed by that upload and not before.

## Each release

1. On a branch, set `__version__` in `src/manim_torch/__init__.py`, move the
   `Unreleased` notes in `CHANGELOG.md` under a new `## [X.Y.Z] - date`
   heading (with the link at the bottom), and set `version` and
   `date-released` in `CITATION.cff`. A test checks that these three agree.
2. Merge the pull request.
3. Tag the merge commit on `main` and push the tag:

   ```bash
   git checkout main && git pull
   git tag -a vX.Y.Z -m "manim-torch X.Y.Z"
   git push origin vX.Y.Z
   ```

4. In the Actions tab, open the Release run. When it waits at "Publish to
   PyPI", review it and approve.
5. Check the result: the project page on PyPI, `pip install manim-torch` in a
   fresh environment, the GitHub release, and one notebook on Colab.

If a step fails before publishing, nothing has reached PyPI: fix it, delete
the tag (`git push --delete origin vX.Y.Z` and `git tag -d vX.Y.Z`), and tag
again. A version that reached PyPI can't be uploaded twice, so after that,
fix forward with the next patch version.
