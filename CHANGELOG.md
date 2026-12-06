# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Package scaffold: `manim-torch` registered as a Manim plugin through the
  `manim.plugins` entry point, ruff and mypy configuration (strict on `core`),
  and a test that keeps `manim_torch.core` free of Manim imports.
- Continuous integration: lint, type check, tests and a plugin check on Python
  3.11-3.13 with PyTorch 2.14 and 2.15; pre-commit hooks; Dependabot for
  workflow updates.
- Contributing guide, code of conduct, security policy, citation file, issue
  and pull-request templates, and a documentation skeleton built in CI.
