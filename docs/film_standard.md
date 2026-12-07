# Film standard

Every film in manim-torch explains one concept from the encyclopedia. This
page sets the bar each film has to meet before it is merged. It applies to
every film, whoever makes it, and reviewers check pull requests against it.

The aim is a library that is correct enough to cite and clear enough to learn
from: every film can be checked number by number, rebuilt from its source,
and described in writing with its choices and their reasons.

[Adding a film](adding_a_film.md) explains *how* to build one. This page says
*what* a finished film must be.

## 1. Correct

- Every number on screen is computed by PyTorch when the film renders. No
  number is typed by hand.
- Code shown on screen is the code that ran, and a test checks it.
- Every claim agrees with the PyTorch documentation for the version the
  project supports and with the concept's encyclopedia entry. Where the film
  simplifies, it says so.
- Limits are stated on screen. A rank-4 tensor drawn as a row of blocks is a
  layout, not a 4-D picture, and a projection to two axes distorts distances.

## 2. Complete

- Before building, write one sentence: what the viewer should understand at
  the end. The film is judged against it.
- The film covers every step of the encyclopedia storyboard, and adds steps
  where the idea needs them.
- The concept appears in several linked forms: the picture, the numbers, the
  formula and the PyTorch code. The same colour means the same thing in each.
- Each film includes:
  - a worked example with real values,
  - an edge case or a failure, and what PyTorch does there,
  - where the idea is used in deep learning,
  - why it works, not only what it does.
- The film names the common misunderstanding it corrects.

## 3. Paced

- The concept sets the length. The duration in the encyclopedia entry is a
  minimum. A film longer than about eight minutes is split into parts
  (`ANIM-L15-a`, `ANIM-L15-b`).
- The picture comes first, then the words that explain it. One idea per
  subtitle, and never two new things on screen at once.
- Each step stays on screen long enough to read it and to look at it.
- The test of a finished film: after one viewing, could a viewer explain the
  concept back in their own words?

## 4. Consistent

- Films use the shared drawings (`TensorGrid`, `MemoryRibbon`, `CompGraph`,
  `CodePanel`, and so on) and the shared theme.
- Colours keep one meaning across the whole library: blue for forward values
  and floats, orange for gradients, yellow for the thing in focus, vermilion
  for errors. Colour is never the only signal; a label or a word confirms it.
- Nothing overlaps, every word is readable at 720p, and the poster frame
  shows the core idea on its own.

## 5. Plain

- Short, direct sentences in plain English. No hype, no filler.
- PyTorch's own names for things: `ndim`, `numel`, `stride`, `grad_fn`.

## 6. Reproducible

- The module docstring gives the concept ID, the learning goal, the
  misunderstanding the film corrects and its sources.
- The numbers function is the film's data. It is exported as a
  [trace file](trace_schema.md), random values use fixed seeds, and the last
  frame is identical in every render.
- Design choices and their reasons are written down, in the film's docstring
  or in [Design decisions](decisions.md), so they can be reviewed and
  reported.

## 7. Done

A film is done when all of these are true:

- The film is registered in `gallery/_films.py`.
- Its tests check the numbers against PyTorch, the code on screen, a dry
  render and a repeated last frame.
- Its notebook has checks, a drawing cell and exercises with answers, and runs
  from top to bottom.
- It is listed in the gallery, the README and the notebooks list, with its
  previews and a changelog line.
- `ruff`, `mypy`, the full test suite, the strict docs build (`-W`) and the
  notebook all pass.
- Someone has watched it from start to end at 720p and checked a frame at
  every subtitle.
- It lands as one commit with a [Conventional Commits](https://www.conventionalcommits.org/)
  message.
