# Adding a film

Each film explains one concept from the encyclopedia, and every number it
shows is computed by PyTorch when it renders. This page walks through adding
one. The films in `gallery/` all follow these steps, so open one next to
this page: `t08_broadcasting.py` is a good first read.

Every film has to meet the [film standard](film_standard.md): read it
first, since it sets what the steps below must produce.

Before you start, open a **Film request** issue (or comment on an existing
one) so nobody else makes the same film at the same time.

## 1. Write down the numbers

Start with a plain function that computes everything the film will show and
returns it in a dict. It uses PyTorch and `manim_torch.core`, never Manim, so
it can be tested on its own and exported for the website.

Give the film file the concept ID and a short name, such as
`gallery/t05_views.py`, and name the function after the ID: `t05_numbers()`.

## 2. Write the film

A film is a `Film` scene. `Film` adds the title in the corner, the subtitles
and the caption file. Inside `construct`:

- `self.say(words)` shows a subtitle and holds still long enough to read it.
  Show the picture first, then say what it means.
- Write every number in the subtitles with `fmt` from `manim_torch.core.format`,
  and take it from the numbers dict, never type it.
- Call `self.mark_poster()` once, at the clearest moment of the film. That
  frame becomes the poster on the website.

Here is a complete, small film. It runs as it is:

```python
"""X.00 Shape and stride of a tensor (an example)."""

from typing import Any

import torch
from manim import DOWN, UP, FadeIn

from _film import Film
from manim_torch import ShapeBadge, TensorGrid
from manim_torch.core.format import fmt


def x00_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.arange(6).reshape(2, 3)
    return {"x": x, "shape": tuple(x.shape), "stride": x.stride(), "numel": x.numel()}


class ExampleFilm(Film):
    """A tensor, its shape and its strides."""

    film_id = "x00_example"
    title = "X.00  Shape and stride"

    def construct(self) -> None:
        """Play the film."""
        n = x00_numbers()
        grid = TensorGrid(n["x"]).shift(DOWN * 0.3)
        badge = ShapeBadge(n["x"]).next_to(grid, UP, buff=0.6)
        self.play(FadeIn(grid), FadeIn(badge))
        self.say(f"{fmt(n['numel'])} numbers in a grid of shape {n['shape']}.")
        self.mark_poster()
        self.say(f"Its strides are {n['stride']}: one step down a column skips a whole row.")
```

Render it from the `gallery/` folder with `manim -ql x00_example.py ExampleFilm`.

## 3. Register it

Add a line to `FILMS` in `gallery/_films.py`, with the film ID, the module,
the scene class and the numbers function. `scripts/build_web.py` and the tests
use this list, and a test fails if a film in `gallery/` is missing from it.

## 4. Test it

Add `tests/gallery/test_<film_id>.py`. The other films' tests show the pattern:

- The numbers equal what PyTorch computes directly (`torch.equal`, or
  `torch.allclose` for floats).
- The film renders in a dry run, and its subtitles contain the key numbers.
- Its last frame is the same in two renders.

The trace test in `tests/gallery/test_traces.py` picks up the new film from
the registry by itself.

## 5. Add a notebook

Add `notebooks/<film_id>.ipynb`. Copy an existing notebook and keep its order:

1. Title, an Open in Colab badge and the idea in a few sentences.
2. The setup cell, unchanged.
3. PyTorch cells that check the idea and print the values.
4. A `%%manim` cell that draws it, and a "Try it" cell with numbers to change.
5. A check cell that asserts the numbers the text relies on.
6. Two or three exercises with hidden answers.

Save it without outputs. CI runs every notebook from top to bottom.

## 6. Show it

- Add a section to `docs/gallery.md` and a row to the films table in
  `README.md`.
- Make the preview: `python scripts/build_web.py --quality m --only <film_id> --out /tmp/web`,
  then `python scripts/build_previews.py --web /tmp/web`, and commit
  `docs/_static/gallery/<film_id>.gif` and `.png`.
- Add a line to `CHANGELOG.md` under "Unreleased".

## Before you open the pull request

Run the checks from [CONTRIBUTING.md](https://github.com/MOHAMMEDFAHD/manim-torch/blob/main/CONTRIBUTING.md),
render the film at `-qm`, and watch it once from start to end: is every
subtitle readable, does the picture appear before it is explained, and does
anything overlap? A short screen recording or a few frames in the pull
request help the review a lot.
