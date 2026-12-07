"""T.01 Tensor as an n-dimensional array.

A tensor is a grid of numbers with any number of dimensions. Rank 0 is one
number, rank 1 a row, rank 2 a table, rank 3 a stack of tables. Every element
has the same dtype and lives on the same device.

Render it with:

    manim -qm gallery/t01_tensor.py TensorFilm
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    FadeIn,
    FadeOut,
    ReplacementTransform,
    Text,
    VGroup,
)

from _film import Film
from manim_torch import TensorGrid, get_theme

# The tensors the film builds, one rank at a time: name, the line shown, and
# the same line as code. A test checks that the two agree.
STEPS = (
    ("s", "torch.tensor(3.0)", lambda: torch.tensor(3.0)),
    ("v", "torch.tensor([1., 2., 3.])", lambda: torch.tensor([1.0, 2.0, 3.0])),
    ("M", "torch.arange(6.).reshape(2, 3)", lambda: torch.arange(6.0).reshape(2, 3)),
    ("C", "torch.arange(24.).reshape(2, 3, 4)", lambda: torch.arange(24.0).reshape(2, 3, 4)),
)
# Same values, three dtypes.
DTYPE_STEPS = (
    ("torch.tensor([1., 2., 3.])", lambda: torch.tensor([1.0, 2.0, 3.0])),
    ("torch.tensor([1, 2, 3])", lambda: torch.tensor([1, 2, 3])),
    ("torch.tensor([True, False, True])", lambda: torch.tensor([True, False, True])),
)
RANK4 = ("torch.zeros(2, 2, 3, 4)", lambda: torch.zeros(2, 2, 3, 4))


def t01_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    tensors = [make() for _, _, make in STEPS]
    rank4 = RANK4[1]()
    typed = [make() for _, make in DTYPE_STEPS]
    return {
        "tensors": tensors,
        "shapes": [tuple(t.shape) for t in tensors],
        "ndims": [t.ndim for t in tensors],
        "numels": [t.numel() for t in tensors],
        "rank4": rank4,
        "rank4_shape": tuple(rank4.shape),
        "rank4_ndim": rank4.ndim,
        "typed": typed,
        "dtypes": [str(t.dtype).removeprefix("torch.") for t in typed],
        "default_dtype": str(torch.get_default_dtype()).removeprefix("torch."),
        "device": str(tensors[-1].device),
    }


class TensorFilm(Film):
    """The T.01 film: a number grows into a vector, a matrix and a stack."""

    film_id = "t01_tensor"
    title = "T.01  Tensor as an n-dimensional array"

    def construct(self) -> None:
        """Play the film."""
        n = t01_numbers()
        theme = replace(get_theme(), cell_size=0.55, font_size=20, label_size=20)

        def code(text: str, size: float = 24) -> Text:
            return Text(text, font="Monospace", font_size=size, color=theme.text_color)

        def facts(k: int) -> Text:
            return Text(
                f"shape {n['shapes'][k]}   ndim {n['ndims'][k]}   numel {n['numels'][k]}",
                font=theme.font,
                font_size=24,
                color=theme.highlight_color,
            )

        # 1-4. One rank at a time: the code, the grid, and what PyTorch says about it.
        words = (
            "Rank 0 is a single number. It has no dimensions, so its shape is ().",
            "Rank 1 is a row of numbers. One dimension, dim 0, with {numel} elements.",
            "Rank 2 is a table: dim 0 counts rows, dim 1 counts columns.",
            "Rank 3 stacks tables. Each layer is one (3, 4) table; dim 0 picks the layer.",
        )
        shown: VGroup | None = None
        for k, ((name, line, _), say) in enumerate(zip(STEPS, words, strict=True)):
            tensor = n["tensors"][k]
            grid = TensorGrid(tensor, theme=theme).move_to(DOWN * 0.2)
            line_text = code(f"{name} = {line}").to_edge(UP, buff=1.0)
            fact = facts(k).next_to(grid, DOWN, buff=0.5)
            arrows = grid.axis_arrows()
            group = VGroup(line_text, grid, arrows, fact)
            if shown is None:
                self.play(FadeIn(line_text), FadeIn(grid))
            else:
                self.play(ReplacementTransform(shown, group), run_time=1.2)
            if shown is None:
                self.play(FadeIn(arrows), FadeIn(fact))
            self.say(say.format(numel=n["numels"][k]))
            shown = group
            if k == 2:
                self.say(f"numel multiplies the sizes: 2 × 3 = {n['numels'][k]}.")
            if k == 3:
                self.say(f"2 × 3 × 4 = {n['numels'][k]} numbers. ndim counts the dimensions.")
                self.mark_poster()
        assert shown is not None

        # 5. Rank 4 can't be drawn, so show it as a row of rank-3 blocks.
        rank4 = TensorGrid(n["rank4"], show_values=False, theme=theme).move_to(DOWN * 0.2)
        r4_line = code(f"x = {RANK4[0]}").to_edge(UP, buff=1.0)
        r4_fact = Text(
            f"shape {n['rank4_shape']}   ndim {n['rank4_ndim']}",
            font=theme.font,
            font_size=24,
            color=theme.highlight_color,
        ).next_to(rank4, DOWN, buff=0.5)
        self.play(ReplacementTransform(shown, VGroup(r4_line, rank4, r4_fact)), run_time=1.2)
        self.say("Rank 4 can't be drawn in 3-D. Here it is as a row of rank-3 blocks.")
        self.say("That is a way to lay it out, not a picture of four dimensions.")
        self.play(FadeOut(VGroup(r4_line, rank4, r4_fact)))

        # 6. One dtype for every element.
        rows = VGroup()
        for (line, _), tensor, dtype in zip(DTYPE_STEPS, n["typed"], n["dtypes"], strict=True):
            grid = TensorGrid(tensor, theme=theme)
            label = code(line, 22)
            tag = Text(dtype, font=theme.font, font_size=24, color=theme.dtype_color(tensor.dtype))
            row = VGroup(label, grid, tag).arrange(RIGHT, buff=0.5)
            rows.add(row)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.55).move_to(UP * 0.3)
        for row in rows:
            self.play(FadeIn(row, shift=RIGHT * 0.2))
        self.say(
            f"Every element shares one dtype. Python floats give {n['default_dtype']}, "
            f"ints give {n['dtypes'][1]}."
        )
        self.say("The colour shows the dtype: blue for float, green for int, purple for bool.")
        self.play(FadeOut(rows))

        # 7. The whole thing in code.
        lines = VGroup(
            *(
                code(f"{name}.ndim  # {ndim}", 26)
                for (name, _, _), ndim in zip(STEPS, n["ndims"], strict=True)
            ),
            code(f"C.dtype  # {n['dtypes'][0]}", 26),
            code(f"C.device # {n['device']}", 26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        lines.move_to(UP * 0.4 + LEFT * 0.5)
        self.play(FadeIn(lines, shift=DOWN * 0.2))
        self.say(f"ndim gives the rank. All elements also share one device, here {n['device']}.")
        self.wait(1)
