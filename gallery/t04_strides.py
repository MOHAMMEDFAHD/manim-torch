"""T.04 Strides and memory layout.

A tensor is a block of memory plus a map from indices to addresses: the
element at (i0, i1, i2) lives at offset + i0*s0 + i1*s1 + i2*s2.

Render it with:

    manim -qm gallery/t04_strides.py StridesFilm
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Brace,
    Create,
    FadeIn,
    FadeOut,
    Line,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import MemoryRibbon, ShapeBadge, TensorGrid, get_theme
from manim_torch.core.format import fmt
from manim_torch.core.storage import storage_map, storage_values

INDEX = (1, 2, 3)


def t04_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.arange(24).reshape(2, 3, 4)
    strides = x.stride()
    offset = x.storage_offset()
    terms = [i * s for i, s in zip(INDEX, strides, strict=True)]
    running = [offset + sum(terms[: k + 1]) for k in range(len(terms))]
    # How many elements sit to the right of each dimension: what each stride
    # counts when the tensor is contiguous.
    blocks = [math.prod(x.shape[k + 1 :]) for k in range(x.dim())]

    y = torch.arange(12).reshape(1, 3, 2, 2)
    y_cl = y.contiguous(memory_format=torch.channels_last)
    return {
        "x": x,
        "strides": strides,
        "offset": offset,
        "terms": terms,
        "running": running,
        "address": storage_map(x).address(*INDEX),
        "value": x[INDEX].item(),
        "blocks": blocks,
        "y": y,
        "y_cl": y_cl,
        "y_cl_storage": storage_values(y_cl).tolist(),
    }


class StridesFilm(Film):
    """The T.04 film: find x[1, 2, 3] in memory, then see channels_last."""

    film_id = "t04_strides"
    title = "T.04  Strides and memory layout"

    def construct(self) -> None:
        """Play the film."""
        n = t04_numbers()
        theme = replace(get_theme(), cell_size=0.45, font_size=20, label_size=18)
        x = n["x"]

        # 1. The grid and the memory behind it.
        grid = TensorGrid(x, layers="side_by_side", theme=theme).move_to(UP * 1.3)
        ribbon = MemoryRibbon(x, theme=theme).move_to(DOWN * 1.45)
        self.say("A tensor is a block of memory plus a map from indices to addresses.")
        self.play(Create(grid), Create(ribbon.cells), run_time=2)
        self.play(FadeIn(ribbon.pointer))
        self.say("x = torch.arange(24).reshape(2, 3, 4): 24 numbers in one row of memory.")

        # 2. The formula and the strides.
        badge = ShapeBadge(x, theme=theme).next_to(grid, UP, buff=0.35)
        self.play(FadeIn(badge))
        s0, s1, s2 = n["strides"]
        formula = Text(
            f"address = offset + i₀·{s0} + i₁·{s1} + i₂·{s2}",
            font=theme.font,
            font_size=26,
            color=theme.text_color,
        ).move_to(DOWN * 0.05 + LEFT * 1.0)
        self.say(
            f"Its strides are {n['strides']}: how far to jump in memory for +1 along each dim."
        )
        self.play(Write(formula))

        # 3. Find x[1, 2, 3] by three jumps.
        i0, i1, i2 = INDEX
        cell = grid.cell(*INDEX)
        self.say(f"Where is x[{i0}, {i1}, {i2}]? Start at the offset, {n['offset']}.")
        self.play(grid.highlight(*INDEX))
        sum_text = Text(
            str(n["offset"]), font=theme.font, font_size=26, color=theme.highlight_color
        )
        sum_text.next_to(formula, DOWN, buff=0.2)
        self.play(FadeIn(sum_text))
        written = str(n["offset"])
        for k, (i, s, at) in enumerate(zip(INDEX, n["strides"], n["running"], strict=True)):
            written += f" + {i}·{s}"
            new_sum = Text(written, font=theme.font, font_size=26, color=theme.highlight_color)
            new_sum.move_to(sum_text)
            self.play(FadeOut(sum_text), FadeIn(new_sum), ribbon.pointer_to(at), run_time=1.2)
            self.say(f"Dim {k}: index {i} times stride {s} moves {i * s} cells, to address {at}.")
            sum_text = new_sum
        final = Text(
            f"{written} = {n['address']}",
            font=theme.font,
            font_size=26,
            color=theme.highlight_color,
        ).move_to(sum_text)
        wire = Line(
            cell.square.get_bottom(),
            ribbon.cell(n["address"]).square.get_top(),
            color=theme.highlight_color,
            stroke_width=4,
        )
        self.play(FadeOut(sum_text), FadeIn(final), Create(wire))
        self.say(f"x[{i0}, {i1}, {i2}] is {fmt(n['value'])}, stored at address {n['address']}.")
        self.mark_poster()

        # 4. What each stride counts.
        # The formula has done its job; clear the space above the ribbon.
        self.play(FadeOut(wire), FadeOut(final), FadeOut(formula), FadeOut(ribbon.pointer))
        names = ["one 3×4 layer", "one row of 4", "one element"]
        for k, (stride, block, name) in enumerate(
            zip(n["strides"], n["blocks"], names, strict=True)
        ):
            cells = VGroup(*(ribbon.cell(a).square for a in range(block)))
            brace = Brace(cells, UP, buff=0.08, color=theme.highlight_color)
            label = Text(
                f"s{k} = {stride}: {name}", font=theme.font, font_size=20, color=theme.text_color
            ).next_to(brace, UP, buff=0.08)
            self.play(FadeIn(brace), FadeIn(label))
            self.say(f"Stride {stride} is the size of everything to the right of dim {k}: {name}.")
            self.play(FadeOut(brace), FadeOut(label))

        # 5. Same tensor, another layout: channels_last.
        self.play(*(FadeOut(m) for m in (grid, ribbon.cells, badge)))
        y, y_cl = n["y"], n["y_cl"]
        state = {"t": y}
        y_grid = TensorGrid(y, layers="side_by_side", theme=theme).move_to(UP * 1.3)
        y_badge = ShapeBadge(lambda: state["t"], theme=theme).next_to(y_grid, UP, buff=0.4)
        nchw = MemoryRibbon(y, theme=theme).move_to(DOWN * 1.2)
        nchw_name = Text("NCHW memory", font=theme.font, font_size=20, color=theme.muted_text_color)
        nchw_name.next_to(nchw.cells, LEFT, buff=0.3)
        self.say("An image tensor, shape (1, 3, 2, 2): one picture, 3 channels, 2×2 pixels.")
        self.play(FadeIn(y_grid), FadeIn(y_badge), FadeIn(nchw.cells), FadeIn(nchw_name))

        cl = MemoryRibbon(y_cl, theme=theme).move_to(DOWN * 2.35)
        cl_name = Text(
            "channels_last memory", font=theme.font, font_size=20, color=theme.muted_text_color
        )
        cl_name.next_to(cl.cells, LEFT, buff=0.3)
        state["t"] = y_cl
        self.play(FadeIn(cl.cells), FadeIn(cl_name), run_time=1.5)
        self.say("channels_last keeps the 3 channels of each pixel next to each other.")
        self.say("Same values, same shape. Only the strides and the memory order change.")

        # 6. The code.
        self.play(
            *(FadeOut(m) for m in (y_grid, y_badge, nchw.cells, nchw_name, cl.cells, cl_name))
        )
        code = VGroup(
            Text(f"x.stride()       # {tuple(x.stride())}", font="Monospace", font_size=26),
            Text(f"x.storage_offset()  # {x.storage_offset()}", font="Monospace", font_size=26),
            Text(f"y_cl.stride()    # {tuple(y_cl.stride())}", font="Monospace", font_size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        code.set_color(theme.text_color)
        self.play(FadeIn(code, shift=RIGHT * 0.2))
        self.say("In code, stride() gives the map and storage_offset() gives where it starts.")
        self.wait(1)
