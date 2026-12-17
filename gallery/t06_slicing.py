"""T.06 Basic indexing and slicing.

Goal: a slice start:stop:step doesn't copy anything. It is a view: a new
start (the storage offset) and a new stride over the same memory. y =
x[2:9:3] starts at address 2 and hops 3 cells at a time, so it reads
addresses 2, 5 and 8. An integer index removes an axis; None adds one.

Misunderstanding it corrects: that a slice is a copy. Writing -1 into y[0]
changes x[2], because they are the same cell. Use .clone() when you need
your own copy.

Steps: a ribbon of ten cells; the pointer at offset 2, hopping 3 to 5 and
8; the view lifted above the ribbon, wired to its cells, with its stride
and offset; the write that shows up in x; negative steps, which PyTorch
refuses, and flip, which copies; integer indices, None and narrow on a
3 x 4 grid; inputs and targets for next-token prediction as two views.

Design choices: storage cells the view reads are bright, the rest dim. The
pointer is yellow, the wires blue, the written value vermilion.

Limits: advanced indexing with tensors of indices is T.07. Ellipsis (...)
is mentioned but not drawn.

Sources: PyTorch docs for ``torch.Tensor.__getitem__``,
``torch.Tensor.stride``, ``torch.Tensor.storage_offset``,
``torch.narrow``, ``torch.select`` and ``torch.flip``; PyTorch notes,
"Tensor Views". Encyclopedia entry T.06.

Render it with:

    manim -qm gallery/t06_slicing.py SlicingFilm
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    CurvedArrow,
    FadeIn,
    FadeOut,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import CodeLines, MemoryRibbon, TensorGrid, ViewLink, get_theme

START, STOP, STEP = 2, 9, 3
WRITE = -1


def t06_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.arange(10)
    y = x[START:STOP:STEP]
    shared = y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    written = torch.arange(10)
    view = written[START:STOP:STEP]
    view[0] = WRITE
    try:
        x[::-1]
        backwards = ""
    except ValueError as e:
        backwards = str(e)
    flipped = x.flip(0)
    m = torch.arange(12).reshape(3, 4)
    tokens = torch.arange(12).reshape(2, 6)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    return {
        "x": x,
        "y": y,
        "y_stride": y.stride(),
        "y_offset": y.storage_offset(),
        "count": math.ceil((STOP - START) / STEP),
        "shared": shared,
        "written": written,
        "x2_after": int(written[START]),
        "backwards": backwards,
        "flipped": flipped,
        "flip_shared": flipped.untyped_storage().data_ptr() == x.untyped_storage().data_ptr(),
        "m": m,
        "row_shape": tuple(m[1].shape),
        "row_stride": m[1].stride(),
        "row_offset": m[1].storage_offset(),
        "col": m[:, 1],
        "col_stride": m[:, 1].stride(),
        "col_offset": m[:, 1].storage_offset(),
        "none_shape": tuple(m[:, None].shape),
        "narrow": m.narrow(1, 1, 2),
        "tokens": tokens,
        "inputs": inputs,
        "targets": targets,
        "io_offsets": (inputs.storage_offset(), targets.storage_offset()),
        "io_shared": inputs.untyped_storage().data_ptr() == targets.untyped_storage().data_ptr(),
    }


class SlicingFilm(Film):
    """The T.06 film: a slice is a start and a stride, not a copy."""

    film_id = "t06_slicing"
    title = "T.06  Basic indexing and slicing"

    def construct(self) -> None:
        """Play the film."""
        self.n = t06_numbers()
        self.theme = get_theme()
        self.promise()
        self.hops()
        self.lifted()
        self.write_through()
        self.backwards()
        self.two_d()
        self.next_token()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def ribbon(self, tensor: torch.Tensor, pointer: bool = True) -> MemoryRibbon:
        """The storage behind tensor, along the bottom."""
        r = MemoryRibbon(tensor, theme=self.theme)
        if not pointer:
            r.remove(r.pointer)
        return r.move_to(DOWN * 1.3)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A slice moves no numbers.", 30),
            self.words(
                "It is a start and a step over the same memory.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("x[2:9:3] picks every third number. Where it reads them from is the whole story.")
        self.play(FadeOut(lines))

    # 1 and 2. The hops.
    def hops(self) -> None:
        """Storyboard 1 and 2: the pointer starts at 2 and hops by 3."""
        n, t = self.n, self.theme
        whole = self.ribbon(n["x"], pointer=False)
        code = self.mono("x = torch.arange(10)", 24).move_to(UP * 2.2)
        self.play(FadeIn(code), FadeIn(whole))
        self.say(
            "x holds the numbers 0 to 9, one after another in memory. Under each, its address."
        )
        y = n["y"]
        new_code = self.mono(f"y = x[{START}:{STOP}:{STEP}]", 24).move_to(code)
        view = self.ribbon(y)
        self.play(ReplacementTransform(code, new_code), FadeIn(view), FadeOut(whole))
        self.say(f"Now slice it. y starts at {START}: the arrow points at address {START}.")
        addresses = [START + k * STEP for k in range(len(y))]
        hops = VGroup()
        for a, b in pairwise(addresses):
            arc = CurvedArrow(
                view.cell(a).get_top() + UP * 0.05,
                view.cell(b).get_top() + UP * 0.05,
                angle=-1.2,
                color=t.highlight_color,
                stroke_width=3,
            )
            plus = self.mono(f"+{STEP}", 20, t.highlight_color).next_to(arc, UP, buff=0.05)
            hops.add(VGroup(arc, plus))
            self.play(FadeIn(hops[-1]), view.pointer_to(b), run_time=0.8)
        self.say(
            f"Then it hops {STEP} cells at a time: {addresses[0]}, {addresses[1]}, {addresses[2]}."
        )
        self.say(
            f"It stops before {STOP}: ceil(({STOP} - {START}) / {STEP}) = {n['count']} values."
        )
        self.play(view.pointer_to(START), FadeOut(hops))
        self.say("The cells y skips are dimmed. They are still x's; y just never reads them.")
        self.view_ribbon, self.code = view, new_code

    # 3. The view, lifted.
    def lifted(self) -> None:
        """Storyboard 3: the view wired to the cells it reads."""
        n, t = self.n, self.theme
        grid = TensorGrid(n["y"], theme=t).move_to(UP * 1.0)
        link = ViewLink(grid, self.view_ribbon, theme=t)
        facts = (
            VGroup(
                self.mono(f"y.stride()         = {n['y_stride']}", 22),
                self.mono(f"y.storage_offset() = {n['y_offset']}", 22),
                self.mono(f"same memory as x: {n['shared']}", 22, t.highlight_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.25)
            .move_to(RIGHT * 4.2 + UP * 1.2)
        )
        self.play(FadeOut(self.code), FadeIn(grid))
        self.play(FadeIn(link))
        self.say("Here is y as a tensor. Each wire shows which cell of x's memory it reads.")
        self.play(FadeIn(facts[:2]))
        self.say(
            f"PyTorch keeps two numbers for it: stride {n['y_stride']}, offset {n['y_offset']}."
        )
        self.play(FadeIn(facts[2]))
        self.say("No new memory. y is a view of x.")
        self.mark_poster()
        self.grid, self.link, self.facts = grid, link, facts

    # 4. Writing through the view.
    def write_through(self) -> None:
        """Storyboard 4 and the misconception: a slice is not a copy."""
        n, t = self.n, self.theme
        red = t.error_color
        self.play(FadeOut(self.facts))
        self.say("A common belief: a slice is a copy, so changing it leaves x alone.")
        code = self.mono(f"y[0] = {WRITE}", 24, red).move_to(RIGHT * 4.2 + UP * 1.2)
        self.play(FadeIn(code))
        after_y = n["written"][START:STOP:STEP]
        new_grid = TensorGrid(after_y, theme=t).move_to(self.grid)
        new_ribbon = self.ribbon(n["written"]).move_to(self.view_ribbon)
        for cell in (new_grid.cell(0).label, new_ribbon.cell(START).label):
            cell.set_color(red)
        self.play(
            ReplacementTransform(self.grid.cell(0).label, new_grid.cell(0).label),
            run_time=0.8,
        )
        self.play(
            ReplacementTransform(self.view_ribbon.cell(START).label, new_ribbon.cell(START).label),
            run_time=0.8,
        )
        box = SurroundingRectangle(self.view_ribbon.cell(START), color=red, buff=0.06)
        result = self.mono(f"x[{START}] is now {n['x2_after']}", 24, red).next_to(
            code, DOWN, buff=0.3
        )
        self.play(FadeIn(box), FadeIn(result))
        self.say(f"Write {WRITE} into y[0], and x[{START}] changes too. It is the same cell.")
        self.say("A slice is a view. When you need your own copy, call .clone().")
        self.clear()

    def backwards(self) -> None:
        """Edge case: no negative steps; flip copies."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "x[::-1]",
            f"# ValueError: {n['backwards']}",
            "x.flip(0)",
            f"# same memory as x: {n['flip_shared']}",
            colors={1: t.error_color, 3: t.highlight_color},
            font_size=22,
        ).move_to(UP * 1.6)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: in NumPy, x[::-1] reverses an array as a view. PyTorch refuses.")
        flipped = self.ribbon(n["flipped"], pointer=False)
        self.play(FadeIn(rows[2:]), FadeIn(flipped))
        self.say("x.flip(0) reverses instead. It writes a new storage: a copy, not a view.")
        self.clear()

    def two_d(self) -> None:
        """Integer indices, None and narrow on a 3 x 4 grid."""
        n, t = self.n, self.theme
        m = n["m"]
        grid = TensorGrid(m, theme=t)
        rows = CodeLines(
            "M = torch.arange(12).reshape(3, 4)",
            f"M[1]       shape {n['row_shape']}  stride {n['row_stride']}  "
            f"offset {n['row_offset']}",
            f"M[:, 1]    {n['col'].tolist()}   stride {n['col_stride']}   offset {n['col_offset']}",
            f"M[:, None] shape {n['none_shape']}   # a new axis of size 1",
            f"M.narrow(1, 1, 2) == M[:, 1:3]   # {n['narrow'].tolist()}",
            colors={1: t.highlight_color, 2: t.forward_color},
            font_size=18,
        )
        VGroup(grid, rows).arrange(RIGHT, buff=0.7).move_to(UP * 0.4)

        def box(cells: list[tuple[int, int]], color: str) -> SurroundingRectangle:
            group = VGroup(*(grid.cell(*c) for c in cells))
            return SurroundingRectangle(group, color=color, buff=0.06, stroke_width=4)

        self.play(FadeIn(grid), FadeIn(rows[0]))
        self.say("In more dimensions, each axis gets its own index.")
        self.play(Create(box([(1, j) for j in range(4)], t.highlight_color)), FadeIn(rows[1]))
        self.say("An integer picks one row and removes that axis: M[1] has shape (4,).")
        self.play(Create(box([(i, 1) for i in range(3)], t.forward_color)), FadeIn(rows[2]))
        self.say(f"A column hops a whole row: stride {n['col_stride']}, offset {n['col_offset']}.")
        self.play(FadeIn(rows[3:]))
        self.say("None adds an axis of size 1. narrow is a slice written as a function call.")
        self.clear()

    def next_token(self) -> None:
        """A deep-learning use: inputs and targets as two views."""
        n, t = self.n, self.theme
        tokens = TensorGrid(n["tokens"], theme=t).move_to(UP * 1.4)
        rows = CodeLines(
            "inputs  = tokens[:, :-1]    # all but the last (yellow)",
            "targets = tokens[:, 1:]     # all but the first (blue)",
            f"storage offsets: {n['io_offsets']}     same memory: {n['io_shared']}",
            colors={2: t.highlight_color},
            font_size=21,
        ).move_to(DOWN * 1.2)
        self.play(FadeIn(tokens))
        self.say("In deep learning: a language model learns to predict each next token.")
        cols = n["tokens"].shape[1]

        def window(first: int, color: str, buff: float) -> SurroundingRectangle:
            cells = [tokens.cell(i, j) for i in range(2) for j in range(first, first + cols - 1)]
            return SurroundingRectangle(VGroup(*cells), color=color, buff=buff, stroke_width=4)

        self.play(FadeIn(rows[0]), Create(window(0, t.highlight_color, 0.06)))
        self.play(FadeIn(rows[1]), Create(window(1, t.forward_color, 0.14)))
        self.say("The inputs are the tokens without the last; the targets, without the first.")
        self.play(FadeIn(rows[2]))
        self.say("Two slices, offsets 0 and 1, one memory. Building them costs nothing.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("x[a:b:c] starts at a, hops c, stops before b", 26),
            self.words("a slice is a view: new offset and stride, same memory", 26),
            self.words("an integer removes an axis; None adds one", 26),
            self.words("no negative steps: flip makes a copy", 26),
            self.words(
                "writing into a slice writes into the original: .clone() to copy",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("A slice is a way of reading, not a new tensor.")
        self.wait(1)
