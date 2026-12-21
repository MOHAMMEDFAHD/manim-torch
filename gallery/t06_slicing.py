"""T.06 Basic indexing and slicing.

Goal: a slice start:stop:step doesn't copy anything. It is a view: a new
start (the storage offset) and a new stride over the same memory. y =
x[2:9:3] starts at address 2 and hops 3 cells at a time, so it reads
addresses 2, 5 and 8: offset a * s, stride c * s, and ceil((b - a) / c)
values. An integer index removes an axis; None adds one.

Misunderstanding it corrects: that a slice is a copy. Writing -1 into y[0]
changes x[2], because they are the same cell. Use .clone() when you need
your own copy.

Steps: a ribbon of ten cells; the pointer at offset 2, hopping 3 to 5 and
8, with the count worked out; the view lifted above the ribbon, wired to
its cells, with its stride and offset, and a clone beside it; the write
that shows up in x, and a slice assigned all at once; left-out parts,
negative indices, a stop past the end and an empty slice; negative steps,
which PyTorch refuses, and flip, which copies; integer indices, None and
narrow on a 3 x 4 grid, and the address of one element of a 2-D slice
worked out by hand; inputs and targets for next-token prediction, and the
last time step of a batch of sequences.

Design choices: storage cells the view reads are bright, the rest dim. The
pointer is yellow, the wires blue, the written value vermilion.

Limits: advanced indexing with tensors of indices is T.07. Ellipsis (...)
is shown in code only.

Sources: PyTorch docs for ``torch.Tensor.__getitem__``,
``torch.Tensor.stride``, ``torch.Tensor.storage_offset``,
``torch.narrow``, ``torch.select``, ``torch.Tensor.clone`` and
``torch.flip``; PyTorch notes, "Tensor Views". Encyclopedia entry T.06,
https://deepmanim.org/concepts/t06.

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
# Slices shown on the ribbon: (code, start, stop, step).
PARTS = [("x[3:]", 3, None, 1), ("x[:4]", None, 4, 1), ("x[::2]", None, None, 2)]


def same_memory(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when two tensors read the same storage."""
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def t06_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.arange(10)
    y = x[START:STOP:STEP]
    written = torch.arange(10)
    view = written[START:STOP:STEP]
    view[0] = WRITE
    zeroed = torch.arange(10)
    zeroed[2:5] = 0
    clone = y.clone()
    try:
        x[::-1]
        backwards = ""
    except ValueError as e:
        backwards = str(e)
    flipped = x.flip(0)
    parts = {}
    for code, a, b, c in PARTS:
        s = x[a:b:c]
        parts[code] = {"values": s.tolist(), "stride": s.stride(), "offset": s.storage_offset()}
    tail = x[-3:]
    m = torch.arange(12).reshape(3, 4)
    sub = m[1:, ::2]
    t3 = torch.arange(24).reshape(2, 3, 4)
    tokens = torch.arange(12).reshape(2, 6)
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    hidden = torch.zeros(2, 5, 3)
    last = hidden[:, -1, :]
    return {
        "x": x,
        "y": y,
        "y_stride": y.stride(),
        "y_offset": y.storage_offset(),
        "y_contiguous": y.is_contiguous(),
        "count": math.ceil((STOP - START) / STEP),
        "shared": same_memory(x, y),
        "written": written,
        "x2_after": int(written[START]),
        "zeroed": zeroed.tolist(),
        "clone_stride": clone.stride(),
        "clone_contiguous": clone.is_contiguous(),
        "clone_shared": same_memory(x, clone),
        "parts": parts,
        "tail": tail.tolist(),
        "tail_offset": tail.storage_offset(),
        "last_value": int(x[-1]),
        "last_shape": tuple(x[-1].shape),
        "past_end": x[5:100].tolist(),
        "empty_shape": tuple(x[7:3].shape),
        "backwards": backwards,
        "flipped": flipped,
        "flip_shared": same_memory(x, flipped),
        "m": m,
        "row_shape": tuple(m[1].shape),
        "row_stride": m[1].stride(),
        "row_offset": m[1].storage_offset(),
        "col": m[:, 1],
        "col_stride": m[:, 1].stride(),
        "col_offset": m[:, 1].storage_offset(),
        "none_shape": tuple(m[:, None].shape),
        "narrow": m.narrow(1, 1, 2),
        "select": m.select(0, 1).tolist(),
        "sub": sub,
        "sub_stride": sub.stride(),
        "sub_offset": sub.storage_offset(),
        "sub11": int(sub[1, 1]),
        "sub11_address": sub.storage_offset() + sub.stride(0) + sub.stride(1),
        "ellipsis_shape": tuple(t3[..., 1].shape),
        "ellipsis_same": bool(torch.equal(t3[..., 1], t3[:, :, 1])),
        "tokens": tokens,
        "inputs": inputs,
        "targets": targets,
        "io_offsets": (inputs.storage_offset(), targets.storage_offset()),
        "io_shared": same_memory(inputs, targets),
        "last_step_shape": tuple(last.shape),
        "last_step_offset": last.storage_offset(),
        "last_step_shared": same_memory(hidden, last),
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
        self.defaults()
        self.backwards()
        self.two_d()
        self.address_by_hand()
        self.deep_learning()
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

    def pick(self, ribbon: MemoryRibbon, addresses: list[int], color: str) -> VGroup:
        """A box around each ribbon cell in addresses."""
        return VGroup(
            *(
                SurroundingRectangle(ribbon.cell(a), color=color, buff=0.05, stroke_width=4)
                for a in addresses
            )
        )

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
        self.say("Batches, time steps, channels, the last token: you slice tensors all day.")
        self.say("x[2:9:3] picks every third number. Where it reads them from is the whole story.")
        self.say("By the end you will know when a slice shares memory, and when that bites.")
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
        self.say("Now slice it: start at 2, stop before 9, step 3.")
        self.say(f"y starts at {START}: the arrow points at address {START}.")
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
        count = self.mono(
            f"count = ceil(({STOP} - {START}) / {STEP}) = ceil(7 / 3) = {n['count']}",
            20,
            t.highlight_color,
        ).next_to(new_code, DOWN, buff=0.3)
        self.play(FadeIn(count))
        self.say(
            f"How many values? The distance, 7, divided by the step, rounded up: {n['count']}."
        )
        self.say("The next hop, to 11, would pass the stop, so y ends at 8.")
        self.play(view.pointer_to(START), FadeOut(hops), FadeOut(count))
        self.say("The cells y skips are dimmed. They are still x's; y just never reads them.")
        self.view_ribbon, self.code = view, new_code

    # 3. The view, lifted.
    def lifted(self) -> None:
        """Storyboard 3: the view wired to the cells it reads, and a clone."""
        n, t = self.n, self.theme
        grid = TensorGrid(n["y"], theme=t).move_to(UP * 1.0)
        link = ViewLink(grid, self.view_ribbon, theme=t)
        facts = (
            VGroup(
                self.mono(f"y.stride()         = {n['y_stride']}", 21),
                self.mono(f"y.storage_offset() = {n['y_offset']}", 21),
                self.mono(f"same memory as x:    {n['shared']}", 21, t.highlight_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.22)
            .move_to(RIGHT * 4.2 + UP * 1.2)
        )
        self.play(FadeOut(self.code), FadeIn(grid))
        self.play(FadeIn(link))
        self.say("Here is y as a tensor. Each wire shows which cell of x's memory it reads.")
        self.play(FadeIn(facts[:2]))
        self.say(
            f"PyTorch keeps two numbers for it: stride {n['y_stride']}, offset {n['y_offset']}."
        )
        self.say("The offset is where it starts. The stride is how far it hops.")
        self.play(FadeIn(facts[2]))
        self.say("No new memory. y is a view of x.")
        self.mark_poster()
        clone = (
            VGroup(
                self.mono("c = y.clone()", 21, t.forward_color),
                self.mono(f"c.stride() = {n['clone_stride']}", 21),
                self.mono(f"same memory as x: {n['clone_shared']}", 21),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.22)
            .move_to(LEFT * 4.3 + UP * 1.2)
        )
        self.play(FadeIn(clone))
        self.say(f"A clone is different: three numbers of its own, stride {n['clone_stride']}.")
        self.say("Nothing ties it to x any more. Change it, and x stays the same.")
        self.play(FadeOut(clone))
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
        self.say("Write -1 into the first number of y.")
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
        self.say("No warning, no error. Any change through a slice lands in the original.")
        self.say("A slice is a view. When you need your own copy, call .clone().")
        self.clear()
        x = self.ribbon(n["x"], pointer=False)
        zero = self.ribbon(torch.tensor(n["zeroed"]), pointer=False)
        code = self.mono("x[2:5] = 0", 24, t.highlight_color).move_to(UP * 1.6)
        self.play(FadeIn(x), FadeIn(code))
        self.say("The same rule is useful on purpose. Assign to a slice, and you write into x.")
        marks = self.pick(x, [2, 3, 4], t.highlight_color)
        self.play(Create(marks))
        self.play(
            *(
                ReplacementTransform(x.cell(a).label, zero.cell(a).label)
                for a in range(len(n["zeroed"]))
            ),
            run_time=1.0,
        )
        self.say("Cells 2, 3 and 4 become 0 in place, with no copy of x made.")
        self.clear()

    def defaults(self) -> None:
        """Left-out parts, negative indices, a stop past the end, empty slices."""
        n, t = self.n, self.theme
        ribbon = self.ribbon(n["x"], pointer=False)
        self.play(FadeIn(ribbon))
        self.say("Any part of a slice can be left out. Each has a default.")
        code = None
        marks = None
        for name, a, b, c in PARTS:
            part = n["parts"][name]
            line = self.mono(
                f"{name}  ->  {part['values']}   offset {part['offset']}, stride {part['stride']}",
                20,
            ).move_to(UP * 1.6)
            picked = self.pick(ribbon, list(range(10))[a:b:c], t.highlight_color)
            if code is None:
                self.play(FadeIn(line), Create(picked))
            else:
                self.play(ReplacementTransform(code, line), ReplacementTransform(marks, picked))
            code, marks = line, picked
            if name == "x[3:]":
                self.say("No stop: run to the end. x[3:] starts at offset 3.")
            elif name == "x[:4]":
                self.say("No start: begin at 0. x[:4] is the first four.")
            else:
                self.say("Only a step: every other cell, stride 2, from the start.")
        tail = self.mono(
            f"x[-3:]  ->  {n['tail']}   offset {n['tail_offset']}", 20, t.forward_color
        ).move_to(UP * 1.6)
        picked = self.pick(ribbon, [7, 8, 9], t.forward_color)
        self.play(ReplacementTransform(code, tail), ReplacementTransform(marks, picked))
        self.say(
            f"Negative numbers count from the end. x[-3:] is the last three, at offset "
            f"{n['tail_offset']}."
        )
        self.say(f"x[-1] is {n['last_value']}: one number, a tensor with shape ().")
        edge = CodeLines(
            f"x[5:100]  ->  {n['past_end']}      # a stop past the end is cut",
            f"x[7:3]    ->  []  shape {n['empty_shape']}  # start after stop: empty",
            colors={1: t.error_color},
            font_size=20,
        ).next_to(tail, DOWN, buff=0.3)
        self.play(FadeIn(edge))
        self.say("Edge cases: a stop past the end is quietly cut to the end.")
        self.say("A start after the stop gives an empty tensor. Neither raises an error.")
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
        self.say("A PyTorch stride can't be negative, so there is no view that reads backwards.")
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
            f"M.select(0, 1) == M[1]           # {n['select']}",
            f"T[..., 1]  shape {n['ellipsis_shape']}  # ... fills in the axes",
            colors={1: t.highlight_color, 2: t.forward_color},
            font_size=17,
        )
        VGroup(grid, rows).arrange(RIGHT, buff=0.6).move_to(UP * 0.4)

        def box(cells: list[tuple[int, int]], color: str) -> SurroundingRectangle:
            group = VGroup(*(grid.cell(*c) for c in cells))
            return SurroundingRectangle(group, color=color, buff=0.06, stroke_width=4)

        self.play(FadeIn(grid), FadeIn(rows[0]))
        self.say("In more dimensions, each axis gets its own index, separated by commas.")
        row = box([(1, j) for j in range(4)], t.highlight_color)
        self.play(Create(row), FadeIn(rows[1]))
        self.say(
            "An integer picks one row and removes that axis: M[1] has shape (4,), "
            "and starts at offset 4."
        )
        col = box([(i, 1) for i in range(3)], t.forward_color)
        self.play(Create(col), FadeIn(rows[2]))
        self.say(
            f"A column hops a whole row each time: stride {n['col_stride']}, "
            f"offset {n['col_offset']}. Still a view."
        )
        self.play(FadeIn(rows[3:5]))
        self.say("None adds an axis of size 1. narrow is a slice written as a function call.")
        self.play(FadeIn(rows[5:]))
        self.say(
            "select is the integer index as a call, and ... stands for every axis you didn't name."
        )
        self.clear()

    def address_by_hand(self) -> None:
        """A worked example: one element of a 2-D slice, found by its strides."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        grid = TensorGrid(n["m"], theme=t)
        sub = TensorGrid(n["sub"], theme=t)
        VGroup(grid, sub).arrange(RIGHT, buff=1.6).move_to(UP * 0.9 + LEFT * 1.6)
        names = VGroup(
            self.mono("M", 20).next_to(grid, DOWN, buff=0.25),
            self.mono("V = M[1:, ::2]", 20).next_to(sub, DOWN, buff=0.25),
        )
        self.play(FadeIn(grid), FadeIn(names[0]))
        self.say("Now slice two axes at once: rows from 1 on, every other column.")
        cells = [(1, 0), (1, 2), (2, 0), (2, 2)]
        boxes = VGroup(
            *(SurroundingRectangle(grid.cell(*c), color=t.forward_color, buff=0.04) for c in cells)
        )
        self.play(Create(boxes), FadeIn(sub), FadeIn(names[1]))
        self.say(
            f"V is 2 by 2: {n['sub'].tolist()}. Its strides are {n['sub_stride']}, "
            f"its offset {n['sub_offset']}."
        )
        work = (
            VGroup(
                self.mono("address of V[i, j] = offset + i * 4 + j * 2", 20),
                self.mono(
                    f"V[1, 1]: {n['sub_offset']} + 1 * 4 + 1 * 2 = {n['sub11_address']}",
                    20,
                    yellow,
                ),
                self.mono(f"M holds {n['sub11']} at address {n['sub11_address']}", 20, yellow),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            .to_edge(DOWN, buff=1.4)
        )
        self.play(FadeIn(work[0]))
        self.say(
            "Find V[1, 1] by hand, the way PyTorch does: "
            "the offset, plus each index times its stride."
        )
        marks = VGroup(
            SurroundingRectangle(sub.cell(1, 1), color=yellow, buff=0.05),
            SurroundingRectangle(grid.cell(2, 2), color=yellow, buff=0.05),
        )
        self.play(FadeIn(work[1]), Create(marks))
        self.say(f"4 plus 4 plus 2 is {n['sub11_address']}.")
        self.play(FadeIn(work[2]))
        self.say(
            f"Address {n['sub11_address']} of M holds {n['sub11']}: M[2, 2]. Every slice, "
            "of any rank, is found this way."
        )
        self.clear()

    def deep_learning(self) -> None:
        """Deep-learning uses: next-token targets and the last time step."""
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
        rows = CodeLines(
            "hidden = rnn(x)              # shape (batch 2, steps 5, features 3)",
            "last = hidden[:, -1, :]",
            f"# shape {n['last_step_shape']}, offset {n['last_step_offset']}, "
            f"same memory: {n['last_step_shared']}",
            colors={2: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("Another every-day slice: a sequence model gives one output per time step.")
        self.play(FadeIn(rows[1:]))
        self.say("To classify a whole sequence, you often keep only the last step.")
        self.say("hidden[:, -1, :] picks it: shape (2, 3), offset 12, and no copy.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("x[a:b:c]: offset a, stride c, ceil((b - a) / c) values", 26),
            self.words("a slice is a view: new offset and stride, same memory", 26),
            self.words("an integer removes an axis; None adds one; -1 is the last", 26),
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
