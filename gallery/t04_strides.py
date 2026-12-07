"""T.04 Strides and memory layout.

Goal: memory is one row of numbers. Shape, strides and offset are a rule for
reading it: the element at (i₀, i₁, …) lives at offset + Σ iₖ·sₖ.

Misunderstandings it corrects: that a tensor's memory has rows and layers like
its picture (it is one row, and the shape is only a reading rule); and that
PyTorch strides count bytes, as NumPy's do. PyTorch counts elements.

Steps: a (2, 3, 4) grid and its 24-cell memory; the address formula; finding
x[1, 2, 3] in three jumps; what each stride counts; a slice that starts at
offset 12; a stepped slice that skips cells; overlapping windows with
``as_strided``, which turn a 1-D convolution into a matrix product;
channels_last for images; NumPy's strides in bytes.

Sources: PyTorch docs for ``Tensor.stride``, ``Tensor.storage_offset``,
``Tensor.is_contiguous``, ``torch.as_strided``, ``Tensor.unfold``,
``torch.nn.functional.conv1d``, the memory format tutorial
(``torch.channels_last``) and NumPy's ``ndarray.strides``. Encyclopedia
entry T.04.

Render it with:

    manim -qm gallery/t04_strides.py StridesFilm
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F
from manim import (
    DOWN,
    LEFT,
    UP,
    Brace,
    Create,
    FadeIn,
    FadeOut,
    Line,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import MemoryRibbon, ShapeBadge, TensorGrid, get_theme
from manim_torch.core.format import fmt
from manim_torch.core.storage import storage_map, storage_values

INDEX = (1, 2, 3)
SLICE_INDEX = (2, 3)  # an element of x[1]
WINDOW = 3
KERNEL = (1.0, 0.0, -1.0)


def _shape(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "") + ")"


def _vec(values: Any) -> str:
    return "[" + ", ".join(fmt(v) for v in values) + "]"


def _aligned(rows: list[tuple[str, str]]) -> list[str]:
    """Code lines with their ``#`` comments in one column."""
    width = max(len(call) for call, _ in rows)
    return [f"{call.ljust(width)}  # {note}" for call, note in rows]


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

    s = x[1]
    s_map = storage_map(s)
    e = x[0, :, ::2]
    e_map = storage_map(e)

    r = torch.arange(6.0)
    w = r.as_strided((len(r) - WINDOW + 1, WINDOW), (1, 1))
    kernel = torch.tensor(KERNEL)
    conv = F.conv1d(r.view(1, 1, -1), kernel.view(1, 1, -1)).flatten()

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
        "s": s,
        "s_shape": tuple(s.shape),
        "s_stride": s.stride(),
        "s_offset": s.storage_offset(),
        "s_address": s_map.address(*SLICE_INDEX),
        "s_value": s[SLICE_INDEX].item(),
        "s_bytes_in": s.data_ptr() - x.data_ptr(),
        "element_size": x.element_size(),
        "e": e,
        "e_shape": tuple(e.shape),
        "e_stride": e.stride(),
        "e_contiguous": e.is_contiguous(),
        "e_addresses": list(e_map.used_addresses),
        "r": r,
        "w": w,
        "w_stride": w.stride(),
        "w_rows": w.tolist(),
        "w_map": storage_map(w),
        "w_is_unfold": torch.equal(w, r.unfold(0, WINDOW, 1)),
        "kernel": kernel,
        "windows_out": (w @ kernel).tolist(),
        "conv_out": conv.tolist(),
        "y": y,
        "y_cl": y_cl,
        "y_cl_storage": storage_values(y_cl).tolist(),
        "numpy_strides": x.numpy().strides,
        "bytes_strides": tuple(st * x.element_size() for st in x.stride()),
    }


class StridesFilm(Film):
    """The T.04 film: one row of memory, read many ways."""

    film_id = "t04_strides"
    title = "T.04  Strides and memory layout"

    def construct(self) -> None:
        """Play the film."""
        n = t04_numbers()
        theme = replace(get_theme(), cell_size=0.45, font_size=20, label_size=18)
        focus = theme.highlight_color
        x = n["x"]

        def code(text: str, size: float = 22) -> Text:
            return Text(text, font="Monospace", font_size=size, color=theme.text_color)

        def words(text: str, size: float = 24, color: str | None = None) -> Text:
            return Text(text, font=theme.font, font_size=size, color=color or theme.text_color)

        # 0. The promise.
        promise = VGroup(
            words("Memory is one row of numbers.", 32),
            words("Shape, strides and offset are a rule for reading it.", 26, focus),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(promise))
        self.say("This film finds elements in memory, then reads the same memory other ways.")
        self.play(FadeOut(promise))

        # 1. The grid and the memory behind it.
        grid = TensorGrid(x, layers="side_by_side", theme=theme).move_to(UP * 1.3)
        ribbon = MemoryRibbon(x, theme=theme).move_to(DOWN * 1.45)
        self.play(Create(grid), Create(ribbon.cells), run_time=2)
        self.play(FadeIn(ribbon.pointer))
        self.say("x = torch.arange(24).reshape(2, 3, 4). The picture has layers and rows.")
        self.say("The memory has neither: 24 numbers in one row, addresses 0 to 23.")

        # 2. The formula and the strides.
        badge = ShapeBadge(x, theme=theme).next_to(grid, UP, buff=0.35)
        self.play(FadeIn(badge))
        s0, s1, s2 = n["strides"]
        formula = words(f"address = offset + i₀·{s0} + i₁·{s1} + i₂·{s2}", 26).move_to(
            DOWN * 0.05 + LEFT * 1.0
        )
        self.play(Write(formula))
        self.say(
            f"Its strides are {n['strides']}: how far to jump in memory for +1 along each dim."
        )

        # 3. Find x[1, 2, 3] by three jumps.
        i0, i1, i2 = INDEX
        cell = grid.cell(*INDEX)
        self.play(grid.highlight(*INDEX))
        self.say(f"Where is x[{i0}, {i1}, {i2}]? Start at the offset, {n['offset']}.")
        sum_text = words(str(n["offset"]), 26, focus).next_to(formula, DOWN, buff=0.2)
        self.play(FadeIn(sum_text))
        written = str(n["offset"])
        for k, (i, s, at) in enumerate(zip(INDEX, n["strides"], n["running"], strict=True)):
            written += f" + {i}·{s}"
            new_sum = words(written, 26, focus).move_to(sum_text)
            self.play(FadeOut(sum_text), FadeIn(new_sum), ribbon.pointer_to(at), run_time=1.2)
            self.say(f"Dim {k}: index {i} times stride {s} moves {i * s} cells, to address {at}.")
            sum_text = new_sum
        final = words(f"{written} = {n['address']}", 26, focus).move_to(sum_text)
        wire = Line(
            cell.square.get_bottom(),
            ribbon.cell(n["address"]).square.get_top(),
            color=focus,
            stroke_width=4,
        )
        self.play(FadeOut(sum_text), FadeIn(final), Create(wire))
        self.say(f"x[{i0}, {i1}, {i2}] is {fmt(n['value'])}, stored at address {n['address']}.")
        self.mark_poster()

        # 4. What each stride counts.
        self.play(FadeOut(wire), FadeOut(final), FadeOut(formula), FadeOut(ribbon.pointer))
        names = ["one 3×4 layer", "one row of 4", "one element"]
        for k, (stride, block, name) in enumerate(
            zip(n["strides"], n["blocks"], names, strict=True)
        ):
            cells = VGroup(*(ribbon.cell(a).square for a in range(block)))
            brace = Brace(cells, UP, buff=0.08, color=focus)
            label = words(f"s{k} = {stride}: {name}", 20).next_to(brace, UP, buff=0.08)
            self.play(FadeIn(brace), FadeIn(label))
            self.say(f"Stride {stride} is the size of everything to the right of dim {k}: {name}.")
            self.play(FadeOut(brace), FadeOut(label))

        # 5. A slice starts later in the same memory.
        self.play(FadeOut(grid), FadeOut(badge))
        s_rows = VGroup(
            code("s = x[1]"),
            words(
                f"shape {_shape(n['s_shape'])}   stride {n['s_stride']}   offset {n['s_offset']}",
                24,
                focus,
            ),
            code(f"s.data_ptr() - x.data_ptr()  # {n['s_bytes_in']} bytes"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        s_rows.move_to(UP * 1.6)
        used = VGroup(*(ribbon.cell(a).square for a in range(n["s_offset"], 24)))
        s_box = SurroundingRectangle(used, color=focus, buff=0.06)
        self.play(FadeIn(s_rows[0]))
        self.play(Create(s_box), FadeIn(s_rows[1]))
        self.say(f"x[1] is a view. It reads the same memory, starting at offset {n['s_offset']}.")
        self.play(FadeIn(s_rows[2]))
        self.say(
            f"{n['s_offset']} elements of {n['element_size']} bytes: "
            f"{n['s_bytes_in']} bytes in. Nothing was copied."
        )
        a, b = SLICE_INDEX
        s_sum = words(
            f"s[{a}, {b}]: {n['s_offset']} + {a}·{n['s_stride'][0]} + {b}·{n['s_stride'][1]}"
            f" = {n['s_address']}",
            24,
            focus,
        ).next_to(s_rows, DOWN, buff=0.35)
        self.play(FadeIn(s_sum), FadeIn(ribbon.pointer), ribbon.pointer_to(n["s_address"]))
        self.say(
            f"The same formula, with offset {n['s_offset']}. s[{a}, {b}] is address "
            f"{n['s_address']}, value {fmt(n['s_value'])}."
        )
        self.play(FadeOut(VGroup(s_rows, s_sum, s_box)), FadeOut(ribbon.pointer))

        # 6. A stepped slice skips cells.
        e_rows = VGroup(
            code("e = x[0, :, ::2]"),
            words(
                f"shape {_shape(n['e_shape'])}   stride {n['e_stride']}   "
                f"contiguous {n['e_contiguous']}",
                24,
                focus,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        e_rows.move_to(UP * 1.6)
        marks = VGroup(
            *(
                SurroundingRectangle(ribbon.cell(addr).square, color=focus, buff=0.03)
                for addr in n["e_addresses"]
            )
        )
        self.play(FadeIn(e_rows[0]))
        self.play(Create(marks), FadeIn(e_rows[1]))
        self.say("Take every other column. The last stride becomes 2: skip a cell each step.")
        self.say(
            f"It reads addresses {', '.join(str(v) for v in n['e_addresses'])}, "
            "with gaps, so it is not contiguous."
        )
        self.play(FadeOut(VGroup(e_rows, marks, ribbon.cells)))

        # 7. Edge case: overlapping windows, and a convolution from them.
        r_line = code(
            f"r = torch.arange(6.)\nw = r.as_strided(size=(4, {WINDOW}), stride=(1, 1))"
        ).to_edge(UP, buff=1.0)
        small = replace(theme, cell_size=0.55, font_size=22)
        r_ribbon = MemoryRibbon(n["r"], theme=small).move_to(DOWN * 2.05)
        r_ribbon.remove(r_ribbon.pointer)
        w_grid = TensorGrid(n["w"], theme=small).move_to(UP * 0.75)
        wires = VGroup(
            *(
                Line(
                    w_grid.cell(*index).square.get_bottom(),
                    r_ribbon.cell(address).square.get_top(),
                    stroke_width=1.5,
                    color=theme.muted_text_color,
                )
                .set_opacity(0.7)
                .set_z_index(-2)
                for index, address in n["w_map"].addresses
            )
        )
        self.play(FadeIn(r_line))
        self.play(FadeIn(r_ribbon), FadeIn(w_grid))
        self.play(Create(wires), run_time=2)
        self.say("Strides can even overlap. Stride 1 on both dims: each row starts one cell later.")
        shared = n["w_map"].elements_at(2)
        rings = VGroup(
            *(SurroundingRectangle(w_grid.cell(*i).square, color=focus, buff=0.03) for i in shared),
            SurroundingRectangle(r_ribbon.cell(2).square, color=focus, buff=0.03),
        )
        self.play(Create(rings))
        self.say(
            f"Memory cell 2 shows up {len(shared)} times. 12 elements, 6 numbers. "
            "Never write into such a view."
        )
        self.play(FadeOut(VGroup(r_line, r_ribbon, w_grid, wires, rings)))

        conv_lines = _aligned(
            [
                (f"w = r.unfold(0, {WINDOW}, 1)", f"the same view: {n['w_is_unfold']}"),
                ("w @ k", _vec(n["windows_out"])),
                ("F.conv1d(r[None, None], k[None, None])", _vec(n["conv_out"])),
            ]
        )
        conv_rows = VGroup(
            code(conv_lines[0]),
            code(f"k = torch.tensor({_vec(KERNEL)})"),
            code(conv_lines[1]),
            code(conv_lines[2]),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        conv_rows.move_to(UP * 0.5)
        self.play(FadeIn(conv_rows[:2]))
        self.say("This is how sliding windows are made. unfold builds exactly this view.")
        self.play(FadeIn(conv_rows[2:]))
        self.say(
            "Dot each window with a kernel and you have a 1-D convolution, "
            "with no copy of the input."
        )
        self.play(FadeOut(conv_rows))

        # 8. Same tensor, another layout: channels_last.
        y, y_cl = n["y"], n["y_cl"]
        state = {"t": y}
        y_grid = TensorGrid(y, layers="side_by_side", theme=theme).move_to(UP * 1.3)
        y_badge = ShapeBadge(lambda: state["t"], theme=theme).next_to(y_grid, UP, buff=0.4)
        nchw = MemoryRibbon(y, theme=theme).move_to(DOWN * 1.0)
        nchw.remove(nchw.pointer)
        nchw_name = words("NCHW memory", 20, theme.muted_text_color)
        nchw_name.next_to(nchw.cells, LEFT, buff=0.3)
        self.play(FadeIn(y_grid), FadeIn(y_badge), FadeIn(nchw), FadeIn(nchw_name))
        self.say("An image tensor, shape (1, 3, 2, 2): one picture, 3 channels, 2×2 pixels.")
        self.say("By default each channel's pixels sit together: all of channel 0, then 1, then 2.")
        cl = MemoryRibbon(y_cl, theme=theme).move_to(DOWN * 2.1)
        cl.remove(cl.pointer)
        cl_name = words("channels_last memory", 20, theme.muted_text_color)
        cl_name.next_to(cl.cells, LEFT, buff=0.3)
        state["t"] = y_cl
        self.play(FadeIn(cl), FadeIn(cl_name), run_time=1.5)
        self.say("channels_last keeps the 3 channels of each pixel next to each other.")
        self.say("Same values, same shape. Only the strides and the memory order change.")
        self.say("Some GPUs run convolutions faster on channels_last.")
        self.play(FadeOut(VGroup(y_grid, y_badge, nchw, nchw_name, cl, cl_name)))

        # 9. Elements, not bytes.
        np_rows = VGroup(
            *(
                code(line)
                for line in _aligned(
                    [
                        ("x.stride()", str(n["strides"])),
                        ("x.numpy().strides", str(n["numpy_strides"])),
                        ("x.element_size()", f"{n['element_size']} bytes"),
                    ]
                )
            )
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        np_rows.move_to(UP * 0.5)
        self.play(FadeIn(np_rows[:2]))
        self.say("NumPy reports strides too, but different numbers for the same tensor.")
        self.play(FadeIn(np_rows[2]))
        self.say(
            f"NumPy counts bytes; PyTorch counts elements. {n['strides'][0]} elements × "
            f"{n['element_size']} bytes = {n['numpy_strides'][0]}."
        )
        self.play(FadeOut(np_rows))

        # 10. The summary.
        summary = VGroup(
            words("address = offset + Σ index × stride", 28, focus),
            words("a stride counts elements: the block to the right of its dim", 26),
            words("slices change the offset and strides, never the memory", 26),
            words("strides can skip, repeat and overlap; layouts can differ", 26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(summary), run_time=2.5)
        self.say("One row of memory, many ways to read it.")
        self.say("Views, broadcasting and memory layouts all build on this.")
        self.wait(1)
