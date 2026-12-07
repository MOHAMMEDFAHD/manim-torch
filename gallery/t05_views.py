"""T.05 Views: reshape, transpose, permute.

Goal: a view is a new index map (shape, strides, offset) on the same memory.
``transpose`` and ``permute`` swap the strides and move no data. ``view``
needs strides that fit the new shape and never copies; ``reshape`` returns a
view when it can and a copy when it must; ``contiguous()`` makes that copy in
row order.

Misunderstandings it corrects: that a transpose moves or copies the numbers,
and that ``reshape(3, 2)`` is the same as a transpose. It is not: the two give
different grids.

Steps: one memory ribbon with two grids wired to it, A and A.T; a write
through one view shows up in the other; reading A.T in row order jumps around
memory; ``view`` refuses, ``contiguous()`` copies, then ``view`` works;
``reshape`` against transpose; ``permute`` on rank 3 and its rule; images
moved from (N, H, W, C) to (N, C, H, W).

Sources: PyTorch docs for ``Tensor.view``, ``Tensor.reshape``,
``Tensor.transpose``, ``Tensor.permute``, ``Tensor.contiguous``,
``Tensor.is_contiguous``, ``Tensor.stride`` and the "Tensor Views" note.
Encyclopedia entry T.05.

Render it with:

    manim -qm gallery/t05_views.py ViewsFilm
"""

from __future__ import annotations

import itertools
import textwrap
from dataclasses import replace
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    FadeIn,
    FadeOut,
    Indicate,
    Line,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import MemoryRibbon, TensorGrid, get_theme
from manim_torch.core.format import fmt

PERMUTATION = (2, 0, 1)
WRITE_AT = (0, 1)  # the index of B the film writes through
WRITE_VALUE = 100


def addresses(t: torch.Tensor) -> dict[tuple[int, ...], int]:
    """Where each element of ``t`` sits in its storage, measured by PyTorch."""
    start = t.untyped_storage().data_ptr()
    return {
        index: (t[index].data_ptr() - start) // t.element_size()
        for index in itertools.product(*(range(s) for s in t.shape))
    }


def _shape(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "") + ")"


def t05_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.arange(6).reshape(2, 3)
    b = a.T
    walk = [addresses(b)[i] for i in itertools.product(range(3), range(2))]

    # Write through B and read A. Fresh tensors, so the rest of the film is clean.
    a2 = torch.arange(6).reshape(2, 3)
    b2 = a2.T
    b2[WRITE_AT] = WRITE_VALUE
    written_address = addresses(b2)[WRITE_AT]

    try:
        b.view(6)
    except RuntimeError as error:
        refusal = str(error)
    else:  # pragma: no cover - PyTorch always refuses this one
        raise AssertionError("view of a transposed tensor should fail")

    c = b.contiguous()
    flat = c.view(6)
    copy = b.reshape(6)
    r = a.reshape(3, 2)

    x = torch.arange(24).reshape(2, 3, 4)
    p = x.permute(*PERMUTATION)

    images = torch.zeros(8, 32, 32, 3)  # (N, H, W, C), as image files load
    chw = images.permute(0, 3, 1, 2)
    return {
        "a": a,
        "b": b,
        "a_shape": tuple(a.shape),
        "a_stride": a.stride(),
        "b_shape": tuple(b.shape),
        "b_stride": b.stride(),
        "same_memory": b.data_ptr() == a.data_ptr(),
        "a_contiguous": a.is_contiguous(),
        "b_contiguous": b.is_contiguous(),
        "walk": walk,
        "a2": a2,
        "b2": b2,
        "written_address": written_address,
        "a2_value": a2.flatten()[written_address].item(),
        "a2_index": tuple(int(i) for i in divmod(written_address, a2.stride(0))),
        "refusal": refusal,
        "c": c,
        "c_stride": c.stride(),
        "c_contiguous": c.is_contiguous(),
        "c_new_memory": c.data_ptr() != a.data_ptr(),
        "flat": flat,
        "copy_new_memory": copy.data_ptr() != a.data_ptr(),
        "copy_values": copy.tolist(),
        "r": r,
        "r_same_memory": r.data_ptr() == a.data_ptr(),
        "r_equals_t": torch.equal(r, b),
        "x_shape": tuple(x.shape),
        "x_stride": x.stride(),
        "p_shape": tuple(p.shape),
        "p_stride": p.stride(),
        "p_same_memory": p.data_ptr() == x.data_ptr(),
        "images_shape": tuple(images.shape),
        "images_stride": images.stride(),
        "chw_shape": tuple(chw.shape),
        "chw_stride": chw.stride(),
        "chw_contiguous": chw.is_contiguous(),
        "chw_fixed_stride": chw.contiguous().stride(),
    }


class ViewsFilm(Film):
    """The T.05 film: two grids, one memory, and the wires between them."""

    film_id = "t05_views"
    title = "T.05  Views: reshape, transpose, permute"

    def construct(self) -> None:
        """Play the film."""
        n = t05_numbers()
        theme = replace(get_theme(), cell_size=0.6, font_size=22, label_size=20)
        focus = theme.highlight_color

        def code(text: str, size: float = 24) -> Text:
            return Text(text, font="Monospace", font_size=size, color=theme.text_color)

        def words(text: str, size: float = 24, color: str | None = None) -> Text:
            return Text(text, font=theme.font, font_size=size, color=color or theme.text_color)

        def badge(t: torch.Tensor, size: float = 21) -> Text:
            return words(f"shape {_shape(tuple(t.shape))}   stride {t.stride()}", size, focus)

        def wires(grid: TensorGrid, ribbon: MemoryRibbon, t: torch.Tensor, color: str) -> VGroup:
            return VGroup(
                *(
                    Line(
                        grid.cell(*index).square.get_bottom(),
                        ribbon.cell(address).square.get_top(),
                        stroke_width=2,
                        color=color,
                    )
                    .set_opacity(0.8)
                    .set_z_index(-2)
                    for index, address in addresses(t).items()
                )
            )

        def ribbon_of(t: torch.Tensor) -> MemoryRibbon:
            ribbon = MemoryRibbon(t, theme=theme)
            ribbon.remove(ribbon.pointer)
            return ribbon

        # 0. The promise.
        promise = VGroup(
            words("A view is a new way to read the same memory.", 32),
            words("Transpose moves no numbers. It changes the strides.", 26, focus),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(promise))
        self.say("This film wires grids to memory and watches what moves.")
        self.play(FadeOut(promise))

        # 1. A and its memory.
        a, b = n["a"], n["b"]
        line = code("A = torch.arange(6).reshape(2, 3)").to_edge(UP, buff=1.0)
        ribbon = ribbon_of(a).move_to(DOWN * 1.5)
        grid_a = TensorGrid(a, theme=theme).move_to(LEFT * 3.2 + UP * 0.9)
        badge_a = badge(a).next_to(grid_a, UP, buff=0.35)
        wires_a = wires(grid_a, ribbon, a, theme.muted_text_color)
        self.play(FadeIn(line))
        self.play(FadeIn(ribbon))
        self.say("Six numbers in one row of memory, addresses 0 to 5.")
        self.play(FadeIn(grid_a), FadeIn(badge_a))
        self.play(Create(wires_a), run_time=2)
        self.say(f"A reads them as 2 rows of 3. Stride {n['a_stride']}: a row is 3 cells apart.")

        # 2. Transpose: a second grid on the same memory.
        grid_b = TensorGrid(b, theme=theme).move_to(RIGHT * 3.2 + UP * 0.9)
        badge_b = badge(b).next_to(grid_b, UP, buff=0.35)
        wires_b = wires(grid_b, ribbon, b, theme.dtype_color(torch.float32))
        line_b = code("B = A.T").to_edge(UP, buff=1.0)
        self.play(ReplacementTransform(line, line_b))
        self.play(ReplacementTransform(grid_a.copy(), grid_b), run_time=1.5)
        self.play(Create(wires_b), run_time=2)
        self.say("B = A.T reads the same six cells as 3 rows of 2. The wires cross.")
        self.play(Indicate(ribbon.cells, color=focus, scale_factor=1.05))
        self.say("The memory did not move. No number was copied.")
        self.play(FadeIn(badge_b))
        self.say(f"Only the strides swapped: {n['a_stride']} became {n['b_stride']}.")
        same = code(f"B.data_ptr() == A.data_ptr()  # {n['same_memory']}", 22).move_to(DOWN * 2.6)
        self.play(FadeIn(same))
        self.say("data_ptr gives the address where the data starts. Both start at the same place.")
        self.mark_poster()
        self.play(FadeOut(same))

        # 3. Write through B, read through A.
        wi = WRITE_AT
        addr = n["written_address"]
        write = code(f"B[{wi[0]}, {wi[1]}] = {WRITE_VALUE}", 22).move_to(DOWN * 2.6)
        self.play(FadeIn(write))
        box_b = SurroundingRectangle(grid_b.cell(*wi).square, color=focus, buff=0.03)
        self.play(Create(box_b))
        new_ribbon = ribbon_of(n["a2"]).move_to(ribbon)
        new_a = TensorGrid(n["a2"], theme=theme).move_to(grid_a)
        new_b = TensorGrid(n["b2"], theme=theme).move_to(grid_b)
        self.play(
            ReplacementTransform(ribbon.cell(addr).label, new_ribbon.cell(addr).label),
            ReplacementTransform(grid_b.cell(*wi).label, new_b.cell(*wi).label),
        )
        self.say(f"Write {WRITE_VALUE} into B[{wi[0]}, {wi[1]}]. It lands in memory cell {addr}.")
        ai = n["a2_index"]
        box_a = SurroundingRectangle(grid_a.cell(*ai).square, color=focus, buff=0.03)
        self.play(
            Create(box_a), ReplacementTransform(grid_a.cell(*ai).label, new_a.cell(*ai).label)
        )
        self.say(f"So A[{ai[0]}, {ai[1]}] is now {fmt(n['a2_value'])} too. Two views, one memory.")
        # Put the numbers back for the rest of the film.
        back = ribbon_of(a).move_to(ribbon)
        self.play(
            FadeOut(VGroup(box_a, box_b, write)),
            FadeOut(VGroup(grid_a, grid_b, ribbon)),
            FadeOut(new_ribbon.cell(addr).label),
            FadeOut(new_a.cell(*ai).label),
            FadeOut(new_b.cell(*wi).label),
        )
        grid_a = TensorGrid(a, theme=theme).move_to(new_a)
        grid_b = TensorGrid(b, theme=theme).move_to(new_b)
        ribbon = back
        self.play(FadeIn(grid_a), FadeIn(grid_b), FadeIn(ribbon))
        self.say(f"Set it back to {fmt(a[ai].item())} and read B in order.")

        # 4. Reading B in row order jumps around memory.
        self.play(FadeOut(wires_a), FadeOut(grid_a), FadeOut(badge_a))
        order = VGroup(
            *(
                words(str(k), 20, focus).next_to(ribbon.cell(address).square, UP, buff=0.08)
                for k, address in enumerate(n["walk"])
            )
        )
        walk_text = words(
            f"B in row order visits addresses {', '.join(str(w) for w in n['walk'])}", 22
        ).move_to(LEFT * 3.2 + UP * 0.9)
        self.play(FadeIn(walk_text))
        for k in range(len(n["walk"])):
            self.play(FadeIn(order[k]), run_time=0.45)
        contig = code(
            f"A.is_contiguous()  # {n['a_contiguous']}\nB.is_contiguous()  # {n['b_contiguous']}",
            22,
        ).next_to(walk_text, DOWN, buff=0.4)
        self.play(FadeIn(contig))
        self.say("Walk B row by row and memory is visited out of order: it jumps.")
        self.say("A tensor is contiguous when its row order is memory order. B is not.")
        self.play(FadeOut(order), FadeOut(walk_text), FadeOut(contig))

        # 5. view refuses; contiguous copies; then view works.
        try_view = code("B.view(6)", 24).move_to(LEFT * 3.2 + UP * 1.2)
        refusal = VGroup(
            *(
                words(part, 18, theme.error_color)
                for part in textwrap.wrap("RuntimeError: " + n["refusal"], 40)
            )
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        refusal.next_to(try_view, DOWN, buff=0.3).to_edge(LEFT, buff=0.5)
        self.play(FadeIn(try_view))
        self.play(FadeIn(refusal))
        self.say("view(6) needs one fixed step through memory. B has no such step, so it refuses.")
        self.play(FadeOut(try_view), FadeOut(refusal))

        # Move B and its memory to the left; a copy goes on the right.
        left = VGroup(grid_b, badge_b, wires_b, ribbon)
        self.play(left.animate.scale(0.85).shift(LEFT * 5.0 + DOWN * 0.1), FadeOut(line_b))
        old_tag = words("A's memory", 18, theme.muted_text_color).next_to(ribbon, DOWN, 0.55)
        c = n["c"]
        ribbon_c = ribbon_of(c).scale(0.85).move_to(RIGHT * 3.4 + DOWN * 1.6)
        grid_c = TensorGrid(c, theme=theme).scale(0.85).move_to(RIGHT * 3.4 + UP * 0.75)
        badge_c = badge(c).scale(0.85).next_to(grid_c, UP, buff=0.3)
        wires_c = wires(grid_c, ribbon_c, c, theme.dtype_color(torch.float32))
        new_tag = words("new memory", 18, focus).next_to(ribbon_c, DOWN, 0.55)
        line_c = code("C = B.contiguous()").to_edge(UP, buff=1.0)
        self.play(FadeIn(line_c), FadeIn(old_tag))
        self.play(FadeIn(ribbon_c), FadeIn(new_tag))
        self.say("contiguous() copies B's numbers into new memory, in B's row order.")
        self.play(FadeIn(grid_c), FadeIn(badge_c), Create(wires_c), run_time=2)
        self.say(
            f"Now the wires no longer cross: row order is memory order. Stride {n['c_stride']}."
        )
        works = code(f"C.view(6)  # {n['flat'].tolist()}").move_to(line_c)
        self.play(ReplacementTransform(line_c, works))
        self.say("And view works: it reads C's memory straight through.")
        self.play(
            FadeOut(VGroup(left, old_tag, ribbon_c, grid_c, badge_c, wires_c, new_tag)),
            FadeOut(works),
        )

        # 6. reshape: a view when it can, a copy when it must. And it is not a transpose.
        rows = VGroup(
            code(f"B.reshape(6)  # {n['copy_values']}", 22),
            words(f"new memory: {n['copy_new_memory']}. reshape copied, as contiguous did.", 22),
            code("A.reshape(3, 2)", 22),
            words(f"same memory: {n['r_same_memory']}. Here reshape is a free view.", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        rows.to_edge(UP, buff=1.0)
        self.play(FadeIn(rows[:2]))
        self.say("reshape tries a view first. When the strides don't allow it, it copies.")
        self.play(FadeIn(rows[2:]))
        self.say("A.reshape(3, 2) is a view: A's memory fits that shape as it is.")
        r_grid = TensorGrid(n["r"], theme=theme)
        t_grid = TensorGrid(b, theme=theme)
        pair = VGroup(
            VGroup(code("A.reshape(3, 2)", 22), r_grid).arrange(DOWN, buff=0.3),
            VGroup(code("A.T", 22), t_grid).arrange(DOWN, buff=0.3),
        ).arrange(RIGHT, buff=2.0)
        pair.next_to(rows, DOWN, buff=0.5)
        self.play(FadeIn(pair))
        self.say("Both have shape (3, 2), but look at the numbers. They are different tensors.")
        self.play(Indicate(r_grid.cell(0, 1).square), Indicate(t_grid.cell(0, 1).square))
        self.say(
            f"reshape keeps memory order and refills rows. Transpose swaps axes. Equal: "
            f"{n['r_equals_t']}."
        )
        self.play(FadeOut(rows), FadeOut(pair))

        # 7. permute on rank 3, and the rule.
        p_line = code(f"x = torch.arange(24).reshape(2, 3, 4)\np = x.permute{PERMUTATION}", 22)
        p_line.to_edge(UP, buff=1.0)
        table = VGroup(
            words(f"x: shape {_shape(n['x_shape'])}   stride {n['x_stride']}", 24),
            words(f"p: shape {_shape(n['p_shape'])}   stride {n['p_stride']}", 24, focus),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        table.next_to(p_line, DOWN, buff=0.6)
        rule = VGroup(
            words("permute(π): new size k = old size π(k)", 24),
            words("new stride k = old stride π(k)    memory: unchanged", 24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        rule.next_to(table, DOWN, buff=0.6)
        self.play(FadeIn(p_line))
        self.play(FadeIn(table))
        self.say("permute reorders all the axes at once. Shape and strides move together.")
        self.say(f"{PERMUTATION} puts old dim 2 first, then dim 0, then dim 1.")
        self.play(Write(rule), run_time=2)
        self.say(f"Same memory: {n['p_same_memory']}. Transpose is permute for two axes.")
        self.play(FadeOut(VGroup(p_line, table, rule)))

        # 8. Deep learning: images from (N, H, W, C) to (N, C, H, W).
        img_rows = VGroup(
            code("images = torch.zeros(8, 32, 32, 3)  # (N, H, W, C), like image files", 20),
            words(f"shape {_shape(n['images_shape'])}   stride {n['images_stride']}", 22),
            code("x = images.permute(0, 3, 1, 2)  # what nn.Conv2d wants", 20),
            words(f"shape {_shape(n['chw_shape'])}   stride {n['chw_stride']}", 22, focus),
            code(f"x.is_contiguous()  # {n['chw_contiguous']}", 20),
            code(f"x.contiguous().stride()  # {n['chw_fixed_stride']}", 20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        img_rows.move_to(UP * 0.4)
        self.play(FadeIn(img_rows[:2]))
        self.say("Image files store each pixel's colours together: (N, H, W, C).")
        self.play(FadeIn(img_rows[2:4]))
        self.say("nn.Conv2d wants channels second: (N, C, H, W). permute gets there with no copy.")
        self.play(FadeIn(img_rows[4:]))
        self.say("The result is not contiguous. Call contiguous() when a later view needs it.")
        self.play(FadeOut(img_rows))

        # 9. The summary.
        summary = VGroup(
            words("transpose, permute: swap strides, move no data", 26),
            words("view: never copies; needs strides that fit", 26),
            words("reshape: a view if it can, a copy if it must", 26),
            words("contiguous(): copies into row order", 26, focus),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(summary), run_time=2.5)
        self.say("A view changes how memory is read, never what it holds.")
        self.wait(1)
