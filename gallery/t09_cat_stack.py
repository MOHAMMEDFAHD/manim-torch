"""T.09 Concatenate, stack and split.

Goal: cat joins tensors along an axis they already have, so that axis
grows: two 2 x 3 slabs make a 4 x 3. stack puts them one behind the other
on a new axis: 2 x 2 x 3. split and chunk undo cat; unbind undoes stack.

Misunderstanding it corrects: that chunk(x, n) always gives n pieces. It
gives pieces of size ceil(len / n), so chunk(arange(6), 4) has only 3.
tensor_split(x, n) always gives n.

Steps: two 2 x 3 slabs; cat along dim 0, then dim 1; a third slab of a
different length, and an int and a float joined; stack along a new axis,
stack as unsqueeze plus cat, and stack along dim 1 worked out row by
row; hstack, vstack and dstack on 1-D tensors; split, with an uneven last
piece, split by a list of sizes, and sizes that don't add up; the
misconception; mismatched shapes, and which results share memory; why
growing a tensor with cat in a loop is slow; batching with
default_collate, a U-Net skip connection, and q, k and v cut from one
projection with chunk.

Design choices: the slabs keep their own numbers, 0 to 5 and 10 to 15, so
each one can be followed into the result. Shapes are yellow. The short last
piece and the missing chunk are vermilion.

Limits: hstack, vstack and dstack are shown in code only.

Sources: PyTorch docs for ``torch.cat``, ``torch.stack``,
``torch.split``, ``torch.chunk``, ``torch.tensor_split``,
``torch.unbind``, ``torch.hstack``, ``torch.vstack``, ``torch.dstack`` and
``torch.utils.data.default_collate``; Ronneberger et al., U-Net (2015);
Vaswani et al., Attention Is All You Need (2017). Encyclopedia entry T.09,
https://deepmanim.org/concepts/t09.

Render it with:

    manim -qm gallery/t09_cat_stack.py CatStackFilm
"""

from __future__ import annotations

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
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)
from torch.utils.data import default_collate

from _film import Film
from manim_torch import CodeLines, TensorGrid, get_theme


def t09_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.arange(6).reshape(2, 3)
    b = a + 10
    x = torch.arange(7)
    y = torch.arange(6)
    pieces = torch.split(x, 3)
    joined = torch.cat([a, b], 0)
    errors = {}
    for name, call in (
        ("cat", lambda: torch.cat([a, torch.zeros(2, 4, dtype=a.dtype)], 0)),
        ("stack", lambda: torch.stack([a, torch.zeros(3, 2, dtype=a.dtype)])),
    ):
        try:
            call()
            errors[name] = ""
        except RuntimeError as e:
            errors[name] = str(e)
    items = [torch.full((3,), float(i)) for i in range(4)]
    batch = default_collate(items)
    c = torch.arange(20, 23).reshape(1, 3)
    mixed = torch.cat([a, torch.full((1, 3), 0.5)])
    stack1 = torch.stack([a, b], 1)
    v, w = torch.arange(3), torch.arange(3) + 10
    try:
        torch.split(x, [2, 4])
        bad_sizes = ""
    except RuntimeError as e:
        bad_sizes = str(e)
    qkv = torch.arange(2 * 5 * 24.0).reshape(2, 5, 24)
    q, k, _ = qkv.chunk(3, dim=-1)
    rows_loop = 100
    skip = torch.zeros(1, 64, 8, 8)
    up = torch.zeros(1, 64, 8, 8)
    return {
        "a": a,
        "b": b,
        "cat0": joined,
        "cat1": torch.cat([a, b], 1),
        "stack0": torch.stack([a, b], 0),
        "stack2_shape": tuple(torch.stack([a, b], 2).shape),
        "stack_is_cat": bool(torch.equal(torch.stack([a, b]), torch.cat([a[None], b[None]]))),
        "split": [p.tolist() for p in pieces],
        "split_view": pieces[0].untyped_storage().data_ptr() == x.untyped_storage().data_ptr(),
        "cat_copy": joined.untyped_storage().data_ptr() != a.untyped_storage().data_ptr(),
        "chunk3": [p.tolist() for p in torch.chunk(x, 3)],
        "chunk4": [p.tolist() for p in torch.chunk(y, 4)],
        "tsplit4": [p.tolist() for p in torch.tensor_split(y, 4)],
        "unbind": [p.tolist() for p in torch.unbind(torch.stack([a, b]))],
        "errors": errors,
        "batch_shape": tuple(batch.shape),
        "batch_is_stack": bool(torch.equal(batch, torch.stack(items))),
        "skip_shape": tuple(torch.cat([skip, up], dim=1).shape),
        "c": c,
        "cat_uneven": torch.cat([a, c]),
        "cat_last_same": bool(torch.equal(torch.cat([a, b], -1), torch.cat([a, b], 1))),
        "mixed_dtype": str(mixed.dtype).replace("torch.", ""),
        "mixed_last": mixed[-1].tolist(),
        "stack1": stack1,
        "stack1_row1": stack1[1].tolist(),
        "hstack_shape": tuple(torch.hstack([v, w]).shape),
        "vstack_shape": tuple(torch.vstack([v, w]).shape),
        "dstack_shape": tuple(torch.dstack([v, w]).shape),
        "split_sizes": [p.tolist() for p in torch.split(x, [2, 4, 1])],
        "bad_sizes": bad_sizes,
        "loop_rows": rows_loop,
        "loop_copied": rows_loop * (rows_loop + 1) // 2,
        "q_shape": tuple(q.shape),
        "qk_offsets": (q.storage_offset(), k.storage_offset()),
        "q_shared": q.untyped_storage().data_ptr() == qkv.untyped_storage().data_ptr(),
        "q_contiguous": q.is_contiguous(),
    }


class CatStackFilm(Film):
    """The T.09 film: cat joins, stack layers, split undoes."""

    film_id = "t09_cat_stack"
    title = "T.09  Concatenate, stack and split"

    def construct(self) -> None:
        """Play the film."""
        self.n = t09_numbers()
        self.theme = get_theme()
        self.promise()
        self.cat()
        self.cat_more()
        self.stack()
        self.stack_dim1()
        self.split()
        self.split_sizes()
        self.chunk()
        self.edges()
        self.loop()
        self.batching()
        self.attention()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def shape_of(self, t: torch.Tensor) -> str:
        """A shape as (a, b, ...)."""
        return str(tuple(t.shape))

    def slabs(self) -> tuple[TensorGrid, TensorGrid, VGroup]:
        """The two 2 x 3 slabs with their names, side by side."""
        n, t = self.n, self.theme
        a = TensorGrid(n["a"], theme=t).move_to(LEFT * 2.5 + UP * 0.6)
        b = TensorGrid(n["b"], theme=t).move_to(RIGHT * 2.5 + UP * 0.6)
        names = VGroup(
            self.mono("a  (2, 3)", 22, t.muted_text_color).next_to(a, UP, buff=0.3),
            self.mono("b  (2, 3)", 22, t.muted_text_color).next_to(b, UP, buff=0.3),
        )
        return a, b, names

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("cat makes an axis longer. stack adds a new one.", 30),
            self.words(
                "split takes them apart again.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Batches, skip connections and attention heads are all built this way.")
        self.say("Two questions decide everything: which axis, and does it exist yet?")
        self.say("By the end you will also know which of these copy, and which are free.")
        self.play(FadeOut(lines))

    # 1 and 2. cat.
    def cat(self) -> None:
        """Storyboard 1 and 2: two slabs join edge to edge."""
        n, t = self.n, self.theme
        a, b, names = self.slabs()
        self.play(FadeIn(a), FadeIn(b), FadeIn(names))
        self.say("Two slabs of the same shape, 2 x 3. a holds 0 to 5, b holds 10 to 15.")
        result = TensorGrid(n["cat0"], theme=t).move_to(UP * 0.3)
        code = self.mono("torch.cat([a, b], dim=0)", 24).move_to(DOWN * 1.9)
        shape = self.mono(self.shape_of(n["cat0"]), 26, t.highlight_color).next_to(
            result, RIGHT, buff=0.5
        )
        self.play(FadeIn(code), FadeOut(names))
        self.play(
            a.animate.move_to(result.get_top() + DOWN * a.height / 2),
            b.animate.move_to(result.get_bottom() + UP * b.height / 2),
            run_time=1.5,
        )
        self.remove(a, b)
        self.add(result)
        self.play(FadeIn(shape))
        self.say("cat along dim 0: b slides under a. The rows add up: 2 + 2 = 4, so (4, 3).")
        wide = TensorGrid(n["cat1"], theme=t).move_to(UP * 0.3)
        wide_code = self.mono("torch.cat([a, b], dim=1)", 24).move_to(code)
        wide_shape = self.mono(self.shape_of(n["cat1"]), 26, t.highlight_color).next_to(
            wide, DOWN, buff=0.35
        )
        self.play(
            ReplacementTransform(result, wide),
            ReplacementTransform(code, wide_code),
            ReplacementTransform(shape, wide_shape),
            run_time=1.5,
        )
        self.say("Along dim 1, b goes beside a: (2, 6). Every other axis must already match.")
        self.say(f"dim=-1 counts from the end, so here it is dim 1 again: {n['cat_last_same']}.")
        self.clear()

    def cat_more(self) -> None:
        """The joined axis may differ in length; dtypes are promoted."""
        n, t = self.n, self.theme
        a = TensorGrid(n["a"], theme=t).move_to(LEFT * 3.5 + UP * 0.9)
        c = TensorGrid(n["c"], theme=t).move_to(LEFT * 3.5 + DOWN * 0.9)
        names = VGroup(
            self.mono("a  (2, 3)", 22, t.muted_text_color).next_to(a, UP, buff=0.3),
            self.mono("c  (1, 3)", 22, t.muted_text_color).next_to(c, UP, buff=0.3),
        )
        self.play(FadeIn(a), FadeIn(c), FadeIn(names))
        self.say("The tensors don't need the same length along the axis cat joins.")
        out = TensorGrid(n["cat_uneven"], theme=t).move_to(RIGHT * 2.5)
        code = self.mono("torch.cat([a, c])", 24).next_to(out, UP, buff=0.4)
        shape = self.mono(self.shape_of(n["cat_uneven"]), 26, t.highlight_color).next_to(
            out, DOWN, buff=0.35
        )
        self.play(FadeIn(code), ReplacementTransform(VGroup(a.copy(), c.copy()), out), run_time=1.5)
        self.play(FadeIn(shape))
        self.say("2 rows plus 1 row: (3, 3). Only the joined axis may differ.")
        self.clear()
        rows = CodeLines(
            "torch.cat([a, torch.full((1, 3), 0.5)])",
            f"# dtype {n['mixed_dtype']}, last row {n['mixed_last']}",
            colors={1: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("What if one is int64 and the other float? cat doesn't refuse.")
        self.play(FadeIn(rows[1]))
        self.say(
            f"It promotes both to {n['mixed_dtype']}, by the rules of film T.17. "
            "The ints become 0.0, 1.0, 2.0."
        )
        self.clear()

    # 3. stack.
    def stack(self) -> None:
        """Storyboard 3: stack layers the slabs on a new axis."""
        n, t = self.n, self.theme
        a, b, names = self.slabs()
        self.play(FadeIn(a), FadeIn(b), FadeIn(names))
        result = TensorGrid(n["stack0"], theme=t).move_to(UP * 0.4)
        code = self.mono("torch.stack([a, b], dim=0)", 24).move_to(DOWN * 1.9)
        shape = self.mono(self.shape_of(n["stack0"]), 26, t.highlight_color).next_to(
            result, RIGHT, buff=0.6
        )
        self.play(FadeIn(code), FadeOut(names))
        self.play(ReplacementTransform(VGroup(a, b), result), run_time=2)
        self.play(FadeIn(shape))
        self.say("stack puts b behind a, on a new axis. Shape (2, 2, 3): one more dimension.")
        self.mark_poster()
        same = self.mono(
            f"stack == cat of a[None] and b[None]: {n['stack_is_cat']}", 22, t.highlight_color
        ).next_to(code, DOWN, buff=0.3)
        self.play(FadeIn(same))
        self.say("stack is unsqueeze then cat: give each a new axis of size 1, then join along it.")
        self.say(f"stack(dim=2) puts the new axis last instead: {self.n['stack2_shape']}.")
        self.clear()

    def stack_dim1(self) -> None:
        """A worked example: stack along dim 1 pairs up the rows."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        a, b, names = self.slabs()
        a.shift(UP * 0.6)
        b.shift(UP * 0.6)
        names.shift(UP * 0.6)
        self.play(FadeIn(a), FadeIn(b), FadeIn(names))
        self.say("Where the new axis goes changes what sits next to what. Try dim=1.")
        rule = self.mono("out[i] = stack of a[i] and b[i]", 22, yellow).move_to(DOWN * 0.5)
        self.play(FadeIn(rule))
        self.say("Now out[i] holds row i of a and row i of b, one above the other.")
        marks = VGroup(
            SurroundingRectangle(VGroup(*(a.cell(1, j) for j in range(3))), color=yellow),
            SurroundingRectangle(VGroup(*(b.cell(1, j) for j in range(3))), color=yellow),
        )
        out = TensorGrid(torch.tensor(n["stack1_row1"]), theme=t).move_to(DOWN * 1.8)
        label = self.mono("torch.stack([a, b], dim=1)[1]", 20, t.muted_text_color).next_to(
            out, LEFT, buff=0.4
        )
        self.play(FadeIn(marks))
        self.play(ReplacementTransform(marks.copy(), out), FadeIn(label), run_time=1.5)
        self.say(f"out[1] = {n['stack1_row1']}. The shape is still (2, 2, 3); the order is not.")
        self.clear()
        rows = CodeLines(
            "v = torch.arange(3); w = v + 10",
            f"torch.hstack([v, w]).shape   # {n['hstack_shape']}   like cat",
            f"torch.vstack([v, w]).shape   # {n['vstack_shape']}  like stack",
            f"torch.dstack([v, w]).shape   # {n['dstack_shape']}",
            colors={1: yellow, 2: yellow},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows))
        self.say(
            "hstack, vstack and dstack are shortcuts from NumPy, for horizontal, vertical, depth."
        )
        self.say("On 1-D tensors, hstack is cat and vstack is stack. Check the shape when unsure.")
        self.clear()

    # 4. split.
    def split(self) -> None:
        """Storyboard 4: split undoes cat; the last piece is short."""
        n, t = self.n, self.theme
        x = TensorGrid(torch.arange(7), theme=t).move_to(UP * 1.4)
        code = self.mono("torch.split(torch.arange(7), 3)", 24).move_to(UP * 2.4)
        self.play(FadeIn(x), FadeIn(code))
        self.say("split goes the other way: cut a tensor into pieces of a given size.")
        pieces = VGroup(*(TensorGrid(torch.tensor(p), theme=t) for p in n["split"])).arrange(
            RIGHT, buff=0.8
        )
        pieces.move_to(DOWN * 0.4)
        short = SurroundingRectangle(pieces[-1], color=t.error_color, buff=0.08)
        self.play(ReplacementTransform(x, pieces), run_time=1.5)
        self.play(FadeIn(short))
        self.say("Pieces of 3: [0, 1, 2], [3, 4, 5], and what is left, [6]. The last can be short.")
        views = CodeLines(
            f"the pieces share x's memory: {n['split_view']}       # views",
            f"cat made new memory: {n['cat_copy']}                  # a copy",
            colors={0: t.highlight_color},
            font_size=20,
        ).move_to(DOWN * 2.0)
        self.play(FadeIn(views))
        self.say("split returns views, so it's free. cat must copy into a new block of memory.")
        self.clear()

    def split_sizes(self) -> None:
        """Split by a list of sizes, and sizes that don't add up."""
        n, t = self.n, self.theme
        x = TensorGrid(torch.arange(7), theme=t).move_to(UP * 1.6)
        code = self.mono("torch.split(torch.arange(7), [2, 4, 1])", 22).move_to(UP * 2.5)
        self.play(FadeIn(x), FadeIn(code))
        self.say("Give split a list instead, and each piece gets its own size.")
        pieces = VGroup(*(TensorGrid(torch.tensor(p), theme=t) for p in n["split_sizes"])).arrange(
            RIGHT, buff=0.8
        )
        pieces.move_to(UP * 0.2)
        self.play(ReplacementTransform(x, pieces), run_time=1.5)
        self.say("2, then 4, then 1. The sizes must add up to 7 exactly.")
        msg = n["bad_sizes"].split(" (")[0]
        rows = CodeLines(
            "torch.split(torch.arange(7), [2, 4])",
            f"# RuntimeError: {msg}",
            colors={1: t.error_color},
            font_size=19,
        ).move_to(DOWN * 1.8)
        self.play(FadeIn(rows))
        self.say("Edge case: sizes that add up to 6 leave one number nowhere to go, so it errors.")
        self.clear()

    def chunk(self) -> None:
        """The misconception: chunk does not always give the pieces you ask for."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.chunk(torch.arange(7), 3)          # {n['chunk3']}",
            f"torch.chunk(torch.arange(6), 4)          # {n['chunk4']}",
            f"torch.tensor_split(torch.arange(6), 4)   # {n['tsplit4']}",
            colors={1: t.error_color, 2: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("A common belief: chunk(x, n) always gives n pieces.")
        self.play(FadeIn(rows[1]))
        self.say(f"Ask chunk for 4 pieces of 6 numbers: you get {len(n['chunk4'])}.")
        self.say("It makes every piece ceil(6 / 4) = 2 long, and 2 + 2 + 2 already uses them all.")
        self.play(FadeIn(rows[2]))
        self.say("tensor_split always gives exactly n pieces, as even as it can: 2, 2, 1, 1.")
        self.clear()

    def edges(self) -> None:
        """Edge cases: shapes that don't match."""
        n, t = self.n, self.theme
        errs = n["errors"]
        back = n["unbind"] == [n["a"].tolist(), n["b"].tolist()]
        rows = CodeLines(
            "torch.cat([a, torch.zeros(2, 4)], dim=0)",
            f"# RuntimeError: {errs['cat'].split('. Expected')[0]}.",
            "torch.stack([a, torch.zeros(3, 2)])",
            f"# RuntimeError: {errs['stack'].split(', but')[0]}",
            f"torch.unbind(torch.stack([a, b]))   # back to a and b: {back}",
            colors={1: t.error_color, 3: t.error_color, 4: t.highlight_color},
            font_size=19,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: cat needs every axis to match except the one it joins along.")
        self.play(FadeIn(rows[2:4]))
        self.say("stack is stricter: the shapes must be identical.")
        self.play(FadeIn(rows[4]))
        self.say("And unbind undoes stack, handing back the separate slabs.")
        self.clear()

    def loop(self) -> None:
        """Growing a tensor with cat in a loop copies again and again."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "out = torch.empty(0, 3)",
            "for row in rows: out = torch.cat([out, row])",
            "# 100 rows, and each step copies everything so far",
            f"# rows copied: 1 + 2 + ... + 100 = {n['loop_copied']}",
            "# better: keep a Python list, then",
            "out = torch.cat(list_of_rows)   # one copy",
            f"# rows copied: {n['loop_rows']}",
            colors={3: t.error_color, 6: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("Because cat copies, growing a tensor one row at a time is a trap.")
        self.play(FadeIn(rows[3]))
        self.say(
            f"Each step copies all the rows so far: {n['loop_copied']} row copies for 100 rows."
        )
        self.play(FadeIn(rows[4:]))
        self.say("Collect the rows in a Python list, then cat once: 100 copies. Same result.")
        self.clear()

    def batching(self) -> None:
        """A deep-learning use: batching and skip connections."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "# a DataLoader turns 4 samples of shape (3,) into a batch",
            f"default_collate(samples).shape = {n['batch_shape']}",
            f"same as torch.stack(samples): {n['batch_is_stack']}",
            "# a U-Net skip connection joins along channels",
            f"torch.cat([skip, up], dim=1).shape = {n['skip_shape']}",
            colors={2: t.highlight_color, 4: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("In deep learning: a DataLoader builds each batch by stacking samples.")
        self.say("That new first axis is the batch dimension.")
        self.play(FadeIn(rows[3:]))
        self.say("A U-Net joins its encoder and decoder features with cat along the channels.")
        self.say("64 channels plus 64 channels: 128. Height and width must match.")
        self.clear()

    def attention(self) -> None:
        """A deep-learning use: q, k and v cut from one projection."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "qkv = proj(x)                  # (2, 5, 24): batch, tokens, 3 x 8",
            "q, k, v = qkv.chunk(3, dim=-1)",
            f"q.shape = {n['q_shape']}",
            f"storage offsets of q and k: {n['qk_offsets']}",
            f"shares qkv's memory: {n['q_shared']}   contiguous: {n['q_contiguous']}",
            colors={2: t.highlight_color, 3: t.highlight_color, 4: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Transformers often compute q, k and v with one big layer, then cut it.")
        self.play(FadeIn(rows[2:4]))
        self.say(
            "chunk along the last axis gives three (2, 5, 8) pieces. k starts 8 numbers after q."
        )
        self.play(FadeIn(rows[4]))
        self.say("They are views into qkv, so cutting is free. They are not contiguous, though.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("cat(dim=k): axis k grows; every other axis must match", 26),
            self.words("stack: a new axis; shapes must be identical", 26),
            self.words("split and chunk undo cat; unbind undoes stack", 26),
            self.words("split and chunk give views; cat copies, so cat once, not in a loop", 26),
            self.words(
                "chunk(x, n) can give fewer than n: tensor_split gives exactly n",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Join along an axis, or add one. Cut them apart the same way.")
        self.wait(1)
