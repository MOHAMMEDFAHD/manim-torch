"""T.09 Concatenate, stack and split.

Goal: cat joins tensors along an axis they already have, so that axis
grows: two 2 x 3 slabs make a 4 x 3. stack puts them one behind the other
on a new axis: 2 x 2 x 3. split and chunk undo cat; unbind undoes stack.

Misunderstanding it corrects: that chunk(x, n) always gives n pieces. It
gives pieces of size ceil(len / n), so chunk(arange(6), 4) has only 3.
tensor_split(x, n) always gives n.

Steps: two 2 x 3 slabs; cat along dim 0, then dim 1; stack along a new
axis, and stack as unsqueeze plus cat; split, with an uneven last piece;
the misconception; mismatched shapes, and which results share memory;
batching with default_collate, and a U-Net skip connection.

Design choices: the slabs keep their own numbers, 0 to 5 and 10 to 15, so
each one can be followed into the result. Shapes are yellow. The short last
piece and the missing chunk are vermilion.

Limits: hstack, vstack and dstack are named, not drawn.

Sources: PyTorch docs for ``torch.cat``, ``torch.stack``,
``torch.split``, ``torch.chunk``, ``torch.tensor_split``,
``torch.unbind`` and ``torch.utils.data.default_collate``; Ronneberger et
al., U-Net (2015). Encyclopedia entry T.09.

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
        self.stack()
        self.split()
        self.chunk()
        self.edges()
        self.batching()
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
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("cat(dim=k): axis k grows; every other axis must match", 26),
            self.words("stack: a new axis; shapes must be identical", 26),
            self.words("split and chunk undo cat; unbind undoes stack", 26),
            self.words("split gives views; cat copies", 26),
            self.words(
                "chunk(x, n) can give fewer than n: tensor_split gives exactly n",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Join along an axis, or add one. Cut them apart the same way.")
        self.wait(1)
