"""T.07 Gather, scatter and advanced indexing.

Goal: gather pulls and scatter pushes. With dim=1, gather sets
y[i, j] = x[i, idx[i, j]]: each output cell fetches from the column its
index names. scatter_add runs the same arrows backwards, adding into the
cell each index names, so two arrows that land on one cell add up. That
is exactly the backward pass of gather.

Misunderstanding it corrects: that indexing with a tensor of indices is a
view, like a slice. x[:, [2, 0]] copies. Writing into it leaves x as it
was, and its memory is new.

Steps: x, idx and the output side by side; output cell (0, 0) reading
idx = 2 and fetching 12; every arrow, filling the output; the arrows
reversed as scatter_add, with the double hit in row 1 summing to 2; the
gradient of gather, which is that same scatter; the misconception; plain
scatter with a repeated index, where one value is lost, and boolean masks;
cross-entropy picking each target's log-probability with gather.

Design choices: gather arrows are blue, like forward values; scatter arrows
are orange, like gradients, since scatter_add is gather's backward. The
index being read is yellow. A lost value is vermilion.

Limits: only dim=1 on 2-D tensors is drawn. index_add, index_put_ and
take_along_dim are named, not drawn.

Sources: PyTorch docs for ``torch.gather``, ``torch.Tensor.scatter_add_``,
``torch.Tensor.scatter_``, ``torch.Tensor.scatter_reduce_``,
``torch.masked_select`` and ``torch.nn.functional.cross_entropy``;
PyTorch notes on indexing. Encyclopedia entry T.07.

Render it with:

    manim -qm gallery/t07_gather.py GatherFilm
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    CurvedArrow,
    FadeIn,
    FadeOut,
    Flash,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import CodeLines, TensorGrid, get_theme
from manim_torch.core.format import fmt

X_VALUES = [[10, 11, 12], [20, 21, 22]]
IDX_VALUES = [[2, 0], [1, 1]]
SRC_VALUES = [[5.0, 6.0], [7.0, 8.0]]
TARGETS = [2, 0, 3]
SEED = 0


def t07_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X_VALUES)
    idx = torch.tensor(IDX_VALUES)
    ones = torch.ones(2, 2)
    xf = x.float().requires_grad_()
    torch.gather(xf, 1, idx).sum().backward()
    assert xf.grad is not None
    picked = x[:, [2, 0]]
    copy_shared = picked.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    edited = x.clone()
    view = edited[:, [2, 0]]
    view[0, 0] = 99
    src = torch.tensor(SRC_VALUES)
    g = torch.Generator().manual_seed(SEED)
    logits = torch.randn(3, 4, generator=g)
    targets = torch.tensor(TARGETS)
    logp = logits.log_softmax(dim=1)
    picked_logp = logp.gather(1, targets[:, None]).squeeze(1)
    return {
        "x": x,
        "idx": idx,
        "gathered": torch.gather(x, 1, idx),
        "scattered": torch.zeros(2, 3).scatter_add(1, idx, ones),
        "grad": xf.grad,
        "picked": picked,
        "picked_shared": copy_shared,
        "after_write": edited,
        "scatter_plain": torch.zeros(2, 3).scatter(1, idx, src),
        "scatter_max": torch.zeros(2, 3).scatter_reduce(1, idx, src, reduce="amax"),
        "masked": x[x > 15],
        "logp_picked": picked_logp,
        "loss_gather": (-picked_logp.mean()).item(),
        "loss_ce": F.cross_entropy(logits, targets).item(),
    }


def rows(m: torch.Tensor) -> str:
    """A small matrix on one line, each number by fmt."""
    return "[" + ", ".join("[" + ", ".join(fmt(v + 0) for v in r) + "]" for r in m.tolist()) + "]"


class GatherFilm(Film):
    """The T.07 film: gather pulls, scatter pushes."""

    film_id = "t07_gather"
    title = "T.07  Gather, scatter and advanced indexing"

    def construct(self) -> None:
        """Play the film."""
        self.n = t07_numbers()
        self.theme = get_theme()
        self.promise()
        self.three_grids()
        self.gather_all()
        self.scatter_back()
        self.not_a_view()
        self.duplicates()
        self.cross_entropy()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def named(self, grid: TensorGrid, name: str) -> Text:
        """A name over a grid, kept inside the frame."""
        label = self.mono(name, 22, self.theme.muted_text_color).next_to(grid, UP, buff=0.3)
        for edge, limit in ((label.get_left()[0], -6.8), (label.get_right()[0], 6.8)):
            if abs(edge) > abs(limit):
                label.shift(RIGHT * (limit - edge))
        return label

    def arrow(self, start: Any, end: Any, color: str) -> CurvedArrow:
        """An arc over the grids, from start to end."""
        return CurvedArrow(start, end, angle=-1.0, color=color, stroke_width=3, tip_length=0.18)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("gather pulls. scatter pushes.", 30),
            self.words(
                "The same arrows, run in opposite directions.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Embedding lookups, losses and pooling all fetch numbers by index.")
        self.play(FadeOut(lines))

    # 1 and 2. Three grids, one fetch.
    def three_grids(self) -> None:
        """Storyboard 1 and 2: x, idx and the output; the first fetch."""
        n, t = self.n, self.theme
        x = TensorGrid(n["x"], theme=t).move_to(LEFT * 4.0 + UP * 0.3)
        out = TensorGrid(n["gathered"], theme=t).move_to(RIGHT * 4.0 + UP * 0.3)
        idx = TensorGrid(n["idx"], theme=t).move_to(DOWN * 1.6)
        for cell in out.cells:
            cell.label.set_opacity(0)
        names = VGroup(
            self.named(x, "x"),
            self.named(out, "torch.gather(x, 1, idx)"),
            self.mono("idx", 22, t.muted_text_color).next_to(idx, LEFT, buff=0.3),
        )
        self.play(FadeIn(x), FadeIn(idx), FadeIn(out), FadeIn(names))
        self.say("x is the source, idx says where to read, and the output has idx's shape.")
        box = SurroundingRectangle(idx.cell(0, 0), color=t.highlight_color, buff=0.05)
        self.play(FadeIn(box))
        k = int(n["idx"][0, 0])
        self.say(f"Output cell (0, 0) looks at idx[0, 0] = {k}.")
        fetch = self.arrow(x.cell(0, k).get_top(), out.cell(0, 0).get_top(), t.forward_color)
        source = SurroundingRectangle(x.cell(0, k), color=t.highlight_color, buff=0.05)
        self.play(FadeIn(fetch), FadeIn(source))
        self.play(out.cell(0, 0).label.animate.set_opacity(1))
        got = int(n["gathered"][0, 0])
        self.say(f"With dim=1 the index picks a column, in the same row: x[0, {k}] = {got}.")
        self.play(FadeOut(box), FadeOut(fetch), FadeOut(source))
        self.x, self.idx, self.out, self.names = x, idx, out, names

    # 3. Every arrow.
    def gather_all(self) -> None:
        """Storyboard 3: every arrow; the output filled."""
        n, t = self.n, self.theme
        x, out = self.x, self.out
        arrows = VGroup()
        for i in range(2):
            for j in range(2):
                k = int(n["idx"][i, j])
                arrows.add(
                    self.arrow(x.cell(i, k).get_top(), out.cell(i, j).get_top(), t.forward_color)
                )
        self.play(FadeIn(arrows, lag_ratio=0.3), run_time=2)
        self.play(*(c.label.animate.set_opacity(1) for c in out.cells))
        self.say(f"All four at once: y[i, j] = x[i, idx[i, j]]. Output {rows(n['gathered'])}.")
        self.say("Both cells of row 1 read the same 21. Reading one source twice is fine.")
        self.mark_poster()
        self.play(FadeOut(arrows))

    # 4 and 5. Scatter back.
    def scatter_back(self) -> None:
        """Storyboard 4 and 5: the arrows reversed, adding; gather's backward."""
        n, t = self.n, self.theme
        orange = t.gradient_color
        ones = TensorGrid(torch.ones(2, 2, dtype=torch.int64), theme=t).move_to(self.out)
        zeros = TensorGrid(torch.zeros(2, 3, dtype=torch.int64), theme=t).move_to(self.x)
        new_names = VGroup(
            self.named(zeros, "zeros(2, 3).scatter_add(1, idx, ones)"),
            self.named(ones, "ones"),
            self.names[2],
        )
        self.play(
            ReplacementTransform(self.x, zeros),
            ReplacementTransform(self.out, ones),
            ReplacementTransform(self.names, new_names),
        )
        self.say("Now reverse every arrow. scatter_add pushes each value to the cell idx names.")
        arrows = VGroup()
        for i in range(2):
            for j in range(2):
                k = int(n["idx"][i, j])
                arrows.add(
                    self.arrow(ones.cell(i, j).get_top(), zeros.cell(i, k).get_top(), orange)
                )
        self.play(FadeIn(arrows, lag_ratio=0.3), run_time=2)
        result = TensorGrid(n["scattered"].long(), theme=t).move_to(zeros)
        self.play(
            *(
                ReplacementTransform(a.label, b.label)
                for a, b in zip(zeros.cells, result.cells, strict=True)
            )
        )
        self.play(Flash(result.cell(1, 1), color=orange, flash_radius=0.45))
        self.say("Row 1 sends both its ones to column 1. They land on one cell and add up to 2.")
        grad = self.mono(
            f"gather(x, 1, idx).sum().backward()  ->  x.grad = {rows(n['grad'])}", 21, orange
        ).move_to(DOWN * 2.9 + UP * 0.6)
        self.play(FadeOut(self.idx), FadeOut(new_names[2]), FadeIn(grad))
        self.say("And that is gather's gradient. Its backward pass is this exact scatter_add.")
        self.clear()

    def not_a_view(self) -> None:
        """The misconception: indexing with a list or tensor copies."""
        n, t = self.n, self.theme
        rows_ = CodeLines(
            "x[:, 0:3:2]      # a slice: a view (T.06)",
            f"v = x[:, [2, 0]]  # {rows(n['picked'])}",
            f"same memory as x: {n['picked_shared']}",
            "v[0, 0] = 99",
            f"x is still {rows(n['after_write'])}",
            colors={2: t.highlight_color, 4: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows_[:2]))
        self.say("A common belief: picking columns with a list is a view, just like a slice.")
        self.play(FadeIn(rows_[2:]))
        self.say("It isn't. Indexing with a list or tensor of indices copies into new memory.")
        self.say("Writing into v leaves x alone. To write through, use index_put_ or scatter_.")
        self.clear()

    def duplicates(self) -> None:
        """Edge case: plain scatter with a repeated index; boolean masks."""
        n, t = self.n, self.theme
        rows_ = CodeLines(
            f"src = {rows(torch.tensor(SRC_VALUES))}",
            f"zeros.scatter(1, idx, src)       # {rows(n['scatter_plain'])}",
            f"zeros.scatter_reduce(1, idx, src, 'amax')  # {rows(n['scatter_max'])}",
            f"x[x > 15]                        # {n['masked'].tolist()}  a 1-D copy",
            colors={1: t.error_color, 2: t.highlight_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows_[:2]))
        lost = SRC_VALUES[1][0]
        self.say(
            f"Edge case: plain scatter, repeated index. Row 1 sends {fmt(lost)} and 8 to one cell."
        )
        self.say(f"Only one survives; {fmt(lost)} is lost. Which one wins is not guaranteed.")
        self.play(FadeIn(rows_[2]))
        self.say("When indices repeat, say what to do: scatter_add, or scatter_reduce with amax.")
        self.play(FadeIn(rows_[3]))
        self.say("A boolean mask picks every True cell and returns them as a flat 1-D copy.")
        self.clear()

    def cross_entropy(self) -> None:
        """A deep-learning use: cross-entropy picks the target's log-probability."""
        n, t = self.n, self.theme
        picks = ", ".join(fmt(v) for v in n["logp_picked"].tolist())
        rows_ = CodeLines(
            "logp = logits.log_softmax(dim=1)          # 3 examples, 4 classes",
            f"targets = {TARGETS}",
            "picked = logp.gather(1, targets[:, None])",
            f"# [{picks}]",
            f"-picked.mean()                     = {fmt(n['loss_gather'], 5)}",
            f"F.cross_entropy(logits, targets)   = {fmt(n['loss_ce'], 5)}",
            colors={4: t.highlight_color, 5: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows_[:4]))
        self.say("In deep learning: cross-entropy needs each example's score for its true class.")
        self.play(FadeIn(rows_[4:]))
        self.say("gather picks one log-probability per row. That is the loss PyTorch computes.")
        self.say("And in backward, the gradient goes only to those cells: a scatter.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("gather: y[i, j] = x[i, idx[i, j]], output has idx's shape", 26),
            self.words("scatter_add: the same arrows reversed; hits on one cell add", 26),
            self.words("gather's backward is scatter_add", 26),
            self.words("plain scatter with repeated indices loses values", 26),
            self.words(
                "indexing with a list or tensor copies; slicing is a view",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Pull by index, push by index: two sides of one map.")
        self.wait(1)
