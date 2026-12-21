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
idx = 2 and fetching 12; every arrow, filling the output; the same rule
with dim=0, where the index picks a row; an index that is out of range;
the arrows reversed as scatter_add, with the double hit in row 1 summing
to 2; the gradient of gather, which is that same scatter; the
misconception, and how writing with x[...] = ... does go into x; two lists
of indices taken as pairs, and how they match gather and index_select;
plain scatter with a repeated index, where one value is lost, and boolean
masks; an embedding lookup and its gradient; cross-entropy picking each
target's log-probability with gather.

Design choices: gather arrows are blue, like forward values; scatter arrows
are orange, like gradients, since scatter_add is gather's backward. The
index being read is yellow. A lost value is vermilion.

Limits: only 2-D tensors are drawn. index_add and take_along_dim are
shown in code, not drawn.

Sources: PyTorch docs for ``torch.gather``, ``torch.Tensor.scatter_add_``,
``torch.Tensor.scatter_``, ``torch.Tensor.scatter_reduce_``,
``torch.masked_select``, ``torch.index_select``,
``torch.Tensor.index_put_``, ``torch.nn.Embedding`` and
``torch.nn.functional.cross_entropy``;
PyTorch notes on indexing. Encyclopedia entry T.07,
https://deepmanim.org/concepts/t07.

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
IDX_ROWS = [[1, 0, 1]]
BAD_IDX = [[3, 0], [1, 1]]
TOKENS = [2, 0, 2]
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
    try:
        torch.gather(x, 1, torch.tensor(BAD_IDX))
        out_of_range = ""
    except RuntimeError as e:
        out_of_range = str(e).splitlines()[0]
    masked_write = x.clone()
    masked_write[x > 15] = 0
    list_write = x.clone()
    list_write[:, [2, 0]] = -1
    acc = torch.zeros(2, 3)
    acc.index_put_((torch.tensor([1, 1]), torch.tensor([1, 1])), src[1], accumulate=True)
    emb = torch.nn.Embedding(4, 3)
    with torch.no_grad():
        emb.weight.copy_(torch.arange(12.0).reshape(4, 3))
    tokens = torch.tensor(TOKENS)
    looked_up = emb(tokens)
    looked_up.sum().backward()
    assert emb.weight.grad is not None
    return {
        "x": x,
        "gathered_rows": torch.gather(x, 0, torch.tensor(IDX_ROWS)),
        "out_of_range": out_of_range,
        "pairs": x[[0, 1], [2, 0]],
        "rows_swapped": x[[1, 0]],
        "broadcast": x[torch.tensor([[0], [1]]), torch.tensor([[2, 0]])],
        "index_select": torch.index_select(x, 1, torch.tensor([2, 0])),
        "take_along": torch.take_along_dim(x, idx, 1),
        "masked_write": masked_write,
        "list_write": list_write,
        "index_put_acc": acc,
        "emb_weight": emb.weight.detach().clone(),
        "looked_up": looked_up.detach(),
        "lookup_same": bool(torch.equal(emb.weight[tokens], looked_up)),
        "emb_grad": emb.weight.grad,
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
        self.gather_rows()
        self.out_of_range()
        self.scatter_back()
        self.not_a_view()
        self.pairs()
        self.duplicates()
        self.embedding()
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

    def named(self, grid: TensorGrid, name: str, below: bool = False) -> Text:
        """A name over (or under) a grid, kept inside the frame."""
        side = DOWN if below else UP
        label = self.mono(name, 22, self.theme.muted_text_color).next_to(grid, side, buff=0.3)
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
        self.say("gather reads numbers by index. scatter writes them by index.")
        self.say("By the end you will see why one is the backward pass of the other.")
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
            self.named(out, "torch.gather(x, 1, idx)", below=True),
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
        self.say("Notice: idx has 2 columns, x has 3. The output follows idx, not x.")
        self.play(FadeOut(arrows))
        self.clear()

    def gather_rows(self) -> None:
        """The same rule with dim=0: the index picks a row."""
        n, t = self.n, self.theme
        x = TensorGrid(n["x"], theme=t).move_to(LEFT * 3.6 + UP * 0.6)
        idx = TensorGrid(torch.tensor(IDX_ROWS), theme=t).move_to(DOWN * 1.9)
        out = TensorGrid(n["gathered_rows"], theme=t).move_to(RIGHT * 3.6 + UP * 0.6)
        for cell in out.cells:
            cell.label.set_opacity(0)
        names = VGroup(
            self.named(x, "x"),
            self.named(out, "torch.gather(x, 0, idx)", below=True),
            self.mono("idx", 22, t.muted_text_color).next_to(idx, LEFT, buff=0.3),
        )
        self.play(FadeIn(x), FadeIn(idx), FadeIn(out), FadeIn(names))
        self.say("Change dim to 0, and the index picks a row instead. The column stays fixed.")
        formula = self.mono("y[i, j] = x[idx[i, j], j]", 22, t.highlight_color).to_edge(
            DOWN, buff=1.3
        )
        self.play(FadeIn(formula))
        arrows = VGroup()
        for j in range(3):
            k = int(IDX_ROWS[0][j])
            arrows.add(
                self.arrow(x.cell(k, j).get_top(), out.cell(0, j).get_top(), t.forward_color)
            )
        self.play(FadeIn(arrows, lag_ratio=0.4), run_time=2)
        self.play(*(c.label.animate.set_opacity(1) for c in out.cells))
        got = n["gathered_rows"].tolist()[0]
        self.say(f"Column 0 reads row 1, column 1 reads row 0, column 2 reads row 1: {got}.")
        self.say("This is how you pick one value per column, like the best class of each.")
        self.clear()

    def out_of_range(self) -> None:
        """Edge case: an index past the end raises an error."""
        n, t = self.n, self.theme
        rows_ = CodeLines(
            f"idx = {BAD_IDX}",
            "torch.gather(x, 1, idx)",
            f"# RuntimeError: {n['out_of_range']}",
            colors={2: t.error_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows_[:2]))
        self.say("Edge case: x has 3 columns, numbered 0, 1 and 2. What does index 3 read?")
        self.play(FadeIn(rows_[2]))
        self.say("Nothing. On the CPU PyTorch stops with an error that names the bad index.")
        self.say("On a GPU the same mistake can show up as a vaguer device error.")
        self.clear()

    # 4 and 5. Scatter back.
    def scatter_back(self) -> None:
        """Storyboard 4 and 5: the arrows reversed, adding; gather's backward."""
        n, t = self.n, self.theme
        orange = t.gradient_color
        ones = TensorGrid(torch.ones(2, 2, dtype=torch.int64), theme=t).move_to(
            RIGHT * 4.0 + UP * 0.3
        )
        zeros = TensorGrid(torch.zeros(2, 3, dtype=torch.int64), theme=t).move_to(
            LEFT * 4.0 + UP * 0.3
        )
        self.idx = TensorGrid(n["idx"], theme=t).move_to(DOWN * 1.6)
        new_names = VGroup(
            self.named(zeros, "zeros(2, 3).scatter_add(1, idx, ones)"),
            self.named(ones, "ones"),
            self.mono("idx", 22, t.muted_text_color).next_to(self.idx, LEFT, buff=0.3),
        )
        self.play(FadeIn(zeros), FadeIn(ones), FadeIn(self.idx), FadeIn(new_names))
        self.say("Back to dim=1 and the same idx. Start from zeros, and a 1 for every arrow.")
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
        self.say("Each x cell gets a 1 for every time gather read it. x[1, 1] was read twice.")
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
        self.say("Writing into v leaves x alone.")
        self.clear()
        rows_ = CodeLines(
            f"x[:, [2, 0]] = -1   # {rows(n['list_write'])}",
            f"x[x > 15] = 0       # {rows(n['masked_write'])}",
            "z.index_put_((rows, cols), vals, accumulate=True)",
            f"# both 7 and 8 go to z[1, 1]: {rows(n['index_put_acc'])}",
            colors={0: t.highlight_color, 1: t.highlight_color, 3: t.gradient_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows_[:2]))
        self.say("But on the left of an equals sign, the same index writes straight into x.")
        self.say(
            "Reading with a list makes a copy. Assigning with a list or a mask writes in place."
        )
        self.play(FadeIn(rows_[2:]))
        self.say(
            f"index_put_ with accumulate=True adds repeated hits: 7 plus 8 is "
            f"{fmt(n['index_put_acc'][1, 1].item())}."
        )
        self.clear()

    def pairs(self) -> None:
        """Two lists of indices are read as pairs; how that matches gather."""
        n, t = self.n, self.theme
        x = TensorGrid(n["x"], theme=t)
        rows_ = CodeLines(
            f"x[[0, 1], [2, 0]]                 # {n['pairs'].tolist()}",
            f"x[[1, 0]]                         # {rows(n['rows_swapped'])}",
            f"x[[[0], [1]], [[2, 0]]]           # {rows(n['broadcast'])}",
            f"torch.index_select(x, 1, [2, 0])  # {rows(n['index_select'])}",
            f"torch.take_along_dim(x, idx, 1)   # {rows(n['take_along'])}",
            colors={0: t.highlight_color, 2: t.forward_color},
            font_size=20,
        )
        VGroup(x, rows_).arrange(RIGHT, buff=0.7).move_to(UP * 0.3)
        name = self.named(x, "x")
        self.play(FadeIn(x), FadeIn(name), FadeIn(rows_[0]))
        self.say("Two lists in two places are read as pairs: (0, 2) and (1, 0).")
        marks = VGroup(
            SurroundingRectangle(x.cell(0, 2), color=t.highlight_color, buff=0.05),
            SurroundingRectangle(x.cell(1, 0), color=t.highlight_color, buff=0.05),
        )
        self.play(FadeIn(marks))
        self.say(f"So you get two numbers, {n['pairs'].tolist()}, not a 2 by 2 block.")
        self.play(FadeOut(marks), FadeIn(rows_[1]))
        self.say("One list alone picks whole rows. Here it swaps them.")
        self.play(FadeIn(rows_[2]))
        self.say("Shape the lists as a column, (2, 1), and a row, (1, 2).")
        self.say("They broadcast like any tensors, into a 2 by 2 block: the same as x[:, [2, 0]].")
        self.play(FadeIn(rows_[3:]))
        self.say("index_select takes the same columns for every row.")
        self.say("take_along_dim lets each row choose its own: it is gather under another name.")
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

    def embedding(self) -> None:
        """A deep-learning use: an embedding lookup and its gradient."""
        n, t = self.n, self.theme
        orange = t.gradient_color
        weight = TensorGrid(n["emb_weight"], theme=t).move_to(LEFT * 4.0 + UP * 0.4)
        out = TensorGrid(n["looked_up"], theme=t).move_to(RIGHT * 1.0 + UP * 0.4)
        names = VGroup(
            self.named(weight, "E.weight: 4 words x 3"),
            self.named(out, f"E(tokens), tokens = {TOKENS}"),
        )
        self.play(FadeIn(weight), FadeIn(names[0]))
        self.say("In deep learning: an embedding table keeps one row of numbers per word.")
        self.play(FadeIn(out), FadeIn(names[1]))
        arrows = VGroup()
        for i, k in enumerate(TOKENS):
            arrows.add(
                self.arrow(
                    weight.cell(k, 2).get_right(), out.cell(i, 0).get_left(), t.forward_color
                )
            )
        self.play(FadeIn(arrows, lag_ratio=0.3), run_time=1.5)
        self.say(
            f"Looking up the tokens {TOKENS} copies rows 2, 0 and 2. It is E.weight[tokens]: "
            f"{n['lookup_same']}."
        )
        self.play(FadeOut(arrows), FadeOut(out), FadeOut(names[1]))
        grad = TensorGrid(n["emb_grad"], theme=t).move_to(RIGHT * 2.5 + UP * 0.4)
        gname = self.named(grad, "E.weight.grad")
        self.play(FadeIn(grad), FadeIn(gname))
        box = SurroundingRectangle(VGroup(*(grad.cell(2, j) for j in range(3))), color=orange)
        self.play(FadeIn(box))
        self.say("Call .sum().backward() on the looked-up rows, and the arrows reverse.")
        self.say("Word 2 was used twice, so its row gets 2s. Word 0 was used once.")
        self.say("Words that never appeared get zeros: the gradient is a scatter_add again.")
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
        self.say("One more: cross-entropy needs each example's score for its true class.")
        self.play(FadeIn(rows_[4:]))
        self.say("gather picks one log-probability per row. That is the loss PyTorch computes.")
        self.say("And in backward, the gradient goes only to those cells: a scatter.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("gather: y[i, j] = x[i, idx[i, j]], output has idx's shape", 26),
            self.words("scatter_add: the same arrows reversed; hits on one cell add", 26),
            self.words("gather's backward is scatter_add; dim says which axis idx picks", 26),
            self.words("two index lists are read as pairs; assigning with them writes", 26),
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
