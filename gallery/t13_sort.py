"""T.13 Sorting, top-k and quantiles.

Goal: sort puts values in order and returns where each one came from.
topk takes the k largest without sorting the rest. A quantile is read off
the sorted values: with n values, q sits at position h = q (n - 1), and
when h falls between two bars, the answer is on the straight line between
their tops.

Misunderstanding it corrects: that median() and quantile(0.5) are the same.
For an even count, quantile(0.5) averages the two middle values, 3.5 here,
while median() returns the lower of them, 3.

Steps: six bars with their indices; the sort, with each index travelling
with its bar and the two 1s keeping their order; ranks as argsort of
argsort, worked out by hand; sorting each row of a grid, and gather putting
the values back; top-2 and its indices, the smallest, kthvalue, and k too
large; a slider for q, with h and the interpolation drawn; several q at
once; the misconception, and the interpolation modes that explain it; nan,
which sorts last and spoils median; top-k sampling, and the gradient of
topk, which only reaches the chosen values; a mixture-of-experts router
sending each token to its top 2 experts.

Design choices: bars are blue, the top-k yellow, the quantile line and its
interpolation yellow, nan vermilion. Original indices sit under each bar.

Limits: only linear interpolation is drawn; quantile's other
interpolation modes are shown in code.

Sources: PyTorch docs for ``torch.sort``, ``torch.topk``,
``torch.median``, ``torch.quantile``, ``torch.nanmedian`` and
``torch.kthvalue``; Hyndman and Fan, Sample Quantiles in Statistical
Packages (1996); Shazeer et al., Outrageously Large Neural Networks
(2017). Encyclopedia entry T.13, https://deepmanim.org/concepts/t13.

Render it with:

    manim -qm gallery/t13_sort.py SortFilm
"""

from __future__ import annotations

import math
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    Group,
    Line,
    Rectangle,
    SurroundingRectangle,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import CodeLines, TensorGrid, get_theme
from manim_torch.core.format import fmt

DT = torch.float64
X_VALUES = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]
WITH_NAN = [3.0, float("nan"), 1.0, 4.0]
BASE, UNIT, GAP, LEFT_X = -1.7, 0.4, 1.4, -3.5
SEED = 0
GRID = [[3.0, 1.0, 2.0], [9.0, 7.0, 8.0]]
ROUTER = [[2.0, 0.5, 1.0, -1.0], [0.1, 0.2, 3.0, 2.9], [1.0, 1.5, 0.0, 2.0]]
MODES = ["linear", "lower", "higher", "midpoint", "nearest"]


def t13_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X_VALUES, dtype=DT)
    values, order = x.sort(stable=True)
    top_values, top_index = x.topk(2)
    y = torch.tensor(WITH_NAN, dtype=DT)
    y_sorted, y_order = y.sort()
    xg = x.clone().requires_grad_()
    xg.topk(2).values.sum().backward()
    assert xg.grad is not None
    g = torch.Generator().manual_seed(SEED)
    logits = torch.randn(8, generator=g, dtype=DT)
    k_values, k_index = logits.topk(3)
    masked = torch.full_like(logits, float("-inf"))
    masked[k_index] = k_values
    grid = torch.tensor(GRID, dtype=DT)
    grid_values, grid_index = grid.sort(dim=1)
    try:
        x.topk(7)
        too_many = ""
    except RuntimeError as e:
        too_many = str(e)
    router = torch.tensor(ROUTER, dtype=DT)
    weights, experts = router.topk(2, dim=-1)
    return {
        "ranks": order.argsort().tolist(),
        "descending": x.sort(descending=True).values,
        "grid_values": grid_values,
        "grid_index": grid_index.tolist(),
        "grid_gather_same": bool(torch.equal(grid.gather(1, grid_index), grid_values)),
        "smallest": x.topk(2, largest=False).values,
        "too_many": too_many,
        "quartiles": x.quantile(torch.tensor([0.25, 0.5, 0.75], dtype=DT)).tolist(),
        "modes": {m: x.quantile(0.5, interpolation=m).item() for m in MODES},
        "experts": experts.tolist(),
        "expert_weights": weights.softmax(-1),
        "x": x,
        "sorted": values,
        "order": order,
        "top_values": top_values,
        "top_index": top_index,
        "quantiles": {str(q): x.quantile(q).item() for q in (0.0, 0.3, 0.5, 1.0)},
        "median": x.median().item(),
        "kth2": x.kthvalue(2).values.item(),
        # Lists, not tensors: they hold nan, which a trace can't read back.
        "nan_sorted": y_sorted.tolist(),
        "nan_order": y_order.tolist(),
        "nan_median": y.median().item(),
        "nanmedian": y.nanmedian().item(),
        "topk_grad": xg.grad,
        "logits": logits,
        "kept": sorted(k_index.tolist()),
        "kept_probs": masked.softmax(0),
    }


class SortFilm(Film):
    """The T.13 film: order, the k largest, and reading quantiles."""

    film_id = "t13_sort"
    title = "T.13  Sorting, top-k and quantiles"

    def construct(self) -> None:
        """Play the film."""
        self.n = t13_numbers()
        self.theme = get_theme()
        self.promise()
        self.sort_bars()
        self.ranks()
        self.topk()
        self.rows()
        self.topk_more()
        self.quantile()
        self.median()
        self.modes()
        self.nan()
        self.sampling()
        self.router()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def x_at(self, k: float) -> float:
        """Where slot k sits across the screen."""
        return LEFT_X + k * GAP

    def bar(self, value: float, slot: int, index: int, color: str | None = None) -> VGroup:
        """A bar with its value on top and its original index under it."""
        t = self.theme
        c = color or t.forward_color
        body = Rectangle(width=0.8, height=value * UNIT, stroke_width=1.5, color=c)
        body.set_fill(c, opacity=0.45).move_to([self.x_at(slot), BASE + value * UNIT / 2, 0])
        top = self.words(fmt(value), 22).next_to(body, UP, buff=0.08)
        idx = self.mono(str(index), 18, t.muted_text_color).move_to(
            [self.x_at(slot), BASE - 0.3, 0]
        )
        return VGroup(body, top, idx)

    def floor_line(self) -> Line:
        """The baseline the bars stand on."""
        return Line(
            [self.x_at(0) - 0.7, BASE, 0],
            [self.x_at(5) + 0.7, BASE, 0],
            color=self.theme.stroke_color,
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("Sort the values, and remember where each came from.", 30),
            self.words(
                "Then top-k, medians and quantiles are read straight off.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Top-k sampling, percentiles and robust statistics all start from order.")
        self.say("The trick is to keep the indices. They say where each value came from.")
        self.say("And a median is not always what you think. We will see why.")
        self.play(FadeOut(lines))

    # 1 and 2. Sort.
    def sort_bars(self) -> None:
        """Storyboard 1 and 2: unsorted bars; the sort, indices travelling."""
        n, t = self.n, self.theme
        x = n["x"].tolist()
        bars = [self.bar(v, k, k) for k, v in enumerate(x)]
        label = self.mono("index", 18, t.muted_text_color).move_to(
            [self.x_at(0) - 1.2, BASE - 0.3, 0]
        )
        self.play(FadeIn(self.floor_line()), FadeIn(VGroup(*bars)), FadeIn(label))
        self.say("Six values. Under each bar, its index: where it sits in x.")
        code = self.mono("values, indices = x.sort(stable=True)", 22).move_to(UP * 2.6)
        self.play(FadeIn(code))
        order = n["order"].tolist()
        moves = []
        for slot, k in enumerate(order):
            moves.append(bars[k].animate.move_to([self.x_at(slot), bars[k].get_center()[1], 0]))
        self.play(*moves, run_time=2.5, path_arc=0.8)
        self.say(f"Sorted: {self.vec(n['sorted'])}. Each index travelled with its bar.")
        self.say(f"So indices reads {order}: where each sorted value came from.")
        ties = VGroup(bars[1], bars[3])
        box = SurroundingRectangle(ties, color=t.highlight_color, buff=0.1)
        self.play(FadeIn(box))
        self.say(
            "The two 1s keep their first order, index 1 then 3. That is what stable=True promises."
        )
        self.play(FadeOut(box), FadeOut(code))
        self.bars = bars

    def vec(self, v: torch.Tensor) -> str:
        """A short tensor as [a, b, ...]."""
        return "[" + ", ".join(fmt(a) for a in v.tolist()) + "]"

    def ranks(self) -> None:
        """A worked example: ranks as argsort of argsort."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        ranks = n["ranks"]
        order = n["order"].tolist()
        rows = CodeLines(
            f"indices = {order}           # who sits in each place",
            f"ranks = indices.argsort()   # {ranks}   the place of each value",
            colors={1: yellow},
            font_size=21,
        ).move_to(UP * 2.7)
        self.play(FadeIn(rows[0]))
        self.say("indices answers: who sits in place 0, 1, 2? Now ask the opposite question.")
        self.say("Where did x[0], the 3, end up? Find 0 in indices: it is at place 2.")
        box = SurroundingRectangle(self.bars[0], color=yellow, buff=0.08)
        self.play(FadeIn(rows[1]), FadeIn(box))
        self.say(
            f"Sorting indices does that for every value at once: ranks = {ranks}. x[0] has rank 2."
        )
        self.say("Ranks turn scores into places: who came first, second, third.")
        self.play(FadeOut(rows), FadeOut(box))

    # 3. Top-k.
    def topk(self) -> None:
        """Storyboard 3: the two largest and their indices."""
        n, t = self.n, self.theme
        idx = n["top_index"].tolist()
        code = self.mono(
            f"x.topk(2)   # values {self.vec(n['top_values'])}, indices {idx}", 22
        ).move_to(UP * 2.6)
        self.play(
            FadeIn(code),
            *(self.bars[k][0].animate.set_color(t.highlight_color) for k in idx),
        )
        self.say(f"topk(2): the two largest, {self.vec(n['top_values'])}, at indices {idx} of x.")
        self.say("It finds them without sorting everything, which matters when k is small.")
        self.play(
            FadeOut(code),
            *(self.bars[k][0].animate.set_color(t.forward_color) for k in idx),
        )
        keep = set(self.foreground_mobjects)
        self.saved = Group(*(m for m in self.mobjects if m not in keep))
        self.play(FadeOut(self.saved))

    def rows(self) -> None:
        """Sort each row of a grid; gather puts the values back."""
        n, t = self.n, self.theme
        grids = VGroup(
            TensorGrid(torch.tensor(GRID, dtype=DT), theme=t),
            TensorGrid(n["grid_values"], theme=t),
            TensorGrid(torch.tensor(n["grid_index"]), theme=t),
        ).arrange(RIGHT, buff=1.2)
        grids.move_to(UP * 0.8)
        names = VGroup(
            *(
                self.mono(text, 20, t.muted_text_color).next_to(g, UP, buff=0.3)
                for text, g in zip(["M", "values", "indices"], grids, strict=True)
            )
        )
        code = self.mono("values, indices = M.sort(dim=1)", 22).move_to(UP * 2.6)
        self.play(FadeIn(grids[0]), FadeIn(names[0]), FadeIn(code))
        self.say("On a grid, sort works along one axis. dim=1 sorts each row on its own.")
        self.play(FadeIn(grids[1:]), FadeIn(names[1:]))
        self.say("Both rows had the same pattern, so both index rows read 1, 2, 0.")
        check = self.mono(
            f"M.gather(1, indices) == values: {n['grid_gather_same']}", 22, t.highlight_color
        ).move_to(DOWN * 1.3)
        self.play(FadeIn(check))
        self.say("gather, from film T.07, uses those indices to fetch the sorted values back.")
        self.say("One call sorts every row of a batch, however many rows there are.")
        self.clear()

    def topk_more(self) -> None:
        """Other ways to pick: smallest, kthvalue, descending, and k too large."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"x.topk(2, largest=False).values   # {self.vec(n['smallest'])}",
            f"x.kthvalue(2).values              # {fmt(n['kth2'])}, the 2nd smallest",
            f"x.sort(descending=True).values    # {self.vec(n['descending'])}",
            "x.topk(7)",
            f"# RuntimeError: {n['too_many']}",
            colors={4: t.error_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("largest=False gives the smallest instead. kthvalue picks the k-th smallest.")
        self.say("descending=True sorts the other way round.")
        self.say("median() is kthvalue at the middle place: the 3rd smallest of 6 is 3.")
        self.play(FadeIn(rows[3:]))
        self.say("Edge case: asking for 7 of 6 values is an error, not a shorter answer.")
        self.play(FadeOut(rows))
        self.play(FadeIn(self.saved))

    # 4. Quantile.
    def quantile(self) -> None:
        """Storyboard 4: a q slider, h, and the interpolation."""
        n, t = self.n, self.theme
        yellow = t.highlight_color
        values = n["sorted"].tolist()
        x = n["x"]
        q = ValueTracker(0.0)

        def readout() -> VGroup:
            qq = q.get_value()
            h = qq * (len(values) - 1)
            got = x.quantile(qq).item()
            return (
                VGroup(
                    self.mono(f"q = {qq:.2f}", 22),
                    self.mono(f"h = q x 5 = {h:.2f}", 22),
                    self.mono(f"x.quantile(q) = {fmt(got)}", 22, yellow),
                )
                .arrange(RIGHT, buff=0.6)
                .move_to(UP * 2.6)
            )

        def marker() -> VGroup:
            qq = q.get_value()
            h = qq * (len(values) - 1)
            lo, hi = math.floor(h), min(math.ceil(h), len(values) - 1)
            got = x.quantile(qq).item()
            px = self.x_at(h)
            parts = VGroup(
                Line([px, BASE, 0], [px, BASE + got * UNIT, 0], color=yellow, stroke_width=4),
                Dot([px, BASE + got * UNIT, 0], color=yellow, radius=0.08),
            )
            if hi != lo:
                parts.add(
                    DashedLine(
                        [self.x_at(lo), BASE + values[lo] * UNIT, 0],
                        [self.x_at(hi), BASE + values[hi] * UNIT, 0],
                        color=yellow,
                    )
                )
            return parts

        board = always_redraw(readout)
        line = always_redraw(marker)
        self.add(board, line)
        self.say("A quantile asks: what value sits a fraction q of the way along the sorted bars?")
        self.play(q.animate.set_value(0.3), run_time=2)
        self.say("q = 0.3: h = 0.3 x 5 = 1.5, halfway between the bars at positions 1 and 2.")
        self.say(f"The straight line between their tops gives {fmt(n['quantiles']['0.3'])}.")
        self.mark_poster()
        self.play(q.animate.set_value(1.0), run_time=2)
        self.say(
            f"q = 1 is the largest value, {fmt(n['quantiles']['1.0'])}. q = 0 is the smallest."
        )
        self.play(q.animate.set_value(0.5), run_time=1.5)
        self.say(
            f"q = 0.5: h = 2.5, between 3 and 4. quantile(0.5) = {fmt(n['quantiles']['0.5'])}."
        )
        self.remove(board)
        self.board = readout()
        self.add(self.board)

    def median(self) -> None:
        """Storyboard 5 and the misconception: median is not quantile(0.5)."""
        n, t = self.n, self.theme
        red = t.error_color
        third = self.bars[int(n["order"][2])]
        box = SurroundingRectangle(third, color=red, buff=0.08)
        note = self.mono(f"x.median() = {fmt(n['median'])}", 22, red).next_to(
            self.board, DOWN, buff=0.2
        )
        self.say("A common belief: median() is just quantile(0.5).")
        self.play(FadeIn(box), FadeIn(note))
        self.say(f"With an even count, median() gives the lower middle value: {fmt(n['median'])}.")
        self.say(
            "quantile averages them. The median is always one of your values; quantile may not be."
        )
        self.clear()

    def modes(self) -> None:
        """Interpolation modes, and several q at once."""
        n, t = self.n, self.theme
        m = n["modes"]
        rows = CodeLines(
            "x.quantile(0.5, interpolation=...)     # h = 2.5, between 3 and 4",
            *(f"  {name:<10} # {fmt(m[name])}" for name in MODES),
            "x.quantile(tensor([0.25, 0.5, 0.75]))  # ["
            + ", ".join(fmt(v) for v in n["quartiles"])
            + "]",
            colors={2: t.highlight_color, 6: t.forward_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:6]))
        self.say("The difference is a choice of rule, called interpolation. linear is the default.")
        self.say("lower is what median() does. nearest rounds 2.5 to the even place, 2, so 3.")
        self.play(FadeIn(rows[6]))
        self.say("Pass a tensor of q values to get several quantiles in one call: the quartiles.")
        self.clear()

    def nan(self) -> None:
        """Edge case: nan sorts last and spoils median."""
        n, t = self.n, self.theme

        def show(v: list[float]) -> str:
            return "[" + ", ".join(fmt(a) for a in v) + "]"

        rows = CodeLines(
            f"y = {show(WITH_NAN)}",
            f"y.sort()        # values {show(n['nan_sorted'])}, indices {n['nan_order']}",
            f"y.median()      # {fmt(n['nan_median'])}",
            f"y.nanmedian()   # {fmt(n['nanmedian'])}",
            colors={2: t.error_color, 3: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Edge case: a nan. sort puts it last, as if it were bigger than everything.")
        self.play(FadeIn(rows[2:]))
        self.say("median() and quantile() return nan. nanmedian and nanquantile skip it.")
        self.clear()

    def sampling(self) -> None:
        """A deep-learning use: top-k sampling, and the gradient of topk."""
        n, t = self.n, self.theme
        probs = ", ".join(fmt(v) for v in n["kept_probs"].tolist())
        rows = CodeLines(
            "values, idx = logits.topk(3)          # 8 tokens, keep 3",
            "masked = full(-inf); masked[idx] = values",
            f"masked.softmax(0)   # [{probs}]",
            f"kept tokens: {n['kept']}",
            "x.topk(2).values.sum().backward()",
            f"x.grad = {self.vec(n['topk_grad'])}",
            colors={3: t.highlight_color, 5: t.gradient_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:4]))
        self.say("In deep learning: top-k sampling keeps the k most likely next tokens.")
        self.say("Every other logit is set to minus infinity, so softmax gives it probability 0.")
        self.play(FadeIn(rows[4:]))
        self.say(
            "And topk's gradient goes only to the values it picked: 1 there, 0 everywhere else."
        )
        self.clear()

    def router(self) -> None:
        """A second deep-learning use: a mixture-of-experts router."""
        n, t = self.n, self.theme
        weights = (
            "["
            + ", ".join(
                "[" + ", ".join(fmt(v, 2) for v in row) + "]"
                for row in n["expert_weights"].tolist()
            )
            + "]"
        )
        router = TensorGrid(torch.tensor(ROUTER, dtype=DT), theme=t).scale(1.4).move_to(UP * 1.2)
        name = self.mono("router scores: 3 tokens x 4 experts", 20, t.muted_text_color).next_to(
            router, UP, buff=0.3
        )
        self.play(FadeIn(router), FadeIn(name))
        self.say("One more: a mixture-of-experts layer sends each token to only a few experts.")
        boxes = VGroup(
            *(
                SurroundingRectangle(router.cell(i, j), color=t.highlight_color, buff=0.04)
                for i, row in enumerate(n["experts"])
                for j in row
            )
        )
        rows = CodeLines(
            "w, experts = scores.topk(2, dim=-1)",
            f"experts = {n['experts']}",
            f"w.softmax(-1) = {weights}",
            colors={1: t.highlight_color},
            font_size=21,
        ).next_to(router, DOWN, buff=0.6)
        self.play(FadeIn(boxes), FadeIn(rows[:2]))
        self.say("topk along the last axis picks each token's two best experts, row by row.")
        self.play(FadeIn(rows[2]))
        self.say("A softmax over just those two scores says how much each expert counts.")
        self.say("Token 0 picks experts 0 and 2, scores 2 and 1: weights 0.73 and 0.27.")
        self.say("The other experts never run for that token. That is how these models stay fast.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("sort returns values and where they came from; stable keeps ties", 26),
            self.words("topk(k): the k largest and their indices; argsort twice gives ranks", 26),
            self.words("quantile(q): position q(n - 1), straight line between neighbours", 26),
            self.words("nan sorts last; nanmedian and nanquantile skip it", 26),
            self.words(
                "median() takes the lower middle; quantile(0.5) averages",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Put things in order, and every rank is one look away.")
        self.wait(1)
