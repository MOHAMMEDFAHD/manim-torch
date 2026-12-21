"""T.12 Scans (prefix operations).

Goal: a scan keeps a running result. cumsum's k-th output is the sum of
everything up to and including x[k], so each bar of the running total is
the one before it plus one more input. cumprod, cummax and logcumsumexp
do the same with another operation. A GPU doesn't add left to right: it
can scan in log n rounds, each adding a neighbour twice as far away.

Misunderstanding it corrects: that diff undoes cumsum. torch.diff of the
running total gives the differences between neighbours, so it is one
value short: x[0] is lost. Passing prepend=0 gives the input back whole.

Steps: eight input bars; the running total built bar by bar; diff, which
recovers all but the first; the misconception; the sum of any stretch as
the difference of two totals, worked out by hand; the exclusive scan and
start offsets; cumsum along each axis of a grid; a scan run backwards with
flip; three rounds of a parallel scan with steps 1, 2 and 4; cummax and
cumprod; logcumsumexp where log(cumsum(exp)) overflows; nucleus sampling,
which keeps tokens until their running probability passes p; position ids
counted from an attention mask.

Design choices: input bars are blue, running totals white, the bar being
added yellow. The missing first value and the overflow are vermilion.

Limits: the parallel scan is the textbook Hillis-Steele scheme, shown to
explain the idea; it is not a claim about the exact kernel PyTorch runs.

Sources: PyTorch docs for ``torch.cumsum``, ``torch.diff``,
``torch.cummax``, ``torch.cumprod`` and ``torch.logcumsumexp``; Hillis and
Steele, Data Parallel Algorithms (1986); Holtzman et al., The Curious Case
of Neural Text Degeneration (2020). Encyclopedia entry T.12,
https://deepmanim.org/concepts/t12.

Render it with:

    manim -qm gallery/t12_scans.py ScanFilm
"""

from __future__ import annotations

from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    FadeIn,
    FadeOut,
    Line,
    Rectangle,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import CodeLines, TensorGrid, get_theme
from manim_torch.core.format import fmt

X_VALUES = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]
BIG = [1000.0, 1001.0, 1002.0]
PROBS = [0.05, 0.5, 0.1, 0.2, 0.15]
TOP_P = 0.9
GAP = 1.15
LEFT_X = -4.0


def hillis_steele(x: torch.Tensor) -> list[torch.Tensor]:
    """Each round of a Hillis-Steele scan: add the value d places back."""
    rounds = [x.clone()]
    d = 1
    while d < len(x):
        y = rounds[-1].clone()
        y[d:] = rounds[-1][d:] + rounds[-1][:-d]
        rounds.append(y)
        d *= 2
    return rounds


def t12_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(X_VALUES)
    total = x.cumsum(0)
    big = torch.tensor(BIG)
    probs = torch.tensor(PROBS)
    sorted_p, order = probs.sort(descending=True)
    running = sorted_p.cumsum(0)
    keep = (running - sorted_p) < TOP_P
    m = torch.tensor([[1, 2, 3], [4, 5, 6]])
    rewards = torch.tensor([1.0, 0.0, 2.0, 1.0])
    lengths = torch.tensor([3, 1, 4])
    ends = lengths.cumsum(0)
    mask = torch.tensor([0, 0, 1, 1, 1])
    flags = torch.tensor([True, False, True])
    return {
        "range_sum": (total[5] - total[1]).item(),
        "range_direct": x[2:6].sum().item(),
        "exclusive": (total - x).tolist(),
        "starts": (ends - lengths).tolist(),
        "ends": ends.tolist(),
        "m": m,
        "m_cum0": m.cumsum(0),
        "m_cum1": m.cumsum(1),
        "to_go": rewards.flip(0).cumsum(0).flip(0).tolist(),
        "rewards": rewards.tolist(),
        "flag_count": flags.cumsum(0).tolist(),
        "flag_dtype": str(flags.cumsum(0).dtype).replace("torch.", ""),
        "positions": (mask.cumsum(-1) - 1).tolist(),
        "x": x,
        "total": total,
        "diff": torch.diff(total),
        "diff_prepend": torch.diff(total, prepend=torch.zeros(1)),
        "rounds": hillis_steele(x),
        "cummax": x.cummax(0).values,
        "cumprod": torch.tensor([1.0, 2.0, 3.0, 4.0]).cumprod(0),
        # A list, not a tensor: it holds inf, which a trace can't read back as a tensor.
        "naive": torch.log(torch.exp(big).cumsum(0)).tolist(),
        "stable": torch.logcumsumexp(big, 0),
        "sorted_p": sorted_p,
        "running_p": running,
        "keep": keep,
        "kept_tokens": order[keep].tolist(),
    }


class ScanFilm(Film):
    """The T.12 film: running totals, and how to undo them."""

    film_id = "t12_scans"
    title = "T.12  Scans (prefix operations)"

    def construct(self) -> None:
        """Play the film."""
        self.n = t12_numbers()
        self.theme = get_theme()
        self.promise()
        self.running_total()
        self.diff_back()
        self.range_sum()
        self.exclusive()
        self.axes_and_direction()
        self.parallel()
        self.others()
        self.nucleus()
        self.positions()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def x_at(self, k: int) -> float:
        """The centre of bar k."""
        return LEFT_X + k * GAP

    def bar(
        self, k: int, low: float, high: float, base: float, unit: float, color: str
    ) -> Rectangle:
        """A bar for position k from value low to value high, on a baseline."""
        height = max((high - low) * unit, 0.01)
        bar = Rectangle(width=0.7, height=height, stroke_width=1.5, color=color)
        bar.set_fill(color, opacity=0.45)
        return bar.move_to([self.x_at(k), base + (low * unit) + height / 2, 0])

    def baseline(self, y: float) -> Line:
        """A floor for a row of bars."""
        return Line(
            [self.x_at(0) - 0.6, y, 0], [self.x_at(7) + 0.6, y, 0], color=self.theme.stroke_color
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("A scan keeps a running total.", 30),
            self.words(
                "Each output is the one before it, plus one more input.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("cumsum, cumprod, cummax: one loop, many operations.")
        self.say("A running total turns any stretch sum into one subtraction.")
        self.say("We will build one, undo it, and see how a GPU builds it in a few rounds.")
        self.play(FadeOut(lines))

    # 1 and 2. The running total.
    def running_total(self) -> None:
        """Storyboard 1 and 2: input bars; the running total builds."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        top_base, top_unit = 1.2, 0.17
        low_base, low_unit = -2.8, 0.078
        x, total = n["x"].tolist(), n["total"].tolist()
        top = VGroup(*(self.bar(k, 0, v, top_base, top_unit, blue) for k, v in enumerate(x)))
        top_labels = VGroup(
            *(self.words(fmt(v), 20).next_to(b, UP, buff=0.08) for v, b in zip(x, top, strict=True))
        )
        name = self.mono("x", 22, t.muted_text_color).move_to(
            [self.x_at(0) - 1.2, top_base + 0.6, 0]
        )
        self.play(FadeIn(self.baseline(top_base)), FadeIn(top), FadeIn(top_labels), FadeIn(name))
        self.say("Eight numbers, as bars.")
        floor = self.baseline(low_base)
        low_name = self.mono("x.cumsum(0)", 20, t.muted_text_color).next_to(
            [self.x_at(0) - 0.6, low_base + 0.3, 0], LEFT, buff=0.1
        )
        self.play(FadeIn(floor), FadeIn(low_name))
        running = 0.0
        bars, labels = VGroup(), VGroup()
        for k, v in enumerate(x):
            fast = k > 2
            if running:
                old = self.bar(k, 0, running, low_base, low_unit, t.text_color)
                self.play(FadeIn(old), run_time=0.3 if fast else 0.6)
            else:
                old = VGroup()
            piece = top[k].copy().set_color(yellow).set_fill(yellow, opacity=0.6)
            target = self.bar(k, running, running + v, low_base, low_unit, yellow)
            self.play(ReplacementTransform(piece, target), run_time=0.5 if fast else 1.0)
            running = total[k]
            whole = self.bar(k, 0, running, low_base, low_unit, t.text_color)
            label = self.words(fmt(running), 20).next_to(whole, UP, buff=0.08)
            self.play(
                FadeOut(old),
                ReplacementTransform(target, whole),
                FadeIn(label),
                run_time=0.3 if fast else 0.6,
            )
            bars.add(whole)
            labels.add(label)
            if k == 0:
                self.say(f"The running total starts with the first value, {fmt(x[0])}.")
            elif k == 1:
                self.say(
                    f"Each next bar is the last total plus one more input: "
                    f"{fmt(total[0])} + {fmt(x[1])} = {fmt(total[1])}."
                )
        self.say(f"The last bar is the sum of everything: {fmt(total[-1])}.")
        self.mark_poster()
        self.top, self.top_labels, self.bars, self.labels = top, top_labels, bars, labels
        self.low_base, self.low_unit = low_base, low_unit

    # 3. diff.
    def diff_back(self) -> None:
        """Storyboard 3 and the misconception: diff recovers all but the first."""
        n, t = self.n, self.theme
        red = t.error_color
        steps = VGroup()
        for k in range(1, 8):
            a, b = self.labels[k - 1], self.labels[k]
            steps.add(
                Arrow(a.get_top(), b.get_top(), buff=0.05, color=t.highlight_color, stroke_width=3)
            )
        self.play(FadeIn(steps, lag_ratio=0.15))
        code = CodeLines(
            f"torch.diff(x.cumsum(0))                       # {self.vec(n['diff'])}",
            f"torch.diff(x.cumsum(0), prepend=zeros(1))     # {self.vec(n['diff_prepend'])}",
            colors={0: red, 1: t.highlight_color},
            font_size=19,
        ).move_to(UP * 0.62)
        self.say("diff goes back: each total minus the one before it.")
        self.play(FadeIn(code[0]))
        self.say("A common belief: diff undoes cumsum. Count the values: there are only 7.")
        box = SurroundingRectangle(VGroup(self.top[0], self.top_labels[0]), color=red, buff=0.1)
        self.play(FadeIn(box))
        self.say(
            f"The first input, {fmt(float(n['x'][0]))}, has no total before it, so diff drops it."
        )
        self.play(FadeIn(code[1]))
        self.say("Put a 0 in front with prepend, and diff gives all eight inputs back.")
        self.play(FadeOut(code), FadeOut(steps), FadeOut(box))

    def range_sum(self) -> None:
        """A worked example: any stretch is the difference of two totals."""
        n, t = self.n, self.theme
        yellow, red = t.highlight_color, t.error_color
        stretch = SurroundingRectangle(
            VGroup(*self.top[2:6], *self.top_labels[2:6]), color=yellow, buff=0.08
        )
        self.play(FadeIn(stretch))
        self.say("Now a question: what is x[2] + x[3] + x[4] + x[5]? That is 4, 1, 5 and 9.")
        marks = VGroup(
            SurroundingRectangle(self.labels[5], color=yellow, buff=0.06),
            SurroundingRectangle(self.labels[1], color=red, buff=0.06),
        )
        work = self.mono(
            f"total[5] - total[1] = 23 - 4 = {fmt(n['range_sum'])}", 24, yellow
        ).move_to(UP * 0.62)
        self.play(FadeIn(marks))
        self.say("Total 5 holds everything up to x[5]. Total 1 holds the part before the stretch.")
        self.play(FadeIn(work))
        self.say(
            f"Subtract: 23 minus 4 is {fmt(n['range_sum'])}, and 4 + 1 + 5 + 9 is "
            f"{fmt(n['range_direct'])}."
        )
        self.say("One subtraction, however long the stretch. That is why running totals are kept.")
        self.clear()

    def exclusive(self) -> None:
        """The exclusive scan, and start offsets of packed sequences."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"x.cumsum(0)          # {self.vec(n['total'])}   up to and including x[k]",
            f"x.cumsum(0) - x      # {self.vec(torch.tensor(n['exclusive']))}   before x[k]",
            "lengths = [3, 1, 4]                 # three sequences packed end to end",
            f"ends   = lengths.cumsum(0)          # {n['ends']}",
            f"starts = ends - lengths             # {n['starts']}",
            colors={1: t.highlight_color, 4: t.highlight_color},
            font_size=19,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("cumsum includes x[k] itself. Subtract x, and each total stops just before it.")
        self.say("That is the exclusive scan. It starts at 0.")
        self.play(FadeIn(rows[2:]))
        self.say("It answers: where does each piece start? Pack sequences of 3, 1 and 4 tokens.")
        self.say(f"They end at {n['ends']}, and start at {n['starts']}.")
        self.clear()

    def axes_and_direction(self) -> None:
        """Cumsum along each axis of a grid, and a scan run backwards."""
        n, t = self.n, self.theme
        grids = VGroup(
            TensorGrid(n["m"], theme=t),
            TensorGrid(n["m_cum0"], theme=t),
            TensorGrid(n["m_cum1"], theme=t),
        ).arrange(RIGHT, buff=1.2)
        grids.move_to(UP * 0.8)
        names = VGroup(
            *(
                self.mono(text, 20, t.muted_text_color).next_to(g, UP, buff=0.3)
                for text, g in zip(["m", "m.cumsum(0)", "m.cumsum(1)"], grids, strict=True)
            )
        )
        self.play(FadeIn(grids[0]), FadeIn(names[0]))
        self.say("On a grid, you choose the axis the total runs along.")
        self.play(FadeIn(grids[1]), FadeIn(names[1]))
        self.say("dim 0 runs down each column: 1, then 1 + 4 = 5.")
        self.play(FadeIn(grids[2]), FadeIn(names[2]))
        self.say("dim 1 runs along each row: 4, 4 + 5 = 9, 9 + 6 = 15.")
        rows = CodeLines(
            f"rewards = {n['rewards']}",
            f"rewards.flip(0).cumsum(0).flip(0)   # {n['to_go']}",
            colors={1: t.highlight_color},
            font_size=21,
        ).move_to(DOWN * 1.7)
        self.play(FadeIn(rows))
        self.say("There is no reverse cumsum. Flip, scan, flip back: totals from the end.")
        self.say("In reinforcement learning this is the reward still to come from each step.")
        self.clear()

    def vec(self, v: torch.Tensor, digits: int = 3) -> str:
        """A short tensor as [a, b, ...]."""
        return "[" + ", ".join(fmt(a, digits) for a in v.tolist()) + "]"

    # 4. The parallel scan.
    def parallel(self) -> None:
        """Storyboard 4: three rounds, adding neighbours 1, 2 and 4 back."""
        n, t = self.n, self.theme
        rounds = n["rounds"]
        rows = VGroup()
        for r, values in enumerate(rounds):
            row = VGroup(
                *(
                    self.words(fmt(v), 24).move_to([self.x_at(k), 2.0 - r * 1.35, 0])
                    for k, v in enumerate(values.tolist())
                )
            )
            rows.add(row)
        tags = VGroup(
            *(
                self.mono(text, 20, t.muted_text_color).next_to(rows[r], RIGHT, buff=0.5)
                for r, text in enumerate(["x", "+ 1 back", "+ 2 back", "+ 4 back"])
            )
        )
        self.play(FadeIn(rows[0]), FadeIn(tags[0]))
        self.say("A GPU doesn't add left to right. It can scan in rounds, all positions at once.")
        d = 1
        for r in range(1, len(rounds)):
            arrows = VGroup(
                *(
                    Arrow(
                        rows[r - 1][k - d].get_bottom(),
                        rows[r][k].get_top(),
                        buff=0.1,
                        stroke_width=2,
                        color=t.forward_color,
                        max_tip_length_to_length_ratio=0.15,
                    )
                    for k in range(d, len(X_VALUES))
                )
            )
            self.play(FadeIn(arrows), FadeIn(rows[r]), FadeIn(tags[r]), run_time=1.2)
            self.say(
                f"Round {r}: every position adds the value {d} place{'s' if d > 1 else ''} back."
            )
            self.play(FadeOut(arrows), run_time=0.4)
            d *= 2
        same = SurroundingRectangle(rows[-1], color=t.highlight_color, buff=0.12)
        self.play(FadeIn(same))
        self.say(
            f"After {len(rounds) - 1} rounds, the same running totals: log2(8) rounds, not 8 steps."
        )
        self.say("The rounds did 7 + 6 + 4 = 17 additions, more than the loop's 7.")
        self.say("More work, but done side by side: a GPU trades extra adds for fewer steps.")
        self.clear()

    def others(self) -> None:
        """Other scans, and the edge case: logcumsumexp."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"x.cummax(0).values      # {self.vec(n['cummax'])}",
            f"[1, 2, 3, 4].cumprod(0) # {self.vec(n['cumprod'])}",
            f"big = {BIG}",
            f"torch.log(torch.exp(big).cumsum(0))   # {self.vec(torch.tensor(n['naive']))}",
            f"torch.logcumsumexp(big, 0)            # {self.vec(n['stable'], 6)}",
            colors={3: t.error_color, 4: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(
            "Other scans keep other running results: the largest so far, or a running product."
        )
        self.say("cummax holds 9 once it meets 9. cumprod of 1 to 4 ends at 24, four factorial.")
        self.play(FadeIn(rows[2:4]))
        self.say("Edge case: a running log-sum-exp done by hand. exp(1000) is inf in float32.")
        self.play(FadeIn(rows[4]))
        self.say("logcumsumexp subtracts the largest value first, so it never overflows.")
        self.say(
            "Its second value is log(e^1000 + e^1001): 1001.31, a little above the larger one."
        )
        self.clear()

    def nucleus(self) -> None:
        """A deep-learning use: nucleus (top-p) sampling."""
        n, t = self.n, self.theme
        keep = n["keep"].tolist()
        rows = CodeLines(
            f"probs sorted:      {self.vec(n['sorted_p'])}",
            f"running total:     {self.vec(n['running_p'])}",
            f"keep (start < {TOP_P}): {keep}",
            f"sample only from tokens {n['kept_tokens']}",
            colors={1: t.highlight_color, 2: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(
            "In deep learning: nucleus sampling picks the next token from the likely ones only."
        )
        self.say("Sort the probabilities, then take their running total with cumsum.")
        self.play(FadeIn(rows[2:]))
        self.say(
            f"Keep tokens until the total passes {TOP_P}. Here {sum(keep)} tokens make the cut."
        )
        self.say("Diffusion models use cumprod the same way, for their noise schedule.")
        self.clear()

    def positions(self) -> None:
        """A second deep-learning use: position ids counted from a mask."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"flags = [True, False, True]; flags.cumsum(0)   # {n['flag_count']}",
            f"# bools are counted as 1 and 0; the result is {n['flag_dtype']}",
            "mask = [0, 0, 1, 1, 1]        # two pad tokens on the left",
            f"mask.cumsum(-1) - 1           # {n['positions']}",
            colors={1: t.highlight_color, 3: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("A cumsum of True and False is a running count. The result is an int64 tensor.")
        self.play(FadeIn(rows[2:]))
        self.say("Language models use this when a batch is padded on the left.")
        self.say(
            "The running count of real tokens, minus 1, gives each real token its position: "
            "0, 1, 2."
        )
        self.say("The pad tokens get -1, and are masked out later anyway.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("cumsum: y[k] = x[0] + ... + x[k], one more input each step", 26),
            self.words("cumprod, cummax, logcumsumexp: the same idea", 26),
            self.words("in parallel: log n rounds, adding 1, 2, 4, ... back", 26),
            self.words("a stretch sum is total[j] - total[i]; cumsum - x starts at 0", 26),
            self.words("logcumsumexp never overflows; log(cumsum(exp)) can", 26),
            self.words(
                "diff loses the first value: use prepend to undo cumsum",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Keep a running result, and know how to take it back.")
        self.wait(1)
