"""T.16 Histograms, bincount and unique.

Goal: a histogram counts how many samples fall in each bin, h_k = #{i : e_k
<= x_i < e_(k+1)}. Every bin holds its left edge and leaves out its right
one, except the last, which keeps both. bincount does the same for whole
numbers, one bin per integer, and unique counts the distinct values.

Misunderstanding it corrects: that density=True makes the bar heights add up
to 1. It makes the areas add up to 1: each count is divided by N times the
bin width, so narrow bins give tall bars and heights can add up to 2 or more.

Steps: twelve samples rain onto a number line; bin edges appear and the
samples stack into buckets; bars grow with their counts; the sample on an
edge and the one at the very end; density, which keeps the shape and changes
the scale, and narrow bins, whose heights add to 2; 1000 normal samples
under the bell curve; samples outside the range; histc; bincount, weights
and minlength; unique and unique_consecutive; bucketize and searchsorted,
whose default puts an edge value in the other bin; class weights for an
imbalanced dataset.

Design choices: samples and bars are blue, the bin under study yellow, the
edge cases vermilion. Counts are written on top of the bars.

Limits: histogramdd (several dimensions) is mentioned, not drawn. Counts have
no gradient; soft histograms are out of scope.

Sources: PyTorch docs for ``torch.histogram``, ``torch.histc``,
``torch.bincount``, ``torch.unique``, ``torch.unique_consecutive``,
``torch.bucketize``, ``torch.searchsorted`` and
``torch.nn.CrossEntropyLoss``. Encyclopedia entry T.16.

Render it with:

    manim -qm gallery/t16_histogram.py HistogramFilm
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
    Create,
    DashedLine,
    Dot,
    FadeIn,
    FadeOut,
    LaggedStart,
    Rectangle,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    VMobject,
    Write,
)

from _film import Film
from manim_torch import CodeLines, TextAxes, get_theme
from manim_torch.core.format import fmt

SAMPLES = [0.3, 0.7, 1.1, 1.2, 1.6, 1.9, 2.0, 2.4, 2.5, 2.8, 3.3, 4.0]
LO, HI, BINS = 0.0, 4.0, 4
LABELS = [0, 1, 1, 3, 3, 3]
WEIGHTS = [0.5, 1.0, 1.0, 2.0, 2.0, 2.0]
TOKENS = [3, 1, 3, 3, 2, 1]
RUNS = [3, 3, 1, 1, 3]
BOUNDARIES = [1.0, 2.0, 3.0]
CLASSES = [0] * 6 + [1] * 3 + [2]
NORMAL_BINS, NORMAL_N = 16, 1000
AXES_AT = DOWN * 0.2 + LEFT * 1.4


def t16_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.tensor(SAMPLES)
    h = torch.histogram(x, bins=BINS, range=(LO, HI))
    dens = torch.histogram(x, bins=BINS, range=(LO, HI), density=True)
    narrow = torch.histogram(x, bins=2 * BINS, range=(LO, HI), density=True)
    width = (HI - LO) / (2 * BINS)
    which = torch.bucketize(x, h.bin_edges[1:-1], right=True)

    outside = torch.cat([x, torch.tensor([5.0])])
    g = torch.Generator().manual_seed(0)
    r = torch.randn(NORMAL_N, generator=g)
    normal = torch.histogram(r, bins=NORMAL_BINS, range=(-4.0, 4.0), density=True)
    labels = torch.tensor(LABELS)
    try:
        torch.bincount(torch.tensor([0, -1]))
        negative = ""
    except RuntimeError as e:
        negative = str(e)
    tokens = torch.tensor(TOKENS)
    uniq, inverse, counts = torch.unique(tokens, return_inverse=True, return_counts=True)
    runs, run_counts = torch.unique_consecutive(torch.tensor(RUNS), return_counts=True)
    bounds = torch.tensor(BOUNDARIES)
    edge = torch.tensor(2.0)
    classes = torch.tensor(CLASSES)
    class_counts = torch.bincount(classes)
    xr = x.clone().requires_grad_()
    return {
        "x": x.tolist(),
        "hist": h.hist.tolist(),
        "edges": h.bin_edges.tolist(),
        "bin_of": which.tolist(),
        "density": dens.hist.tolist(),
        "density_area": float((dens.hist * (HI - LO) / BINS).sum()),
        "narrow": narrow.hist.tolist(),
        "narrow_sum": float(narrow.hist.sum()),
        "narrow_area": float((narrow.hist * width).sum()),
        "outside_total": float(torch.histogram(outside, bins=BINS, range=(LO, HI)).hist.sum()),
        "outside_n": outside.numel(),
        "histc": torch.histc(x, bins=BINS, min=LO, max=HI).tolist(),
        "histc_auto": torch.histc(x, bins=BINS).tolist(),
        "histc_grad": torch.histc(xr, bins=BINS, min=LO, max=HI).requires_grad,
        "normal": normal.hist.tolist(),
        "normal_area": float((normal.hist * 8.0 / NORMAL_BINS).sum()),
        "bincount": torch.bincount(labels).tolist(),
        "bincount_min": torch.bincount(labels, minlength=5).tolist(),
        "bincount_w": torch.bincount(labels, weights=torch.tensor(WEIGHTS)).tolist(),
        "negative": negative,
        "unique": uniq.tolist(),
        "inverse": inverse.tolist(),
        "counts": counts.tolist(),
        "runs": runs.tolist(),
        "run_counts": run_counts.tolist(),
        "bucket_left": int(torch.bucketize(edge, bounds)),
        "bucket_right": int(torch.bucketize(edge, bounds, right=True)),
        "search_left": int(torch.searchsorted(bounds, edge)),
        "search_right": int(torch.searchsorted(bounds, edge, right=True)),
        "class_counts": class_counts.tolist(),
        "class_weights": (len(CLASSES) / (len(class_counts) * class_counts)).tolist(),
    }


def short(values: list[float]) -> str:
    """A list written without trailing zeros, like [2, 4, 0.5]."""
    return "[" + ", ".join(f"{v:g}" for v in values) + "]"


def normal_pdf(z: torch.Tensor) -> torch.Tensor:
    """The standard normal density."""
    return torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)


class HistogramFilm(Film):
    """The T.16 film: counting samples into bins."""

    film_id = "t16_histogram"
    title = "T.16  Histograms, bincount and unique"

    def construct(self) -> None:
        """Play the film."""
        self.n = t16_numbers()
        self.theme = get_theme()
        self.promise()
        self.rain()
        self.buckets()
        self.edges()
        self.density()
        self.narrow_bins()
        self.normal()
        self.range_and_histc()
        self.bincount()
        self.unique()
        self.bucketize()
        self.class_weights()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def bar(
        self, axes: TextAxes, left: float, width: float, height: float, color: str
    ) -> Rectangle:
        """A bar standing on the x-axis from left to left + width."""
        x0, y0, _ = axes.c2p(left, 0)
        x1, y1, _ = axes.c2p(left + width, max(height, 1e-4))
        rect = Rectangle(width=x1 - x0, height=y1 - y0, stroke_width=2, color=color)
        rect.set_fill(color, opacity=0.35)
        return rect.move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])

    def bars(
        self, axes: TextAxes, lefts: list[float], width: float, heights: list[float]
    ) -> VGroup:
        """One bar per height."""
        c = self.theme.forward_color
        return VGroup(
            *(self.bar(axes, a, width, h, c) for a, h in zip(lefts, heights, strict=True))
        )

    def tops(self, bars: VGroup, texts: list[str], size: float = 20) -> VGroup:
        """A label on top of each bar."""
        return VGroup(
            *(self.mono(s, size).next_to(b, UP, buff=0.1) for b, s in zip(bars, texts, strict=True))
        )

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        t = self.theme
        lines = VGroup(
            self.words("Where do the samples fall?", 32),
            self.words("histogram, bincount, unique: three ways to count", 26, t.highlight_color),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Before you train on data, you look at its shape. A histogram is how.")
        self.say("We will count samples by hand, then check every count against PyTorch.")
        self.play(FadeOut(lines))

    # 1. Samples rain.
    def rain(self) -> None:
        """Storyboard 1: twelve samples drop onto a number line."""
        n, t = self.n, self.theme
        axes = TextAxes(
            (LO, HI),
            (0, 5),
            x_labels=[0, 1, 2, 3, 4],
            y_labels=[1, 2, 3, 4],
            x_length=8,
            y_length=3.6,
        ).move_to(AXES_AT)
        code = self.mono(f"x = torch.tensor({SAMPLES})", 18).move_to(UP * 2.7)
        self.play(Create(axes.x_axis), FadeIn(axes.x_labels), FadeIn(code))
        self.say("Here are twelve samples, numbers between 0 and 4.")
        dots = VGroup(*(Dot(axes.c2p(v, 5.4), radius=0.1, color=t.forward_color) for v in n["x"]))
        self.add(dots)
        self.play(
            LaggedStart(
                *(d.animate.move_to(axes.c2p(v, 0)) for d, v in zip(dots, n["x"], strict=True)),
                lag_ratio=0.12,
            ),
            run_time=3,
        )
        self.say("They land on the number line where their values are. Some crowd together.")
        self.say("A histogram turns that crowding into numbers you can compare.")
        self.axes, self.dots, self.code = axes, dots, code

    # 2 and 3. Buckets and bars.
    def buckets(self) -> None:
        """Storyboard 2 and 3: edges appear, dots stack, bars grow."""
        n, t = self.n, self.theme
        axes, dots = self.axes, self.dots
        edges = VGroup(
            *(
                DashedLine(axes.c2p(e, 0), axes.c2p(e, 4.6), color=t.muted_text_color)
                for e in n["edges"]
            )
        )
        call = self.mono(
            f"torch.histogram(x, bins={BINS}, range=({LO:g}, {HI:g}))", 20, t.highlight_color
        ).move_to(self.code)
        self.play(Create(edges), FadeOut(self.code), FadeIn(call))
        self.say(
            f"Ask for {BINS} bins from {LO:g} to {HI:g}. PyTorch puts the edges at "
            f"{', '.join(f'{e:g}' for e in n['edges'])}."
        )
        height: dict[int, int] = {}
        moves = []
        for d, k in zip(dots, n["bin_of"], strict=True):
            i = height.get(k, 0)
            height[k] = i + 1
            moves.append(d.animate.move_to(axes.c2p(k + 0.5, i + 0.5)))
        self.play(LaggedStart(*moves, lag_ratio=0.1), run_time=3)
        self.say("Each sample drops into the bucket it falls in. Now count the stacks.")
        width = (HI - LO) / BINS
        lefts = [LO + k * width for k in range(BINS)]
        bars = self.bars(axes, lefts, width, n["hist"])
        counts = self.tops(bars, [f"{c:g}" for c in n["hist"]], 24)
        self.play(FadeIn(axes.y_axis), FadeIn(axes.y_labels))
        self.play(*(Create(b) for b in bars), run_time=1.5)
        self.play(FadeIn(counts))
        self.say(f"The bars grow to the counts: {', '.join(f'{c:g}' for c in n['hist'])}.")
        focus = SurroundingRectangle(bars[1], color=t.highlight_color, buff=0.06)
        self.play(Create(focus))
        inside = [v for v, k in zip(n["x"], n["bin_of"], strict=True) if k == 1]
        self.say(
            f"Check one by hand. Bin [1, 2) holds {', '.join(f'{v:g}' for v in inside)}: "
            f"{len(inside)} samples."
        )
        self.say(f"All the counts add up to {sum(n['hist']):g}, every sample once.")
        self.mark_poster()
        self.play(FadeOut(focus))
        self.edge_lines, self.hist_bars, self.counts, self.call = edges, bars, counts, call

    def edges(self) -> None:
        """Edge case: a sample on an inner edge, and one on the last edge."""
        n, t = self.n, self.theme
        red = t.error_color
        on_edge = n["x"].index(2.0)
        last = n["x"].index(4.0)
        marks = VGroup(
            SurroundingRectangle(self.dots[on_edge], color=red, buff=0.06),
            SurroundingRectangle(self.dots[last], color=red, buff=0.06),
        )
        rule = (
            VGroup(
                self.mono("each bin: [left, right)", 18),
                self.mono("last bin: [3, 4]", 18, red),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.15)
            .move_to(RIGHT * 4.6 + UP * 1.2)
        )
        self.play(Create(marks[0]), FadeIn(rule[0]))
        self.say(
            "Edge case: 2.0 sits exactly on an edge. It goes right, into [2, 3). "
            "A bin keeps its left edge only."
        )
        self.play(Create(marks[1]), FadeIn(rule[1]))
        self.say(
            "But 4.0 is on the last edge, and it is still counted. "
            "The last bin keeps both ends, so the top of the range is not lost."
        )
        self.play(FadeOut(marks), FadeOut(rule))

    # 4. Density.
    def density(self) -> None:
        """Storyboard 4: density keeps the shape and rescales."""
        n, t = self.n, self.theme
        axes = self.axes
        scale = TextAxes(
            (LO, HI),
            (0, 5 / (len(SAMPLES) * (HI - LO) / BINS)),
            x_labels=[0, 1, 2, 3, 4],
            y_labels=[0.1, 0.2, 0.3],
            x_length=8,
            y_length=3.6,
        ).move_to(AXES_AT)
        call = self.mono(
            f"torch.histogram(x, bins={BINS}, range=({LO:g}, {HI:g}), density=True)",
            19,
            t.highlight_color,
        ).move_to(self.call)
        self.play(
            FadeOut(self.dots), FadeOut(self.edge_lines), ReplacementTransform(self.call, call)
        )
        self.say("Now turn on density=True. Each count is divided by N times the bin width.")
        texts = [fmt(v) for v in n["density"]]
        new_tops = self.tops(self.hist_bars, texts, 22)
        work = (
            VGroup(
                self.mono(f"2 / (12 x 1) = {fmt(n['density'][0])}", 19),
                self.mono(f"4 / (12 x 1) = {fmt(n['density'][1])}", 19),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            .move_to(RIGHT * 4.6 + UP * 1.2)
        )
        self.play(FadeOut(self.counts), FadeIn(new_tops), FadeIn(work))
        self.say(
            f"Here N is 12 and each bin is 1 wide: 2 becomes {fmt(n['density'][0])}, "
            f"4 becomes {fmt(n['density'][1])}."
        )
        self.say(
            "The shape doesn't change at all. Only the scale on the side does, "
            "so histograms of different sizes can be compared."
        )
        self.play(ReplacementTransform(axes.y_labels, scale.y_labels))
        area = self.mono(f"area = {fmt(n['density_area'])}", 19, t.highlight_color).next_to(
            work, DOWN, buff=0.2, aligned_edge=LEFT
        )
        self.play(FadeIn(area))
        self.say("And the bars' total area is exactly 1, like a probability density.")
        self.call = call
        self.clear()

    def narrow_bins(self) -> None:
        """The misconception: heights do not add to 1, areas do."""
        n, t = self.n, self.theme
        red = t.error_color
        axes = TextAxes(
            (LO, HI),
            (0, 0.4),
            x_labels=[0, 1, 2, 3, 4],
            y_labels=[0.1, 0.2, 0.3],
            x_length=8,
            y_length=3.6,
        ).move_to(AXES_AT)
        width = (HI - LO) / (2 * BINS)
        lefts = [LO + k * width for k in range(2 * BINS)]
        bars = self.bars(axes, lefts, width, n["narrow"])
        tops = self.tops(bars, [fmt(v, 2) for v in n["narrow"]], 16)
        call = self.mono("bins=8, density=True", 20, t.highlight_color).move_to(UP * 2.7)
        self.play(Create(axes), FadeIn(call))
        self.say("A common belief: with density on, the bar heights add up to 1.")
        self.play(*(Create(b) for b in bars), FadeIn(tops), run_time=1.5)
        self.say("Try it with 8 bins, each half as wide. Same twelve samples.")
        heights = self.mono(f"sum of heights = {fmt(n['narrow_sum'])}", 19, red).move_to(
            RIGHT * 4.6 + UP * 1.5
        )
        self.play(FadeIn(heights))
        self.say(f"The heights add up to {fmt(n['narrow_sum'])}, not 1.")
        shade = VGroup(*(b.copy().set_fill(t.highlight_color, opacity=0.5) for b in bars))
        area = self.mono(
            f"sum of height x {width:g} = {fmt(n['narrow_area'])}", 19, t.highlight_color
        ).next_to(heights, DOWN, buff=0.25, aligned_edge=LEFT)
        self.play(FadeIn(shade), FadeIn(area))
        self.say(
            f"Multiply each height by the width, {width:g}, and the total is "
            f"{fmt(n['narrow_area'])}. Density means area, not height."
        )
        self.say("Narrow bins make tall bars. A density can be bigger than 1.")
        self.clear()

    def normal(self) -> None:
        """Many samples: the density histogram under the bell curve."""
        n, t = self.n, self.theme
        axes = TextAxes(
            (-4, 4),
            (0, 0.5),
            x_labels=[-3, -2, -1, 0, 1, 2, 3],
            y_labels=[0.2, 0.4],
            x_length=9,
            y_length=3.8,
        ).move_to(DOWN * 0.3)
        width = 8.0 / NORMAL_BINS
        lefts = [-4.0 + k * width for k in range(NORMAL_BINS)]
        bars = self.bars(axes, lefts, width, n["normal"])
        code = self.mono(
            f"torch.histogram(torch.randn({NORMAL_N}), bins={NORMAL_BINS}, density=True)",
            19,
        ).move_to(UP * 2.7)
        self.play(Create(axes), FadeIn(code))
        self.say(f"Now {NORMAL_N} samples from a standard normal, in {NORMAL_BINS} bins.")
        self.play(LaggedStart(*(Create(b) for b in bars), lag_ratio=0.08), run_time=2.5)
        self.say("Because density is an area, the bars can sit next to a real density curve.")
        zs = torch.linspace(-4, 4, 161)
        ys = normal_pdf(zs)
        curve = VMobject(color=t.highlight_color, stroke_width=4).set_points_smoothly(
            [axes.c2p(float(z), float(y)) for z, y in zip(zs, ys, strict=True)]
        )
        self.play(Create(curve), run_time=2)
        self.say("The bell curve of the normal distribution. The bars follow it closely.")
        self.say(
            f"Total area of the bars: {fmt(n['normal_area'])}. "
            "With more samples, the bars hug the curve tighter."
        )
        self.clear()

    def range_and_histc(self) -> None:
        """Out-of-range samples, and histc."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "x5 = torch.cat([x, torch.tensor([5.0])])",
            f"torch.histogram(x5, bins=4, range=(0, 4)).hist.sum()   # {n['outside_total']:g}",
            f"torch.histc(x, bins=4, min=0, max=4)   # {short(n['histc'])}",
            f"torch.histc(x, bins=4)                 # {short(n['histc_auto'])}",
            f"counts carry a gradient: {n['histc_grad']}",
            colors={1: t.error_color, 2: t.forward_color, 3: t.highlight_color},
            font_size=19,
        ).move_to(UP * 0.6)
        self.play(FadeIn(rows[:2]))
        self.say(
            f"Edge case: add a sample at 5, outside the range. There are now "
            f"{n['outside_n']} samples, but the counts still add to {n['outside_total']:g}."
        )
        self.say("Samples outside the range are dropped without a word. Check the total.")
        self.play(FadeIn(rows[2]))
        self.say("histc is the older function. Given the same range, it gives the same counts.")
        self.play(FadeIn(rows[3]))
        self.say(
            "Without min and max it uses the data's own smallest and largest values, "
            "so the bins move: 0.3 to 4.0 here."
        )
        self.play(FadeIn(rows[4]))
        self.say("And counts are whole numbers. No gradient flows through them.")
        self.clear()

    def bincount(self) -> None:
        """bincount: one bin per whole number, with weights."""
        n, t = self.n, self.theme
        axes = TextAxes(
            (0, 5),
            (0, 6.5),
            x_labels={0.5: "0", 1.5: "1", 2.5: "2", 3.5: "3", 4.5: "4"},
            y_labels=[2, 4, 6],
            x_length=5,
            y_length=3.2,
        ).move_to(LEFT * 4.3 + DOWN * 0.5)
        code = CodeLines(
            f"labels = torch.tensor({LABELS})",
            f"torch.bincount(labels)               # {n['bincount']}",
            f"torch.bincount(labels, minlength=5)  # {n['bincount_min']}",
            f"weights = {WEIGHTS}",
            "torch.bincount(labels, weights=weights)",
            f"# {short(n['bincount_w'])}",
            "torch.bincount(torch.tensor([0, -1]))",
            "# RuntimeError: " + n["negative"].split("supports ")[0] + "supports",
            "#   " + n["negative"].split("supports ")[1],
            colors={
                1: t.forward_color,
                2: t.forward_color,
                5: t.highlight_color,
                7: t.error_color,
                8: t.error_color,
            },
            font_size=16,
        ).move_to(RIGHT * 2.3 + UP * 0.6)
        self.play(FadeIn(code[:2]), Create(axes))
        self.say("When the samples are whole numbers, like class labels, use bincount.")
        bars = self.bars(axes, [0, 1, 2, 3], 1.0, n["bincount"])
        tops = self.tops(bars, [str(c) for c in n["bincount"]], 20)
        self.play(*(Create(b) for b in bars), FadeIn(tops))
        self.say(
            f"One bin per integer, from 0 to the largest: {n['bincount']}. "
            "Bin k counts how often k appears."
        )
        empty = SurroundingRectangle(tops[2], color=t.highlight_color, buff=0.08)
        self.play(Create(empty))
        self.say("No label is 2, and the bin is still there, with a 0. Positions mean labels.")
        self.play(FadeOut(empty), FadeIn(code[2]))
        self.say(
            "If the data might not reach the last class, pass minlength. "
            f"Now there are 5 bins: {n['bincount_min']}."
        )
        self.play(FadeIn(code[3:6]))
        wbars = VGroup(
            *(self.bar(axes, k, 1.0, h, t.highlight_color) for k, h in enumerate(n["bincount_w"]))
        )
        wtops = self.tops(wbars, [f"{v:g}" for v in n["bincount_w"]], 20)
        self.play(
            *(b.animate.become(w) for b, w in zip(bars, wbars, strict=True)),
            FadeOut(tops),
            FadeIn(wtops),
        )
        self.say(
            "With weights, each sample adds its weight instead of 1. Label 3 appears three "
            f"times with weight 2: {n['bincount_w'][3]:g}."
        )
        self.play(FadeIn(code[6:]))
        self.say("bincount needs whole numbers that are not negative. A -1 is an error.")
        self.clear()

    def unique(self) -> None:
        """Unique sorts and counts; unique_consecutive only merges runs."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"tokens = torch.tensor({TOKENS})",
            "torch.unique(tokens, return_inverse=True, return_counts=True)",
            f"values  {n['unique']}",
            f"counts  {n['counts']}",
            f"inverse {n['inverse']}",
            f"torch.unique_consecutive(torch.tensor({RUNS}), return_counts=True)",
            f"# values {n['runs']}   counts {n['run_counts']}",
            colors={2: t.forward_color, 3: t.forward_color, 4: t.highlight_color, 6: t.error_color},
            font_size=19,
        ).move_to(UP * 0.5)
        self.play(FadeIn(rows[:2]))
        self.say(
            "For values that are not small integers, like token ids, unique does the counting."
        )
        self.play(FadeIn(rows[2:4]))
        self.say(
            f"It returns the distinct values, sorted: {n['unique']}, "
            f"and how often each appears: {n['counts']}."
        )
        self.play(FadeIn(rows[4]))
        self.say(
            "inverse says where each token went: tokens[0] is 3, which is values[2]. "
            "values[inverse] gives tokens back."
        )
        self.play(FadeIn(rows[5:]))
        self.say(
            f"unique_consecutive is different. It only merges runs that sit next to each other, "
            f"so 3 shows up twice: {n['runs']}."
        )
        self.say("Use it for runs in a sequence. Use unique when you want totals.")
        self.clear()

    def bucketize(self) -> None:
        """Bucketize and searchsorted: which bin, by binary search."""
        n, t = self.n, self.theme
        red = t.error_color
        axes = TextAxes((0, 4), (0, 1), x_labels=[0, 1, 2, 3, 4], x_length=8, y_length=1).move_to(
            DOWN * 0.6
        )
        bounds = VGroup(
            *(
                DashedLine(axes.c2p(b, 0), axes.c2p(b, 1.2), color=t.highlight_color)
                for b in BOUNDARIES
            )
        )
        names = VGroup(
            *(
                self.mono(f"bin {k}", 18).move_to(axes.c2p(k + 0.5, 0.75))
                for k in range(len(BOUNDARIES) + 1)
            )
        )
        rows = CodeLines(
            f"boundaries = torch.tensor({BOUNDARIES})",
            f"torch.bucketize(2.0, boundaries)              # {n['bucket_left']}",
            f"torch.bucketize(2.0, boundaries, right=True)  # {n['bucket_right']}",
            f"torch.searchsorted(boundaries, 2.0)           # {n['search_left']}",
            colors={1: red, 2: t.forward_color},
            font_size=19,
        ).move_to(UP * 2.0)
        self.play(
            Create(axes.x_axis),
            FadeIn(axes.x_labels),
            Create(bounds),
            FadeIn(names),
            FadeIn(rows[0]),
        )
        self.say("Sometimes you want each sample's bin number, not the counts. That is bucketize.")
        self.say("It finds the bin by binary search over the sorted boundaries, like searchsorted.")
        dot = Dot(axes.c2p(2.0, 0), radius=0.12, color=red)
        self.play(FadeIn(dot), FadeIn(rows[1]))
        self.say(
            f"Put in 2.0, exactly on a boundary. By default it lands in bin {n['bucket_left']}: "
            "the bin to the left."
        )
        self.play(FadeIn(rows[2]))
        self.say(
            f"With right=True it lands in bin {n['bucket_right']}, the way histogram counts it. "
            "Mixing the two puts edge samples in different bins."
        )
        self.play(FadeIn(rows[3]))
        self.say("searchsorted is the same search, with the arguments the other way round.")
        self.clear()

    def class_weights(self) -> None:
        """A deep-learning use: class weights for imbalanced labels."""
        n, t = self.n, self.theme
        axes = TextAxes(
            (0, 3),
            (0, 7),
            x_labels={0.5: "class 0", 1.5: "class 1", 2.5: "class 2"},
            y_labels=[2, 4, 6],
            x_length=4.5,
            y_length=3.2,
        ).move_to(LEFT * 3.4 + DOWN * 0.4)
        bars = self.bars(axes, [0, 1, 2], 1.0, n["class_counts"])
        tops = self.tops(bars, [str(c) for c in n["class_counts"]], 20)
        w = n["class_weights"]
        rows = CodeLines(
            "counts = torch.bincount(labels)",
            f"# {n['class_counts']}",
            "w = len(labels) / (3 * counts)",
            f"# [{', '.join(fmt(v) for v in w)}]",
            "loss_fn = nn.CrossEntropyLoss(weight=w)",
            colors={1: t.forward_color, 3: t.highlight_color},
            font_size=19,
        ).move_to(RIGHT * 2.8 + UP * 0.4)
        self.play(Create(axes), *(Create(b) for b in bars), FadeIn(tops), FadeIn(rows[:2]))
        self.say(
            f"In deep learning: a dataset with {len(CLASSES)} labels, where class 2 shows up "
            "only once."
        )
        self.say("A model can ignore class 2 and still be right 90 percent of the time.")
        self.play(FadeIn(rows[2:4]))
        self.say(
            f"bincount gives the counts. Divide to get weights: rare class 2 gets {fmt(w[2])}, "
            f"common class 0 gets {fmt(w[0])}."
        )
        self.play(FadeIn(rows[4]))
        self.say("Pass them to the loss, and a mistake on class 2 costs six times as much.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("histogram: bins [left, right); the last bin keeps both ends", 25),
            self.words("density=True: the areas add to 1, not the heights", 25),
            self.words("samples outside the range are dropped: check the total", 25),
            self.words("bincount for small integers; unique for any values", 25),
            self.words(
                "bucketize puts edge values left unless right=True",
                25,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Count first, then decide what your data needs.")
        self.wait(1)
