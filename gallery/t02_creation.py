"""T.02 Creation sequences.

Goal: arange, linspace and logspace all make evenly spaced numbers, but
you choose different things. arange takes a step and stops before the end:
value i is a + i * step, and there are ceil((b - a) / step) of them.
linspace takes a count and includes both ends: the step is (b - a) / (n - 1).
logspace spaces the exponents evenly, so its values are even on a log axis.
eye, full, zeros, ones and the *_like functions fill a shape instead.

Misunderstanding it corrects: that arange never includes its end. With a
float step, rounding decides. torch.arange(1, 1.3, 0.1) has four values and
ends at 1.3, while torch.arange(1, 1.2, 0.1) stops at 1.1. The count comes
from ceil((end - start) / step), and (1.3 - 1) / 0.1 is 3.0000000000000004.

Steps: a number line from 0 to 1; arange's values falling one by one, each
with its index, and the count worked out; an open circle at 1; integer and
float arange; linspace's values, ending on a filled one, with the step worked
out, then 4 values and 2; logspace bunched on a linear axis, then even on a
log axis, and another base; the misconception, and two safe ways out; the
edge cases; eye, full and the *_like functions drawn as grids; the
frequencies of sinusoidal position encodings, which are a logspace, and the
waves they make.

Design choices: values are blue dots. An end that is left out is an open
yellow circle, an end that is included a filled one. The value that
shouldn't be there is vermilion.

Limits: dtype and device arguments are only mentioned; T.17 covers dtypes.
torch.empty is named but not drawn, because its values are whatever was in
memory.

Sources: PyTorch docs for ``torch.arange``, ``torch.linspace``,
``torch.logspace``, ``torch.eye``, ``torch.full`` and ``torch.zeros_like``;
Vaswani et al., Attention Is All You Need (2017), section 3.5. Encyclopedia
entry T.02, https://deepmanim.org/concepts/t02.

Render it with:

    manim -qm gallery/t02_creation.py CreationFilm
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
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    SurroundingRectangle,
    Text,
    VGroup,
    VMobject,
    Write,
)

from _film import Film
from manim_torch import CodeLines, TensorGrid, TextAxes, get_theme
from manim_torch.core.format import fmt

WIDTH = 10.0
LINE_Y = 0.9
D_MODEL = 8
SEQ_LEN = 32


def t02_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    try:
        torch.arange(5, 0)
        backwards = ""
    except RuntimeError as e:
        backwards = str(e)
    freqs = 10000 ** (-torch.arange(0, D_MODEL, 2) / D_MODEL)
    as_logspace = torch.logspace(0, -4 * (D_MODEL - 2) / D_MODEL, D_MODEL // 2)
    pos = torch.arange(SEQ_LEN, dtype=torch.float64)[:, None]
    waves = torch.sin(pos * freqs.double())
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    return {
        "arange": torch.arange(0, 1, 0.25).tolist(),
        "arange_count": math.ceil((1 - 0) / 0.25),
        "ints": torch.arange(5).tolist(),
        "ints_dtype": str(torch.arange(5).dtype).removeprefix("torch."),
        "floats_dtype": str(torch.arange(0.0, 5).dtype).removeprefix("torch."),
        "linspace": torch.linspace(0, 1, 5).tolist(),
        "linspace4": torch.linspace(0, 1, 4).tolist(),
        "linspace2": torch.linspace(0, 1, 2).tolist(),
        "logspace": torch.logspace(0, 3, 4).tolist(),
        "logspace2": torch.logspace(0, 3, 4, base=2).tolist(),
        "over": torch.arange(1, 1.3, 0.1).tolist(),
        # How arange counts: ceil((end - start) / step), in double precision.
        "over_count": ((torch.tensor(1.3, dtype=torch.float64) - 1) / 0.1).item(),
        "under": torch.arange(1, 1.2, 0.1).tolist(),
        "under_count": ((torch.tensor(1.2, dtype=torch.float64) - 1) / 0.1).item(),
        "safe": torch.linspace(1, 1.3, 4).tolist(),
        "scaled": (torch.arange(10, 14) / 10).tolist(),
        "backwards": backwards,
        "down": torch.arange(5, 0, -1).tolist(),
        "empty": tuple(torch.arange(3, 3).shape),
        "single": torch.linspace(2, 3, 1).tolist(),
        "eye": torch.eye(3),
        "full": torch.full((2, 3), 7.0),
        "x": x,
        "zeros_like": torch.zeros_like(x),
        "full_like": torch.full_like(x, 9),
        "like_dtype": str(torch.zeros_like(x).dtype).removeprefix("torch."),
        "freqs": freqs.tolist(),
        "freqs_match": bool(torch.allclose(freqs, as_logspace)),
        "waves": waves.tolist(),
    }


def vec(values: list[float]) -> str:
    """Values as [a, b, ...], each by fmt."""
    return "[" + ", ".join(fmt(v + 0.0) for v in values) + "]"


class CreationFilm(Film):
    """The T.02 film: arange, linspace and logspace on a number line."""

    film_id = "t02_creation"
    title = "T.02  Creation sequences"

    def construct(self) -> None:
        """Play the film."""
        self.n = t02_numbers()
        self.theme = get_theme()
        self.promise()
        self.arange()
        self.integers()
        self.linspace()
        self.logspace()
        self.float_step()
        self.edges()
        self.fill_a_shape()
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

    def x_of(self, value: float, lo: float, hi: float) -> float:
        """Where value sits along the line, in scene units."""
        return -WIDTH / 2 + WIDTH * (value - lo) / (hi - lo)

    def number_line(self, lo: float, hi: float, labels: dict[float, str]) -> VGroup:
        """A plain line from lo to hi with text tick labels."""
        t = self.theme
        line = Line(
            [-WIDTH / 2 - 0.3, LINE_Y, 0], [WIDTH / 2 + 0.3, LINE_Y, 0], color=t.stroke_color
        )
        ticks = VGroup()
        for value, text in labels.items():
            x = self.x_of(value, lo, hi)
            ticks.add(
                VGroup(
                    Line([x, LINE_Y - 0.12, 0], [x, LINE_Y + 0.12, 0], color=t.stroke_color),
                    self.words(text, 22, t.muted_text_color).move_to([x, LINE_Y - 0.45, 0]),
                )
            )
        return VGroup(line, ticks)

    def drop(
        self,
        values: list[float],
        lo: float,
        hi: float,
        color: str | None = None,
        run_time: float = 0.45,
    ) -> VGroup:
        """Dots falling onto the line, one after another."""
        dots = VGroup()
        for v in values:
            x = self.x_of(v, lo, hi)
            dot = Dot([x, LINE_Y + 1.4, 0], radius=0.11, color=color or self.theme.forward_color)
            self.add(dot)
            self.play(dot.animate.move_to([x, LINE_Y, 0]), run_time=run_time)
            dots.add(dot)
        return dots

    def end_mark(self, x: float, filled: bool) -> Circle:
        """An open or filled yellow circle marking the end."""
        c = self.theme.highlight_color
        mark = Circle(radius=0.17, color=c, stroke_width=4).move_to([x, LINE_Y, 0])
        if filled:
            mark.set_fill(c, opacity=0.5)
        return mark

    def code(self, *lines: str, colors: dict[int, str] | None = None) -> CodeLines:
        """Code under the number line."""
        return CodeLines(*lines, colors=colors or {}, font_size=22).move_to(DOWN * 1.3)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("arange, linspace, logspace: three ways to count.", 30),
            self.words(
                "Pick a step, or pick a count. One leaves the end out.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Positions, time steps, learning rates, frequencies: tensors that count.")
        self.say("Nearly all of them start with one of three functions.")
        self.say("They look alike, but you choose different things, and one leaves out the end.")
        self.play(FadeOut(lines))

    # 1 and 2. arange.
    def arange(self) -> None:
        """Storyboard 1 and 2: arange's ticks fall; an open circle at the end."""
        n, t = self.n, self.theme
        line = self.number_line(0, 1, {0: "0", 0.25: "0.25", 0.5: "0.5", 0.75: "0.75", 1: "1"})
        self.play(Create(line))
        self.say("A number line from 0 to 1.")
        code = self.code(
            "torch.arange(0, 1, 0.25)",
            "value i = start + i * step",
            f"count = ceil((1 - 0) / 0.25) = {n['arange_count']}",
            f"# {vec(n['arange'])}",
            colors={1: t.highlight_color, 2: t.highlight_color},
        )
        self.play(FadeIn(code[0]))
        self.say("arange takes a start, an end and a step: begin at 0, add 0.25 each time.")
        self.play(FadeIn(code[1]))
        self.say("So value number i is the start plus i steps.")
        dots = VGroup()
        index = VGroup()
        for i, v in enumerate(n["arange"]):
            dots.add(*self.drop([v], 0, 1))
            label = self.mono(f"i={i}", 16, t.forward_color).next_to(dots[-1], UP, buff=0.25)
            index.add(label)
            self.play(FadeIn(label), run_time=0.3)
            if i == 1:
                self.say("i = 1: 0 plus one step is 0.25.")
        mark = self.end_mark(self.x_of(1, 0, 1), filled=False)
        self.play(Create(mark))
        self.say(f"It stops before the end. {len(n['arange'])} values, and 1 is not one of them.")
        self.play(FadeIn(code[2]))
        self.say(
            f"PyTorch counts first: the distance divided by the step, rounded up. "
            f"1 divided by 0.25 is {n['arange_count']}."
        )
        self.play(FadeIn(code[3]))
        self.say("Like Python's range: the start is included, the end is left out.")
        self.clear()

    def integers(self) -> None:
        """Arange with integers, and the dtype it picks."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.arange(5)        # {n['ints']}   {n['ints_dtype']}",
            f"torch.arange(0.0, 5)   # [0., 1., 2., 3., 4.]   {n['floats_dtype']}",
            colors={0: t.int_color, 1: t.float_color},
            font_size=22,
        ).move_to(UP * 1.6)
        ints = TensorGrid(torch.arange(5))
        floats = TensorGrid(torch.arange(0.0, 5))
        VGroup(ints, floats).arrange(DOWN, buff=0.6).move_to(DOWN * 0.8)
        self.play(FadeIn(rows[0]), FadeIn(ints))
        self.say(
            "With one number, arange starts at 0 and steps by 1. "
            f"Whole numbers in, {n['ints_dtype']} out."
        )
        self.play(FadeIn(rows[1]), FadeIn(floats))
        self.say(
            f"Write the start as 0.0 and the same five values come out as {n['floats_dtype']}. "
            "The inputs decide the dtype."
        )
        self.say(
            "That is why arange(n) is the usual way to number things: indices, positions, steps."
        )
        self.clear()

    # 3. linspace.
    def linspace(self) -> None:
        """Storyboard 3: linspace includes both ends."""
        n, t = self.n, self.theme
        line = self.number_line(0, 1, {0: "0", 0.5: "0.5", 1: "1"})
        self.play(FadeIn(line))
        code = self.code(
            "torch.linspace(0, 1, 5)",
            "step = (end - start) / (count - 1) = 1 / 4",
            f"# {vec(n['linspace'])}",
            colors={1: t.highlight_color},
        )
        self.play(FadeIn(code[0]))
        self.say("linspace takes a start, an end and how many values you want.")
        dots = self.drop(n["linspace"], 0, 1)
        self.play(FadeIn(code[2]), Create(self.end_mark(self.x_of(1, 0, 1), filled=True)))
        self.say("Both ends are included this time. The last dot sits right on 1.")
        gaps = VGroup()
        for a, b in zip(n["linspace"], n["linspace"][1:], strict=False):
            x = (self.x_of(a, 0, 1) + self.x_of(b, 0, 1)) / 2
            gaps.add(self.mono(fmt(b - a), 16, t.highlight_color).move_to([x, LINE_Y + 0.45, 0]))
        self.play(FadeIn(code[1]), FadeIn(gaps))
        self.say("Five values make four gaps. So the step is 1 divided by 4: 0.25 each.")
        self.mark_poster()
        four = n["linspace4"]
        moved = [self.x_of(v, 0, 1) for v in four]
        new_code = self.code(
            "torch.linspace(0, 1, 4)",
            "step = 1 / 3",
            f"# {vec(four)}",
            colors={1: t.highlight_color},
        ).move_to(code)
        self.play(
            *(d.animate.move_to([x, LINE_Y, 0]) for d, x in zip(dots, moved, strict=False)),
            FadeOut(dots[4]),
            FadeOut(gaps),
            code.animate.become(new_code),
            run_time=1.5,
        )
        self.say(
            f"Ask for 4 and the step becomes 1/3: {vec(four)}. "
            "You pick the count, it picks the step."
        )
        two = n["linspace2"]
        new_code = self.code("torch.linspace(0, 1, 2)", "step = 1 / 1", f"# {vec(two)}").move_to(
            code
        )
        self.play(
            dots[0].animate.move_to([self.x_of(two[0], 0, 1), LINE_Y, 0]),
            dots[3].animate.move_to([self.x_of(two[1], 0, 1), LINE_Y, 0]),
            FadeOut(dots[1]),
            FadeOut(dots[2]),
            code.animate.become(new_code),
            run_time=1.2,
        )
        self.say("Ask for 2 and you get just the two ends.")
        self.clear()

    # 4. logspace.
    def logspace(self) -> None:
        """Storyboard 4: bunched on a linear axis, even on a log axis."""
        n, t = self.n, self.theme
        values = n["logspace"]
        line = self.number_line(0, 1000, {0: "0", 500: "500", 1000: "1000"})
        self.play(FadeIn(line))
        code = self.code(
            "torch.logspace(0, 3, 4)",
            "= 10 ** torch.linspace(0, 3, 4)",
            f"# {vec(values)}",
            colors={1: t.highlight_color},
        )
        self.play(FadeIn(code[0]))
        self.say("logspace spaces the powers evenly, not the values.")
        self.play(FadeIn(code[1]))
        self.say("It is 10 to the power of a linspace: 10 to the 0, 1, 2 and 3.")
        dots = self.drop(values, 0, 1000)
        self.play(FadeIn(code[2]))
        self.say("On an ordinary axis they bunch up at the left. 1 and 10 almost touch.")
        log_line = self.number_line(0, 3, {k: fmt(10.0**k) for k in range(4)})
        self.play(
            line.animate.become(log_line),
            *(
                d.animate.move_to([self.x_of(math.log10(v), 0, 3), LINE_Y, 0])
                for d, v in zip(dots, values, strict=True)
            ),
            run_time=2,
        )
        times = VGroup()
        for k in range(3):
            x = (self.x_of(k, 0, 3) + self.x_of(k + 1, 0, 3)) / 2
            times.add(self.mono("x 10", 16, t.highlight_color).move_to([x, LINE_Y + 0.45, 0]))
        self.play(FadeIn(times))
        self.say("On a log axis, each step multiplies by 10, and they sit evenly apart.")
        base = self.mono(
            f"torch.logspace(0, 3, 4, base=2)   # {vec(n['logspace2'])}", 20, t.forward_color
        ).next_to(code, DOWN, buff=0.3)
        self.play(FadeIn(base))
        self.say(f"The base can change. With base 2 each step doubles: {vec(n['logspace2'])}.")
        self.clear()

    def float_step(self) -> None:
        """The misconception: arange can include its end with a float step."""
        n, t = self.n, self.theme
        over = n["over"]
        line = self.number_line(1, 1.3, {1: "1", 1.1: "1.1", 1.2: "1.2", 1.3: "1.3"})
        self.play(FadeIn(line))
        self.say("A common belief: arange never includes its end.")
        code = CodeLines(
            "torch.arange(1, 1.3, 0.1)",
            f"# {len(over)} values: {vec(over)}",
            f"# count = ceil((1.3 - 1) / 0.1) = ceil({n['over_count']!r})",
            f"torch.arange(1, 1.2, 0.1)    # {len(n['under'])} values: {vec(n['under'])}",
            f"torch.linspace(1, 1.3, 4)    # {vec(n['safe'])}",
            f"torch.arange(10, 14) / 10    # {vec(n['scaled'])}",
            colors={1: t.error_color, 2: t.error_color, 4: t.highlight_color, 5: t.highlight_color},
            font_size=20,
        ).move_to(DOWN * 1.6)
        self.play(FadeIn(code[0]))
        self.say("Try 1 to 1.3 in steps of 0.1. You would expect 1, 1.1 and 1.2.")
        self.play(Create(self.end_mark(self.x_of(1.3, 1, 1.3), filled=False)))
        self.drop(over[:-1], 1, 1.3)
        self.drop(over[-1:], 1, 1.3, t.error_color)
        self.play(FadeIn(code[1]))
        self.say("But a fourth value lands right on 1.3, the end that should be left out.")
        self.play(FadeIn(code[2]))
        self.say(
            "Remember the count: the distance over the step, rounded up. "
            "In floating point, 0.3 / 0.1 is a hair above 3."
        )
        self.say("Rounded up, that is 4 values, not 3.")
        self.play(FadeIn(code[3]))
        self.say("With an end of 1.2 the rounding goes the other way, and it stops at 1.1.")
        self.play(FadeIn(code[4:]))
        self.say(
            "When the end matters, use linspace and say how many you want. "
            "Or count in whole numbers, then divide."
        )
        self.clear()

    def edges(self) -> None:
        """Edge cases."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "torch.arange(5, 0)",
            f"# RuntimeError: {n['backwards']}",
            f"torch.arange(5, 0, -1)    # {vec(n['down'])}",
            f"torch.arange(3, 3)        # empty, shape {n['empty']}",
            f"torch.linspace(2, 3, 1)   # {vec(n['single'])}: just the start",
            colors={1: t.error_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Edge cases. Counting from 5 down to 0 with the default step of +1 can't work.")
        self.say("arange refuses: the step has to point from the start towards the end.")
        self.play(FadeIn(rows[2]))
        self.say("Give it a negative step and it counts down, still stopping before the end.")
        self.play(FadeIn(rows[3:]))
        self.say(
            "Start equal to end gives an empty tensor, not an error. "
            "linspace with a count of 1 gives just the start."
        )
        self.clear()

    def fill_a_shape(self) -> None:
        """eye, full and the *_like functions, drawn as grids."""
        n, t = self.n, self.theme
        eye = TensorGrid(n["eye"])
        full = TensorGrid(n["full"])
        x = TensorGrid(n["x"])
        zeros = TensorGrid(n["zeros_like"])
        nine = TensorGrid(n["full_like"])
        top = VGroup(eye, full).arrange(RIGHT, buff=1.4).move_to(UP * 1.2)
        names = VGroup(
            self.mono("torch.eye(3)", 18).next_to(eye, DOWN, buff=0.25),
            self.mono("torch.full((2, 3), 7.0)", 18).next_to(full, DOWN, buff=0.25),
        )
        self.play(FadeIn(top[0]), FadeIn(names[0]))
        diag = VGroup(
            *(
                SurroundingRectangle(eye.cell(k, k), color=t.highlight_color, buff=0.03)
                for k in range(3)
            )
        )
        self.play(Create(diag))
        self.say(
            "Not every tensor counts. Some fill a shape. "
            "eye(3) is the identity: ones on the diagonal."
        )
        self.play(FadeIn(top[1]), FadeIn(names[1]))
        self.say("full fills a shape with one value. zeros and ones are full with 0 and 1.")
        self.play(FadeOut(top), FadeOut(names), FadeOut(diag))
        row = VGroup(x, zeros, nine).arrange(RIGHT, buff=1.9).move_to(UP * 0.4)
        labels = VGroup(
            self.mono("x", 18).next_to(x, DOWN, buff=0.25),
            self.mono("torch.zeros_like(x)", 18).next_to(zeros, DOWN, buff=0.25),
            self.mono("torch.full_like(x, 9)", 18).next_to(nine, DOWN, buff=0.25),
        )
        self.play(FadeIn(row[0]), FadeIn(labels[0]))
        self.say(
            "The _like versions copy another tensor's shape. "
            f"Here x is a 2 by 3 of {n['like_dtype']}."
        )
        self.play(FadeIn(row[1:]), FadeIn(labels[1:]))
        self.say(
            f"zeros_like and full_like make the same shape, the same dtype, {n['like_dtype']}, "
            "and the same device. Only the values are new."
        )
        note = self.words(
            "torch.empty(2, 3): the shape, but the values are whatever was in memory",
            20,
            t.muted_text_color,
        ).to_edge(DOWN, buff=1.3)
        self.play(FadeIn(note))
        self.say(
            "empty skips filling altogether. It is fast, but never read it before you write it."
        )
        self.clear()

    def positions(self) -> None:
        """A deep-learning use: position encodings."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"pos = torch.arange({SEQ_LEN})[:, None]",
            f"freq = 10000 ** (-torch.arange(0, {D_MODEL}, 2) / {D_MODEL})",
            f"# {vec(n['freqs'])}   a logspace: {n['freqs_match']}",
            "pe = torch.sin(pos * freq)",
            colors={2: t.highlight_color},
            font_size=19,
        ).move_to(UP * 2.05)
        self.play(FadeIn(rows[:1]))
        self.say("In deep learning: a Transformer has to know where each token sits.")
        self.say(f"The positions come from arange: 0, 1, 2, up to {SEQ_LEN - 1}.")
        self.play(FadeIn(rows[1:3]))
        self.say(
            "Each pair of channels gets its own frequency. The frequencies fall by 10 each time: "
            "a logspace."
        )
        axes = TextAxes(
            (0, SEQ_LEN - 1),
            (-1.2, 1.2),
            x_labels=[0, 8, 16, 24],
            y_labels=[-1, 1],
            x_length=10,
            y_length=2.8,
        ).move_to(DOWN * 1.15)
        self.play(FadeIn(rows[3]), Create(axes))
        colors = [t.forward_color, t.gradient_color]
        curves = VGroup()
        keys = VGroup()
        for k in range(2):
            pts = [axes.c2p(p, n["waves"][p][k]) for p in range(SEQ_LEN)]
            curve = VMobject(color=colors[k], stroke_width=4).set_points_smoothly(pts)
            curves.add(curve)
            keys.add(self.mono(f"freq {fmt(n['freqs'][k])}", 18, colors[k]))
        keys.arrange(RIGHT, buff=0.8).next_to(axes, DOWN, buff=0.3)
        self.play(Create(curves[0]), FadeIn(keys[0]), run_time=2)
        self.say("The fast wave, frequency 1, changes a lot from one position to the next.")
        self.play(Create(curves[1]), FadeIn(keys[1]), run_time=2)
        self.say(
            "The slow wave, frequency 0.1, changes gently. It tells far-apart positions apart."
        )
        self.say(
            "arange for the positions, a logspace for the frequencies: "
            "every position gets its own pattern."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("arange(a, b, step): a + i * step, stops before b", 26),
            self.words("linspace(a, b, n): n values, step (b - a) / (n - 1), both ends", 26),
            self.words("logspace: even powers, even on a log axis", 26),
            self.words("eye, full, zeros, ones and *_like fill a shape", 26),
            self.words(
                "with a float step, arange may include b: use linspace",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Pick the step, or pick the count, and know which end you get.")
        self.wait(1)
