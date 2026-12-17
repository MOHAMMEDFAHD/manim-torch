"""T.02 Creation sequences.

Goal: arange, linspace and logspace all make evenly spaced numbers, but
you choose different things. arange takes a step and stops before the end.
linspace takes a count and includes both ends. logspace spaces the
exponents evenly, so its values are even on a log axis.

Misunderstanding it corrects: that arange never includes its end. With a
float step, rounding decides. torch.arange(1, 1.3, 0.1) has four values and
ends at 1.3, while torch.arange(1, 1.2, 0.1) stops at 1.1. The count comes
from ceil((end - start) / step), and (1.3 - 1) / 0.1 is 3.0000000000000004.

Steps: a number line from 0 to 1; arange's values falling one by one, with
an open circle at 1; linspace's, ending on a filled one; logspace bunched on
a linear axis, then even on a log axis; the misconception; the edge cases
and the other creation functions; the frequencies of sinusoidal position
encodings, which are a logspace.

Design choices: values are blue dots. An end that is left out is an open
yellow circle, an end that is included a filled one. The value that
shouldn't be there is vermilion.

Limits: dtype and device arguments are not shown; T.17 covers dtypes.

Sources: PyTorch docs for ``torch.arange``, ``torch.linspace``,
``torch.logspace``, ``torch.eye`` and ``torch.full``; Vaswani et al.,
Attention Is All You Need (2017), section 3.5. Encyclopedia entry T.02.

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
    UP,
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import CodeLines, get_theme
from manim_torch.core.format import fmt

WIDTH = 10.0
LINE_Y = 0.9
D_MODEL = 8


def t02_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    try:
        torch.arange(5, 0)
        backwards = ""
    except RuntimeError as e:
        backwards = str(e)
    freqs = 10000 ** (-torch.arange(0, D_MODEL, 2) / D_MODEL)
    as_logspace = torch.logspace(0, -4 * (D_MODEL - 2) / D_MODEL, D_MODEL // 2)
    return {
        "arange": torch.arange(0, 1, 0.25).tolist(),
        "linspace": torch.linspace(0, 1, 5).tolist(),
        "linspace4": torch.linspace(0, 1, 4).tolist(),
        "logspace": torch.logspace(0, 3, 4).tolist(),
        "over": torch.arange(1, 1.3, 0.1).tolist(),
        # How arange counts: ceil((end - start) / step), in double precision.
        "over_count": ((torch.tensor(1.3, dtype=torch.float64) - 1) / 0.1).item(),
        "under": torch.arange(1, 1.2, 0.1).tolist(),
        "under_count": ((torch.tensor(1.2, dtype=torch.float64) - 1) / 0.1).item(),
        "safe": torch.linspace(1, 1.3, 4).tolist(),
        "backwards": backwards,
        "down": torch.arange(5, 0, -1).tolist(),
        "empty": tuple(torch.arange(3, 3).shape),
        "single": torch.linspace(2, 3, 1).tolist(),
        "eye": torch.eye(3).tolist(),
        "full": torch.full((2, 3), 7.0).tolist(),
        "freqs": freqs.tolist(),
        "freqs_match": bool(torch.allclose(freqs, as_logspace)),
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
        self.linspace()
        self.logspace()
        self.float_step()
        self.edges()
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

    def drop(self, values: list[float], lo: float, hi: float, color: str | None = None) -> VGroup:
        """Dots falling onto the line, one after another."""
        dots = VGroup()
        for v in values:
            x = self.x_of(v, lo, hi)
            dot = Dot([x, LINE_Y + 1.4, 0], radius=0.11, color=color or self.theme.forward_color)
            self.add(dot)
            self.play(dot.animate.move_to([x, LINE_Y, 0]), run_time=0.45)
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
        return CodeLines(*lines, colors=colors or {}, font_size=22).move_to(DOWN * 1.2)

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
        self.say("Nearly every tensor of positions, times or frequencies starts with one of these.")
        self.play(FadeOut(lines))

    # 1 and 2. arange.
    def arange(self) -> None:
        """Storyboard 1 and 2: arange's ticks fall; an open circle at the end."""
        n = self.n
        line = self.number_line(0, 1, {0: "0", 0.5: "0.5", 1: "1"})
        self.play(Create(line))
        self.say("A number line from 0 to 1.")
        code = self.code("torch.arange(0, 1, 0.25)", f"# {vec(n['arange'])}")
        self.play(FadeIn(code[0]))
        self.say("arange takes a start, an end and a step: 0, then 0.25 more each time.")
        self.drop(n["arange"], 0, 1)
        self.play(FadeIn(code[1]))
        mark = self.end_mark(self.x_of(1, 0, 1), filled=False)
        self.play(Create(mark))
        self.say(f"It stops before the end. {len(n['arange'])} values, and 1 is not one of them.")
        self.say("Like Python's range: start included, end left out.")
        self.clear()

    # 3. linspace.
    def linspace(self) -> None:
        """Storyboard 3: linspace includes both ends."""
        n = self.n
        line = self.number_line(0, 1, {0: "0", 0.5: "0.5", 1: "1"})
        self.play(FadeIn(line))
        code = self.code("torch.linspace(0, 1, 5)", f"# {vec(n['linspace'])}")
        self.play(FadeIn(code[0]))
        self.say("linspace takes a start, an end and how many values you want.")
        dots = self.drop(n["linspace"], 0, 1)
        self.play(FadeIn(code[1]), Create(self.end_mark(self.x_of(1, 0, 1), filled=True)))
        self.say("Both ends are included. Five values, so four gaps of 0.25.")
        self.mark_poster()
        four = n["linspace4"]
        moved = [self.x_of(v, 0, 1) for v in four]
        new_code = self.code("torch.linspace(0, 1, 4)", f"# {vec(four)}").move_to(code)
        self.play(
            *(d.animate.move_to([x, LINE_Y, 0]) for d, x in zip(dots, moved, strict=False)),
            FadeOut(dots[4]),
            code.animate.become(new_code),
            run_time=1.5,
        )
        self.say(
            f"Ask for 4 and the step is 1/3: {vec(four)}. You pick the count, it picks the step."
        )
        self.clear()

    # 4. logspace.
    def logspace(self) -> None:
        """Storyboard 4: bunched on a linear axis, even on a log axis."""
        n = self.n
        values = n["logspace"]
        line = self.number_line(0, 1000, {0: "0", 500: "500", 1000: "1000"})
        self.play(FadeIn(line))
        code = self.code("torch.logspace(0, 3, 4)", f"# {vec(values)}")
        self.play(FadeIn(code))
        self.say("logspace spaces the powers evenly: 10 to the 0, 1, 2 and 3.")
        dots = self.drop(values, 0, 1000)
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
        self.say("On a log axis, each step multiplies by 10, and they sit evenly apart.")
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
            colors={1: t.error_color, 2: t.error_color, 4: t.highlight_color},
            font_size=20,
        ).move_to(DOWN * 1.5)
        self.play(FadeIn(code[0]))
        self.play(Create(self.end_mark(self.x_of(1.3, 1, 1.3), filled=False)))
        self.drop(over[:-1], 1, 1.3)
        self.drop(over[-1:], 1, 1.3, t.error_color)
        self.play(FadeIn(code[1]))
        self.say("Here it does. The fourth value lands right on 1.3.")
        self.play(FadeIn(code[2]))
        self.say("The count is the steps rounded up. 0.3 / 0.1 isn't exactly 3 in floating point.")
        self.play(FadeIn(code[3]))
        self.say("With an end of 1.2 the rounding goes the other way, and it stops at 1.1.")
        self.play(FadeIn(code[4]))
        self.say("When the end matters, use linspace. Or count in integers and scale.")
        self.clear()

    def edges(self) -> None:
        """Edge cases, and the other creation functions."""
        n, t = self.n, self.theme
        eye = "; ".join(vec(r) for r in n["eye"])
        rows = CodeLines(
            "torch.arange(5, 0)",
            f"# RuntimeError: {n['backwards']}",
            f"torch.arange(5, 0, -1)    # {vec(n['down'])}",
            f"torch.arange(3, 3)        # empty, shape {n['empty']}",
            f"torch.linspace(2, 3, 1)   # {vec(n['single'])}: just the start",
            f"torch.eye(3)              # {eye}",
            f"torch.full((2, 3), 7.0)   # every entry {fmt(n['full'][0][0])}",
            "torch.zeros_like(x), torch.ones_like(x)    # x's shape and dtype",
            colors={1: t.error_color},
            font_size=19,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("Edge cases: counting down needs a negative step, or arange refuses.")
        self.play(FadeIn(rows[2:5]))
        self.say(
            "Start equal to end gives an empty tensor. linspace with a count of 1 gives the start."
        )
        self.play(FadeIn(rows[5:]))
        self.say(
            "The rest fill a shape: eye for the identity, full, zeros, ones, and _like versions."
        )
        self.clear()

    def positions(self) -> None:
        """A deep-learning use: position encodings."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"d = {D_MODEL}",
            "pos = torch.arange(seq_len)[:, None]",
            "freq = 10000 ** (-torch.arange(0, d, 2) / d)",
            f"# {vec(n['freqs'])}",
            f"same as torch.logspace(0, -3, {D_MODEL // 2}): {n['freqs_match']}",
            "pe[:, 0::2] = torch.sin(pos * freq)",
            "pe[:, 1::2] = torch.cos(pos * freq)",
            colors={3: t.highlight_color, 4: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("In deep learning: a Transformer's position encodings start from arange.")
        self.play(FadeIn(rows[2:5]))
        self.say("Each pair of channels gets a frequency, and the frequencies are a logspace.")
        self.play(FadeIn(rows[5:]))
        self.say("Fast waves tell near positions apart; slow waves tell far ones apart.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("arange(a, b, step): a, a + step, ..., stops before b", 26),
            self.words("linspace(a, b, n): n values, both ends included", 26),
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
