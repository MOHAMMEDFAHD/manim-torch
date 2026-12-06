"""Code on screen, a note per line, and the real output the code prints."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from manim import (
    DOWN,
    LEFT,
    UP,
    Animation,
    AnimationGroup,
    Code,
    Rectangle,
    Text,
    VGroup,
)

from manim_torch.core.snippet import SnippetResult, run_snippet
from manim_torch.theme import Theme, get_theme

__all__ = ["CodePanel"]


class CodePanel(VGroup):
    """Show a snippet of code, a note beside each line, and what the code prints.

    The snippet runs when the panel is made (see
    :func:`~manim_torch.core.snippet.run_snippet`), so :meth:`output` shows
    exactly what it printed. A note can be the maths a line computes, such as
    ``y = A x``, and :meth:`focus` lights up one line and its note together.

    Args:
        source: Python code. It runs in a fresh namespace, so it must import
            what it uses.
        steps: One note per code line, or ``None`` for a line without one.
            Leave it out for no notes.
        theme: Sizes and colours; defaults to :func:`manim_torch.get_theme`.
        font_size: Size of the code text.
        style: A Pygments style for the code colours.
        **kwargs: Passed on to :class:`manim.VGroup`.

    Raises:
        ValueError: If ``steps`` doesn't have one entry per code line, or the
            snippet is empty.
        SnippetError: If the snippet doesn't run.

    Example:
        >>> panel = CodePanel('''
        ...     import torch
        ...     x = torch.arange(6).reshape(2, 3)
        ...     print(x.T.stride())
        ... ''', steps=[None, "6 numbers, 2 rows", "swap the strides"])
        >>> panel.output_lines
        ('(1, 3)',)
    """

    def __init__(
        self,
        source: str,
        steps: Sequence[str | None] | None = None,
        theme: Theme | None = None,
        font_size: float = 20,
        style: str = "github-dark",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.theme = theme or get_theme()
        self.result: SnippetResult = run_snippet(source)
        """The snippet's source, printed output and variables."""
        lines = self.result.lines
        if steps is not None and len(steps) != len(lines):
            raise ValueError(
                f"steps has {len(steps)} entries but the code has {len(lines)} lines; "
                "give one per line, None for a line without a note"
            )

        self.code = Code(
            code_string=self.result.source,
            language="python",
            formatter_style=style,
            add_line_numbers=False,
            background="rectangle",
            background_config={
                "fill_color": self.theme.background_color,
                "stroke_color": self.theme.stroke_color,
                "stroke_width": 1,
            },
            paragraph_config={"font_size": font_size},
        )
        line_y = self._line_positions()
        box = self.code.background
        # Each line's height as a fraction of the panel, measured from its top,
        # so focus() still finds the line after the panel is moved or scaled.
        self._line_fraction = [(box.get_top()[1] - y) / box.height for y in line_y]
        width = box.width - 0.1
        height = abs(line_y[0] - line_y[-1]) / max(len(lines) - 1, 1) or 0.4
        self.highlight = Rectangle(
            width=width,
            height=height,
            stroke_width=0,
            fill_color=self.theme.highlight_color,
            fill_opacity=0,
        ).move_to((box.get_center()[0], line_y[0], 0.0))
        """The bar behind the focused line; invisible until :meth:`focus`."""
        self.code.insert(1, self.highlight)  # above the background, below the text

        self.steps = VGroup()
        """One note per code line (an empty group where there is none)."""
        right = self.code.background.get_right()[0] + 0.4
        for y, note in zip(line_y, steps or [None] * len(lines), strict=True):
            if note is None:
                self.steps.add(VGroup())
                continue
            text = Text(
                note,
                font=self.theme.font,
                font_size=font_size,
                color=self.theme.muted_text_color,
            )
            self.steps.add(text.move_to((right + text.width / 2, y, 0.0)))

        self.output_lines: tuple[str, ...] = tuple(self.result.stdout.splitlines())
        """What the snippet printed, line by line."""
        self.output_text = VGroup(
            *(
                Text(
                    line or " ", font="Monospace", font_size=font_size, color=self.theme.text_color
                )
                for line in self.output_lines
            )
        )
        """The printed lines as text. Hidden until :meth:`output`."""
        self.output_label = Text(
            "output",
            font=self.theme.font,
            font_size=font_size * 0.8,
            color=self.theme.muted_text_color,
        )
        """The word "output" above the printed lines. Hidden until :meth:`output`."""
        if self.output_lines:
            self.output_text.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            self.output_text.next_to(self.code, DOWN, buff=0.45, aligned_edge=LEFT)
            self.output_label.next_to(self.output_text, UP, buff=0.1, aligned_edge=LEFT)
        # Part of the panel from the start, so it moves with it, but invisible.
        self.output_label.set_opacity(0)
        self.output_text.set_opacity(0)
        self.add(self.code, self.steps, self.output_label, self.output_text)

    def _line_positions(self) -> list[float]:
        # Height of each code line's centre. A blank line has no shapes, so
        # every line is placed on the even spacing of the lines that do.
        filled = [(k, line) for k, line in enumerate(self.code.code_lines) if len(line)]
        if len(filled) == 1:
            return [float(filled[0][1].get_center()[1])] * len(self.result.lines)
        (k0, first), (k1, last) = filled[0], filled[-1]
        y0, y1 = float(first.get_center()[1]), float(last.get_center()[1])
        step = (y1 - y0) / (k1 - k0)
        return [y0 + (k - k0) * step for k in range(len(self.result.lines))]

    def focus(self, line: int) -> Animation:
        """Return an animation that lights up code line ``line`` (from 0) and its note.

        Raises:
            IndexError: If there is no such line.
        """
        if not 0 <= line < len(self.result.lines):
            raise IndexError(f"line {line} is out of range; the code has {len(self.result.lines)}")
        box = self.code.background
        y = box.get_top()[1] - self._line_fraction[line] * box.height
        target = (self.highlight.get_center()[0], y, 0.0)
        moves: list[Animation] = [
            self.highlight.animate.move_to(target).set_fill(opacity=0.22).build()
        ]
        for k, note in enumerate(self.steps):
            if len(note):
                color = self.theme.highlight_color if k == line else self.theme.muted_text_color
                moves.append(note.animate.set_color(color).build())
        return AnimationGroup(*moves)

    def output(self) -> Animation:
        """Return the printed output fading in under the code.

        Raises:
            ValueError: If the snippet printed nothing.
        """
        if not self.output_lines:
            raise ValueError("the snippet printed nothing, so there is no output to show")
        return AnimationGroup(
            self.output_label.animate.set_opacity(1).build(),
            self.output_text.animate.set_opacity(1).build(),
        )
