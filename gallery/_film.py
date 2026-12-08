"""What every gallery film shares: a title, subtitles, and a caption file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from manim import DOWN, UL, BackgroundRectangle, FadeIn, FadeOut, Scene, Text, VGroup, VMobject

from manim_torch import get_theme

SUBTITLE_SIZE = 22
# Seconds a viewer needs per word, plus a moment to look at the picture.
SECONDS_PER_WORD = 0.32
LOOK_TIME = 0.8


class Film(Scene):
    """A scene with a title in the corner and subtitles at the bottom.

    Every call to :meth:`say` shows a subtitle and notes when it appeared.
    After rendering, the subtitles are written as a WebVTT file next to the
    video, so the captions always match what was on screen.
    """

    film_id = "film"
    title = ""

    def setup(self) -> None:
        super().setup()  # lets a film also be, say, a TorchLinearMapScene
        self.captions: list[tuple[float, str]] = []
        self._subtitle: VGroup | None = None
        self.poster: Any = None
        self.poster_time: float | None = None
        theme = get_theme()
        if self.title:
            heading = Text(self.title, font=theme.font, font_size=24, color=theme.muted_text_color)
            # Foreground mobjects stay on top, even of a plane that moves.
            # A high z-index keeps the title above anything a film layers on top.
            self.add_foreground_mobjects(
                self.backed(heading.to_corner(UL, buff=0.35)).set_z_index(100)
            )

    def say(self, words: str, run_time: float = 0.6) -> None:
        """Show ``words`` as the subtitle, replacing the one before.

        The film then holds still long enough to read it.
        """
        theme = get_theme()
        new = Text(words, font=theme.font, font_size=SUBTITLE_SIZE, color=theme.text_color)
        if new.width > 12.5:
            new.scale_to_fit_width(12.5)
        new.to_edge(DOWN, buff=0.3)
        backed = self.backed(new).set_z_index(100)
        self.captions.append((self.renderer.time, words))
        if self._subtitle is None:
            self.play(FadeIn(backed), run_time=run_time)
        else:
            self.remove_foreground_mobjects(self._subtitle)
            self.play(FadeOut(self._subtitle), FadeIn(backed), run_time=run_time)
        self._subtitle = backed
        self.add_foreground_mobjects(backed)
        self.wait(len(words.split()) * SECONDS_PER_WORD + LOOK_TIME)

    def mark_poster(self) -> None:
        """Keep the frame on screen now as the film's poster image.

        ``scripts/build_web.py`` saves it as ``poster.png``. A film that never
        calls this gets its last frame instead.
        """
        self.poster = self.renderer.get_frame().copy()
        self.poster_time = self.renderer.time

    @staticmethod
    def backed(mob: VMobject, buff: float = 0.1) -> VGroup:
        """Put a dark box behind ``mob`` so it stays readable over a grid."""
        theme = get_theme()
        box = BackgroundRectangle(mob, color=theme.background_color, fill_opacity=0.85, buff=buff)
        return VGroup(box, mob)

    def tear_down(self) -> None:
        movie = getattr(self.renderer.file_writer, "movie_file_path", None)
        if movie:
            Path(movie).with_suffix(".vtt").write_text(
                to_webvtt(self.captions, self.renderer.time), encoding="utf-8"
            )


def to_webvtt(captions: list[tuple[float, str]], end: float) -> str:
    """Turn (start time, words) pairs into a WebVTT file; each cue lasts until the next."""
    lines = ["WEBVTT", ""]
    for n, (start, words) in enumerate(captions):
        stop = captions[n + 1][0] if n + 1 < len(captions) else end
        lines += [str(n + 1), f"{_stamp(start)} --> {_stamp(stop)}", words, ""]
    return "\n".join(lines)


def _stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
