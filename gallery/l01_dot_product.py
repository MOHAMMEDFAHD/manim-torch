"""L.01 Dot product, cosine similarity, cross product.

Goal: the dot product multiplies matching parts and adds them. In the plane it
is ‖a‖ times the length of b's shadow on a, so its sign says whether two
arrows agree. Cosine similarity divides the lengths out and keeps only the
angle. The cross product of two 3-D vectors is perpendicular to both, and its
length is the area of the parallelogram they span.

Misunderstanding it corrects: that a large dot product means two vectors are
alike. Length inflates it; cosine similarity is the measure of direction.

Steps: the parts formula; the shadow; b turning so the dot product goes from
positive through 0 to negative; b stretched, the dot product growing while the
cosine stays; both vectors on the unit circle; a zero vector and the eps guard;
attention scores as dot products of a query with keys; the cross product.

Sources: PyTorch docs for ``torch.dot``, ``torch.linalg.vector_norm``,
``torch.nn.functional.cosine_similarity`` (its ``eps`` argument),
``torch.linalg.cross`` and ``torch.softmax``. Encyclopedia entry L.01.

Render it with:

    manim -qm gallery/l01_dot_product.py DotProductFilm
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    UR,
    Arrow,
    Circle,
    Create,
    DashedLine,
    FadeIn,
    FadeOut,
    Line,
    NumberPlane,
    Polygon,
    ReplacementTransform,
    Text,
    ValueTracker,
    VGroup,
    Write,
    always_redraw,
)

from _film import Film
from manim_torch import get_theme
from manim_torch.core.format import fmt

A = (3.0, 0.0)
B = (2.0, 2.0)
TURN_ANGLES = (45.0, 90.0, 135.0)  # degrees from a to b while b turns
STRETCH = 1.5
QUERY = (1.0, 1.0)
KEYS = ((2.0, 1.5), (-1.0, 2.0), (1.5, -2.0))
CROSS_A = (2.0, 0.0, 0.0)
CROSS_B = (1.0, 2.0, 0.0)


def _turned(angle_deg: float) -> torch.Tensor:
    """Return b with its length kept, turned to ``angle_deg`` from a."""
    length = torch.linalg.vector_norm(torch.tensor(B))
    t = math.radians(angle_deg)
    return length * torch.tensor([math.cos(t), math.sin(t)])


def _vec(values: Any) -> str:
    return "[" + ", ".join(fmt(v) for v in values) + "]"


def l01_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a, b = torch.tensor(A), torch.tensor(B)
    dot = torch.dot(a, b)
    norm_a, norm_b = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    cos = F.cosine_similarity(a, b, dim=0)
    shadow = dot / norm_a  # signed length of b's shadow on a

    turned = [_turned(t) for t in TURN_ANGLES]
    turned_dots = [torch.dot(a, v).item() for v in turned]

    long_b = STRETCH * b
    long_dot = torch.dot(a, long_b)
    long_cos = F.cosine_similarity(a, long_b, dim=0)

    unit_a, unit_b = a / norm_a, b / norm_b
    unit_dot = torch.dot(unit_a, unit_b)

    zero = torch.zeros(2)
    zero_cos = F.cosine_similarity(a, zero, dim=0)
    by_hand = torch.dot(a, zero) / (norm_a * torch.linalg.vector_norm(zero))

    q, keys = torch.tensor(QUERY), torch.tensor(KEYS)
    scores = keys @ q
    weights = torch.softmax(scores, dim=0)

    ca, cb = torch.tensor(CROSS_A), torch.tensor(CROSS_B)
    cross = torch.linalg.cross(ca, cb)
    cross_back = torch.linalg.cross(cb, ca)
    area = torch.linalg.vector_norm(cross)
    sin = torch.sqrt(1 - F.cosine_similarity(ca, cb, dim=0) ** 2)
    return {
        "a": a,
        "b": b,
        "products": (a * b).tolist(),
        "dot": dot.item(),
        "norm_a": norm_a.item(),
        "norm_b": norm_b.item(),
        "cos": cos.item(),
        "shadow": shadow.item(),
        "turned": turned,
        "turned_dots": turned_dots,
        "long_dot": long_dot.item(),
        "long_cos": long_cos.item(),
        "unit_dot": unit_dot.item(),
        "zero_cos": zero_cos.item(),
        "by_hand": by_hand.item(),
        "scores": scores.tolist(),
        "weights": weights.tolist(),
        "cross": cross.tolist(),
        "cross_back": cross_back.tolist(),
        "area": area.item(),
        "area_formula": (torch.linalg.vector_norm(ca) * torch.linalg.vector_norm(cb) * sin).item(),
        "perpendicular": (torch.dot(cross, ca).item(), torch.dot(cross, cb).item()),
    }


class DotProductFilm(Film):
    """The L.01 film: shadows, angles, and a vector standing up off the plane."""

    film_id = "l01_dot_product"
    title = "L.01  Dot product, cosine similarity, cross product"

    def construct(self) -> None:
        """Play the film."""
        n = l01_numbers()
        theme = replace(get_theme(), font_size=24)
        focus = theme.highlight_color
        a_color, b_color, n_color = theme.i_hat_color, theme.int_color, theme.bool_color

        def code(text: str, size: float = 22) -> Text:
            return Text(text, font="Monospace", font_size=size, color=theme.text_color)

        def words(text: str, size: float = 24, color: str | None = None) -> Text:
            return Text(text, font=theme.font, font_size=size, color=color or theme.text_color)

        # 0. The promise.
        promise = VGroup(
            words("The dot product measures how much two arrows agree.", 30),
            words("Positive: same way. Zero: at right angles. Negative: opposed.", 24, focus),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(promise))
        self.say("We compute it two ways, then strip out length, then leave the plane.")
        self.play(FadeOut(promise))

        # 1. Two arrows and the parts formula.
        plane = NumberPlane(
            x_range=(-4, 4, 1),
            y_range=(-3, 3, 1),
            x_length=5.6,
            y_length=4.2,
            background_line_style={"stroke_opacity": 0.35},
        ).move_to(LEFT * 3.4 + DOWN * 0.15)

        def arrow(v: Any, color: str) -> Arrow:
            return Arrow(plane.c2p(0, 0), plane.c2p(float(v[0]), float(v[1])), buff=0, color=color)

        va, vb = arrow(n["a"], a_color), arrow(n["b"], b_color)
        la = words("a", 26, a_color).next_to(va.get_end(), DOWN, buff=0.15)
        lb = words("b", 26, b_color).next_to(vb.get_end(), UP, buff=0.1)
        self.play(Create(plane), run_time=1.5)
        self.play(Create(va), Create(vb), FadeIn(la), FadeIn(lb))
        side = VGroup(
            code("a = torch.tensor([3., 0.])"),
            code("b = torch.tensor([2., 2.])"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        side.move_to(RIGHT * 3.4 + UP * 2.2)
        self.play(FadeIn(side))
        self.say("Two vectors in the plane. a points right; b points up and to the right.")
        p = n["products"]
        parts = words(
            "a·b = "
            + " + ".join(f"{fmt(x)}×{fmt(y)}" for x, y in zip(A, B, strict=True))
            + f" = {fmt(p[0])} + {fmt(p[1])} = {fmt(n['dot'])}",
            26,
            focus,
        ).next_to(side, DOWN, buff=0.45)
        dot_code = code(f"torch.dot(a, b)  # {fmt(n['dot'])}").next_to(parts, DOWN, buff=0.3)
        self.play(FadeIn(parts))
        self.say("Multiply matching parts and add them. That is the whole definition.")
        self.play(FadeIn(dot_code))
        self.say(f"torch.dot agrees: {fmt(n['dot'])}.")

        # 2. The shadow.
        foot = plane.c2p(n["shadow"], 0)
        drop = DashedLine(vb.get_end(), foot, color=theme.muted_text_color)
        shadow = Line(plane.c2p(0, 0), foot, color=focus, stroke_width=8)
        self.play(Create(drop))
        self.play(Create(shadow))
        geo = VGroup(
            words(f"shadow of b on a: {fmt(n['shadow'])}", 24, focus),
            words(f"‖a‖ × shadow = {fmt(n['norm_a'])} × {fmt(n['shadow'])} = {fmt(n['dot'])}", 24),
            words(
                f"‖a‖ ‖b‖ cos θ = {fmt(n['norm_a'])} × {fmt(n['norm_b'])} × {fmt(n['cos'])}"
                f" = {fmt(n['dot'])}",
                22,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        geo.next_to(dot_code, DOWN, buff=0.45).align_to(side, LEFT)
        self.play(FadeIn(geo[0]))
        self.say("Drop a line from b's tip onto a. The part of a it covers is b's shadow.")
        self.play(FadeIn(geo[1]))
        self.say("Length of a times the shadow gives the same number: the dot product.")
        self.play(FadeIn(geo[2]))
        self.say("The shadow is ‖b‖ cos θ, which gives the textbook form ‖a‖ ‖b‖ cos θ.")
        self.mark_poster()
        self.play(FadeOut(VGroup(parts, dot_code, geo, drop, shadow)))

        # 3. Turn b: positive, zero, negative.
        angle = ValueTracker(45.0)
        self.remove(vb, lb)

        def current() -> torch.Tensor:
            return _turned(angle.get_value())

        turning = always_redraw(lambda: arrow(current(), b_color))
        turning_shadow = always_redraw(
            lambda: Line(
                plane.c2p(0, 0),
                plane.c2p(torch.dot(n["a"], current()).item() / n["norm_a"], 0),
                color=focus,
                stroke_width=8,
            )
        )
        readout = words("torch.dot(a, b) =", 26).move_to(RIGHT * 2.6 + UP * 0.6)

        def live() -> Text:
            # Two decimals while b moves, so the readout doesn't flicker into
            # 1e-16 near 90°. The exact values are said out loud below.
            dot = round(torch.dot(n["a"], current()).item(), 2) + 0.0
            return words(fmt(dot), 34, focus).next_to(readout, RIGHT, buff=0.25)

        value = always_redraw(live)
        self.add(turning, turning_shadow)
        self.play(FadeIn(readout), FadeIn(value))
        self.say("Now turn b and keep its length. PyTorch recomputes the dot product each frame.")
        verdicts = (
            "positive: the shadow falls on a",
            "zero: no shadow at all",
            "negative: the shadow points back",
        )
        for target, verdict, dot in zip(TURN_ANGLES, verdicts, n["turned_dots"], strict=True):
            if target != angle.get_value():
                self.play(angle.animate.set_value(target), run_time=2.5)
            note = words(f"{fmt(target)}°  {verdict}", 22).next_to(readout, DOWN, buff=0.5)
            note.align_to(readout, LEFT)
            self.play(FadeIn(note))
            if target == 90.0:
                self.say(f"At 90° PyTorch gets {fmt(dot)}: zero, up to rounding.")
                self.say(
                    "cos 90° can't be stored exactly in floating point, so a tiny bit is left."
                )
            else:
                self.say(f"At {fmt(target)}° the dot product is {fmt(dot)}: {verdict}.")
            self.play(FadeOut(note))
        self.play(angle.animate.set_value(45.0), run_time=2)
        self.say("Arrows at right angles are called orthogonal. Their dot product is 0.")
        self.remove(turning, turning_shadow)
        self.play(FadeOut(VGroup(readout, value, side)))
        vb = arrow(n["b"], b_color)
        self.add(vb, lb)

        # 4. Length gets in the way; cosine similarity takes it out.
        long_b = arrow(STRETCH * n["b"], b_color)
        long_label = words(f"{fmt(STRETCH)}b", 26, b_color).next_to(long_b.get_end(), UP, 0.1)
        rows = (
            ("torch.dot(a, b)", n["dot"]),
            (f"torch.dot(a, {fmt(STRETCH)} * b)", n["long_dot"]),
            ("F.cosine_similarity(a, b)", n["cos"]),
            (f"F.cosine_similarity(a, {fmt(STRETCH)} * b)", n["long_cos"]),
        )
        width = max(len(call) for call, _ in rows)
        compare = VGroup(
            *(code(f"{call.ljust(width)}  # {fmt(value)}", 20) for call, value in rows)
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        compare.to_edge(RIGHT, buff=0.6).shift(UP * 1.4)
        self.play(FadeIn(compare[0]))
        self.play(ReplacementTransform(vb, long_b), ReplacementTransform(lb, long_label))
        self.play(FadeIn(compare[1]))
        self.say(
            f"Make b {fmt(STRETCH)} times longer. The dot product grows to {fmt(n['long_dot'])}."
        )
        self.say("Same direction, bigger number. So a big dot product does not mean 'alike'.")
        self.play(FadeIn(compare[2:]))
        self.say("Cosine similarity divides by both lengths. It keeps only the angle.")

        unit = Circle(radius=plane.x_length / 8, color=theme.muted_text_color).move_to(
            plane.c2p(0, 0)
        )
        ua = arrow(n["a"] / n["norm_a"], a_color)
        ub = arrow(n["b"] / n["norm_b"], b_color)
        unit_text = words(
            f"on the unit circle: a·b = {fmt(n['unit_dot'])} = cos θ", 24, focus
        ).next_to(compare, DOWN, buff=0.5)
        self.play(Create(unit))
        self.play(
            ReplacementTransform(va, ua),
            ReplacementTransform(long_b, ub),
            FadeOut(la),
            FadeOut(long_label),
        )
        self.play(FadeIn(unit_text))
        self.say("Shrink both arrows to length 1. Their dot product is now the cosine itself.")

        zero_rows = VGroup(
            code("z = torch.zeros(2)", 20),
            code(f"F.cosine_similarity(a, z)  # {fmt(n['zero_cos'])}", 20),
            code(f"a @ z / (a.norm() * z.norm())  # {fmt(n['by_hand'])}", 20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        zero_rows.next_to(unit_text, DOWN, buff=0.45).align_to(compare, LEFT)
        self.play(FadeIn(zero_rows))
        self.say("A zero vector has no direction. Dividing by its length by hand gives nan.")
        self.say("cosine_similarity guards the division with a tiny eps, so it returns 0.")
        self.play(FadeOut(VGroup(plane, unit, ua, ub, compare, unit_text, zero_rows)))

        # 5. Deep learning: attention scores.
        plane2 = plane.copy().move_to(LEFT * 3.4 + DOWN * 0.15)
        q = arrow(QUERY, focus)
        q_label = words("q", 26, focus).next_to(q.get_end(), UR, buff=0.05)
        keys = VGroup(*(arrow(k, b_color) for k in KEYS))
        key_labels = VGroup(
            *(
                words(f"k{i}  {fmt(s)}", 22, b_color).next_to(key.get_end(), RIGHT, buff=0.1)
                for i, (key, s) in enumerate(zip(keys, n["scores"], strict=True))
            )
        )
        att = VGroup(
            code("scores = keys @ q"),
            code(f"# {_vec(n['scores'])}"),
            code("torch.softmax(scores, dim=0)"),
            code(f"# {_vec(n['weights'])}"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        att.move_to(RIGHT * 3.4 + UP * 0.8)
        self.play(FadeIn(plane2), Create(q), FadeIn(q_label))
        self.play(Create(keys), FadeIn(key_labels))
        self.say("In attention, a query q is compared with every key by a dot product.")
        self.play(FadeIn(att[:2]))
        self.say("keys @ q does all three dot products at once: one score per key.")
        self.play(FadeIn(att[2:]))
        self.say(
            f"softmax turns scores into weights. The key that agrees most gets "
            f"{fmt(max(n['weights']))} of the attention."
        )
        self.play(FadeOut(VGroup(plane2, q, q_label, keys, key_labels, att)))

        # 6. The cross product, drawn in a projection.
        origin = LEFT * 5.0 + DOWN * 1.4
        ex, ey, ez = np.array([1.1, -0.35, 0]), np.array([0.75, 0.55, 0]), np.array([0, 0.9, 0])

        def p3(v: Any) -> np.ndarray:
            return origin + float(v[0]) * ex + float(v[1]) * ey + float(v[2]) * ez

        axes = VGroup(
            *(
                Line(p3((0, 0, 0)), p3(tip), color=theme.muted_text_color, stroke_width=2)
                for tip in ((3.2, 0, 0), (0, 3.0, 0), (0, 0, 4.5))
            )
        )
        ca = Arrow(p3((0, 0, 0)), p3(CROSS_A), buff=0, color=a_color)
        cb = Arrow(p3((0, 0, 0)), p3(CROSS_B), buff=0, color=b_color)
        para = Polygon(
            p3((0, 0, 0)),
            p3(CROSS_A),
            p3(np.add(CROSS_A, CROSS_B)),
            p3(CROSS_B),
            color=focus,
            fill_opacity=0.25,
            stroke_width=2,
        )
        normal = Arrow(p3((0, 0, 0)), p3(n["cross"]), buff=0, color=n_color)
        labels = VGroup(
            words("a", 24, a_color).next_to(ca.get_end(), DOWN, buff=0.1),
            words("b", 24, b_color).next_to(cb.get_end(), UP, buff=0.1),
            words("a × b", 24, n_color).next_to(normal.get_end(), RIGHT, buff=0.1),
        )
        note = (
            words(
                "a 3-D drawing on a flat screen: lengths are not to scale",
                18,
                theme.muted_text_color,
            )
            .to_edge(DOWN, buff=1.2)
            .to_edge(LEFT, buff=0.6)
        )
        cross_rows = VGroup(
            code(f"a = torch.tensor({_vec(CROSS_A)})"),
            code(f"b = torch.tensor({_vec(CROSS_B)})"),
            code(f"torch.linalg.cross(a, b)  # {_vec(n['cross'])}"),
            words(f"length {fmt(n['area'])} = area of the parallelogram", 22, focus),
            code(f"torch.linalg.cross(b, a)  # {_vec(n['cross_back'])}"),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        cross_rows.to_edge(RIGHT, buff=0.5).shift(UP * 0.6)
        self.play(Create(axes), FadeIn(note))
        self.play(Create(ca), Create(cb), FadeIn(labels[:2]), FadeIn(cross_rows[:2]))
        self.say("In 3-D there is a second product. It returns a vector, not a number.")
        self.play(FadeIn(para))
        self.play(Create(normal), FadeIn(labels[2]), FadeIn(cross_rows[2]))
        self.say(f"a × b stands straight up off the plane of a and b: {_vec(n['cross'])}.")
        self.play(FadeIn(cross_rows[3]))
        self.say(
            f"Its length, {fmt(n['area'])}, is the area of the parallelogram: "
            f"‖a‖ ‖b‖ sin θ = {fmt(n['area_formula'])}."
        )
        self.play(FadeIn(cross_rows[4]))
        self.say("Swap the order and it points down. Curl your right hand from a to b: thumb up.")
        self.play(FadeOut(VGroup(axes, ca, cb, para, normal, labels, note, cross_rows)))

        # 7. The summary.
        summary = VGroup(
            words("a·b = Σ aᵢbᵢ = ‖a‖ ‖b‖ cos θ: one number", 28),
            words("its sign: same way, at right angles, or opposed", 28),
            words("cosine similarity: the angle alone, lengths divided out", 28, focus),
            words("a × b: a vector at right angles, as long as the area", 28),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(summary), run_time=2.5)
        self.say("Attention, similarity search and losses all start from these.")
        self.wait(1)
