"""T.17 Type promotion and dtypes.

Goal: when two tensors meet in an operation, PyTorch picks one dtype for the
result. It looks at the categories first, bool < integer < floating <
complex, and takes the higher one. Inside a category, a tensor with
dimensions outranks a zero-dim tensor, which outranks a Python number. A
Python number that brings a new category gets the default dtype, float32.

Misunderstanding it corrects: that the result has room for the answer. The
dtype is chosen from the types alone, never from the values. int8 plus a
zero-dim 1000 stays int8 and wraps around to -23; float16 plus 1e5 stays
float16 and becomes inf.

Steps: the dtypes laid out by category; int64 plus a Python float, which
climbs to float32; float16 plus bfloat16, where neither holds the other and
the answer is float32; how far apart float16 and bfloat16 numbers sit near
1000; the zero-dim rule and its one exception; true division and in-place
ops; casts, which truncate toward zero; loss scaling for float16 gradients.

Design choices: the operands light blue, the promotion path and the result
yellow, overflow and errors vermilion. The dtypes stay on screen as a map.

Limits: complex numbers appear on the map only. Quantized dtypes and the
float8 types are not covered.

Sources: PyTorch docs for ``torch.result_type``, ``torch.promote_types``,
``torch.can_cast``, ``torch.finfo``, ``torch.Tensor.to`` and
``torch.amp.GradScaler``; PyTorch notes, "Type promotion" in the Tensor
Attributes page. Micikevicius et al., "Mixed Precision Training" (2018).
Encyclopedia entry T.17.

Render it with:

    manim -qm gallery/t17_dtypes.py DtypeFilm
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
    Create,
    FadeIn,
    FadeOut,
    Line,
    RoundedRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import CodeLines, TextAxes, get_theme

# Where each dtype sits on the map: (x, y).
PLACES: dict[str, tuple[float, float]] = {
    "bool": (-5.6, -1.6),
    "uint8": (-3.9, -1.6),
    "int8": (-2.3, -1.6),
    "int16": (-3.1, -0.5),
    "int32": (-3.1, 0.6),
    "int64": (-3.1, 1.7),
    "float16": (-0.5, -1.6),
    "bfloat16": (1.3, -1.6),
    "float32": (0.4, 0.05),
    "float64": (0.4, 1.7),
    "complex64": (3.6, 0.05),
    "complex128": (3.6, 1.7),
}
EDGES = [
    ("uint8", "int16"),
    ("int8", "int16"),
    ("int16", "int32"),
    ("int32", "int64"),
    ("float16", "float32"),
    ("bfloat16", "float32"),
    ("float32", "float64"),
    ("complex64", "complex128"),
]
HEADS = {"bool": -5.6, "integer": -3.1, "floating": 0.4, "complex": 3.6}
SCALE = 65536.0
GRAD = 1e-8


def name(dtype: torch.dtype) -> str:
    """torch.float32 -> 'float32'."""
    return str(dtype).removeprefix("torch.")


def t17_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    ints = torch.tensor([1, 2])
    i8 = torch.tensor([1], dtype=torch.int8)
    f16 = torch.tensor([1.0], dtype=torch.float16)
    near = torch.tensor(1000.0)
    try:
        torch.tensor([1, 2]).add_(1.5)
        in_place = ""
    except RuntimeError as e:
        in_place = str(e)
    finfo = {
        name(d): {
            "max": torch.finfo(d).max,
            "eps": torch.finfo(d).eps,
        }
        for d in (torch.float16, torch.bfloat16, torch.float32)
    }
    tiny = torch.tensor(GRAD, dtype=torch.float16)
    scaled = torch.tensor(GRAD * SCALE, dtype=torch.float16)
    return {
        "int_plus_float": name((ints + 1.5).dtype),
        "int_plus_float_values": (ints + 1.5).tolist(),
        "default": name(torch.get_default_dtype()),
        "f16_bf16": name(torch.promote_types(torch.float16, torch.bfloat16)),
        "u8_i8": name(torch.promote_types(torch.uint8, torch.int8)),
        "int64_f16": name(torch.promote_types(torch.int64, torch.float16)),
        "bool_bool": bool(torch.tensor(True) + torch.tensor(True)),
        "bool_bool_dtype": name((torch.tensor([True]) + torch.tensor([True])).dtype),
        "bool_int": name((torch.tensor([True]) + 1).dtype),
        "finfo": finfo,
        "f16_1000": float(near.to(torch.float16) + torch.tensor(0.3, dtype=torch.float16)),
        "bf16_1000": float(near.to(torch.bfloat16) + torch.tensor(0.3, dtype=torch.bfloat16)),
        "bf16_1003": float(near.to(torch.bfloat16) + torch.tensor(3.0, dtype=torch.bfloat16)),
        "zero_dim": name((i8 + torch.tensor(1000)).dtype),
        "zero_dim_value": int((i8 + torch.tensor(1000))[0]),
        "one_dim": name((i8 + torch.tensor([1000])).dtype),
        "one_dim_value": int((i8 + torch.tensor([1000]))[0]),
        "same_cat": name((torch.tensor([1.0]) + torch.tensor(2.0, dtype=torch.float64)).dtype),
        "new_cat": name((torch.tensor([1]) + torch.tensor(2.5, dtype=torch.float64)).dtype),
        "f16_big": float((f16 + 1e5)[0]),
        "f16_big_dtype": name((f16 + 1e5).dtype),
        "divide": (torch.tensor([3]) / 2).tolist(),
        "divide_dtype": name((torch.tensor([3]) / 2).dtype),
        "floor_div": (torch.tensor([3, -3]) // 2).tolist(),
        "in_place": in_place,
        "can_cast_down": torch.can_cast(torch.float32, torch.int32),
        "can_cast_up": torch.can_cast(torch.int32, torch.float32),
        "truncated": torch.tensor([-1.7, 2.7]).to(torch.int64).tolist(),
        "tiny_grad": float(tiny),
        "scaled_grad": float(scaled),
        "unscaled": float(scaled.float() / SCALE),
    }


class DtypeFilm(Film):
    """The T.17 film: how PyTorch picks the dtype of a result."""

    film_id = "t17_dtypes"
    title = "T.17  Type promotion and dtypes"

    def construct(self) -> None:
        """Play the film."""
        self.n = t17_numbers()
        self.theme = get_theme()
        self.promise()
        self.lattice()
        self.int_plus_float()
        self.half_types()
        self.spacing()
        self.zero_dim()
        self.overflow()
        self.division()
        self.casting()
        self.loss_scaling()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def node(self, dtype: str) -> VGroup:
        """One dtype as a box with its name."""
        t = self.theme
        label = self.mono(dtype, 19)
        box = RoundedRectangle(
            corner_radius=0.12,
            width=max(label.width + 0.35, 1.25),
            height=0.55,
            stroke_color=t.stroke_color,
            stroke_width=2,
        )
        x, y = PLACES[dtype]
        return VGroup(box, label).move_to(RIGHT * x + UP * y)

    def light(self, dtype: str, color: str) -> Any:
        """Colour a node's box."""
        box = self.nodes[dtype][0]
        return box.animate.set_stroke(color, width=5).set_fill(color, opacity=0.2)

    def unlight(self, *dtypes: str) -> list[Any]:
        """Put nodes back to plain."""
        t = self.theme
        return [
            self.nodes[d][0].animate.set_stroke(t.stroke_color, width=2).set_fill(opacity=0)
            for d in dtypes
        ]

    def path(self, a: str, b: str) -> Arrow:
        """A yellow arrow from one node to another."""
        return Arrow(
            self.nodes[a].get_center(),
            self.nodes[b].get_center(),
            buff=0.35,
            color=self.theme.highlight_color,
            stroke_width=6,
        )

    def code(self, text: str, color: str | None = None) -> Text:
        """A line of code under the map."""
        return self.mono(text, 21, color).move_to(DOWN * 2.6)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        t = self.theme
        lines = VGroup(
            self.words("int + float = ?", 34),
            self.words("PyTorch decides from the types, never the values.", 26, t.highlight_color),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Every tensor has a dtype: how each number is stored, and how many bits it gets.")
        self.say("When two dtypes meet, the result needs one. This film is about who wins.")
        self.say("Get it wrong and numbers overflow, round or vanish, without an error.")
        self.play(FadeOut(lines))

    # 1. The map.
    def lattice(self) -> None:
        """Storyboard 1: the dtypes by category."""
        n, t = self.n, self.theme
        self.nodes = {d: self.node(d) for d in PLACES}
        heads = VGroup(
            *(
                self.words(h, 22, t.muted_text_color).move_to(RIGHT * x + UP * 2.6)
                for h, x in HEADS.items()
            )
        )
        edges = VGroup(
            *(
                Line(
                    self.nodes[a].get_top(),
                    self.nodes[b].get_bottom(),
                    color=t.stroke_color,
                    stroke_width=2,
                )
                for a, b in EDGES
            )
        )
        cats = VGroup(
            *(
                self.words("<", 26, t.muted_text_color).move_to(RIGHT * (x0 + x1) / 2 + UP * 2.6)
                for x0, x1 in zip(list(HEADS.values()), list(HEADS.values())[1:], strict=False)
            )
        )
        self.play(FadeIn(heads), FadeIn(cats))
        self.say("Four families of dtypes, from left to right: bool, integer, floating, complex.")
        groups = {
            "bool": ["bool"],
            "integer": ["uint8", "int8", "int16", "int32", "int64"],
            "floating": ["float16", "bfloat16", "float32", "float64"],
            "complex": ["complex64", "complex128"],
        }
        for fam, ds in groups.items():
            self.play(*(FadeIn(self.nodes[d]) for d in ds), run_time=0.7)
            if fam == "integer":
                self.play(Create(edges[:4]))
                self.say(
                    "Integers grow upward: 8, 16, 32, 64 bits. Each holds everything below it."
                )
            elif fam == "floating":
                self.play(Create(edges[4:7]))
                self.say("Floats too. At the bottom sit two 16-bit types, side by side.")
        self.play(Create(edges[7:]))
        self.say(
            "The first rule: the higher family wins. Any integer plus any float gives a float."
        )
        self.say(f"So int64 plus float16 is {n['int64_f16']}, even though int64 has more bits.")
        self.mark_poster()
        self.heads, self.edges, self.cats = heads, edges, cats

    # 2. int64 + a Python float.
    def int_plus_float(self) -> None:
        """Storyboard 2: int64 + 1.5 climbs to the default float."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        code = self.code("torch.tensor([1, 2]) + 1.5")
        chip = self.mono("1.5", 22, blue).next_to(self.heads[2], DOWN, buff=0.15).shift(LEFT * 1.4)
        self.play(FadeIn(code), self.light("int64", blue), FadeIn(chip))
        self.say("torch.tensor([1, 2]) has dtype int64. 1.5 is a Python float: it has no dtype.")
        self.say(
            "It brings only its family, floating. Floating beats integer, so the result is a float."
        )
        arrow = self.path("int64", "float32")
        self.play(Create(arrow), self.light("float32", yellow))
        result = self.code(
            f"torch.tensor([1, 2]) + 1.5  ->  {n['int_plus_float_values']}, {n['int_plus_float']}",
            yellow,
        )
        self.play(FadeOut(code), FadeIn(result))
        self.say(
            f"Which float? The default dtype, {n['default']}. Not float64, though Python's own "
            "floats are 64 bits."
        )
        self.play(FadeOut(arrow), FadeOut(result), FadeOut(chip), *self.unlight("int64", "float32"))

    # 3. float16 + bfloat16.
    def half_types(self) -> None:
        """Storyboard 3: neither 16-bit float holds the other."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        code = self.code("torch.promote_types(torch.float16, torch.bfloat16)")
        self.play(FadeIn(code), self.light("float16", blue), self.light("bfloat16", blue))
        self.say("Now two floats of the same size: float16 and bfloat16. Which one wins?")
        f = n["finfo"]
        table = (
            VGroup(
                self.mono("            largest     gap at 1", 17, t.muted_text_color),
                self.mono(f"float16   {f['float16']['max']:>9.0f}   {f['float16']['eps']:.5f}", 17),
                self.mono(
                    f"bfloat16  {f['bfloat16']['max']:>9.2e}   {f['bfloat16']['eps']:.5f}", 17
                ),
                self.mono(f"float32   {f['float32']['max']:>9.2e}   {f['float32']['eps']:.1e}", 17),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.15)
            .move_to(RIGHT * 4.6 + DOWN * 1.3)
        )
        self.play(FadeIn(table[:3]))
        self.say(
            f"float16 is finer: neighbouring numbers near 1 are {f['float16']['eps']:.4f} apart. "
            f"But nothing above {f['float16']['max']:.0f} fits."
        )
        self.say(
            "bfloat16 reaches about 3 times 10 to the 38, as far as float32, "
            "but its steps are 8 times coarser."
        )
        self.say("Neither can hold every value of the other. So neither can be the answer.")
        a1, a2 = self.path("float16", "float32"), self.path("bfloat16", "float32")
        self.play(Create(a1), Create(a2), self.light("float32", yellow), FadeIn(table[3]))
        result = self.code(
            f"torch.promote_types(torch.float16, torch.bfloat16)  ->  {n['f16_bf16']}", yellow
        )
        self.play(FadeOut(code), FadeIn(result))
        self.say(
            f"PyTorch climbs to the smallest type that holds both: {n['f16_bf16']}. "
            "The two arrows meet there."
        )
        self.play(
            FadeOut(a1),
            FadeOut(a2),
            FadeOut(result),
            FadeOut(table),
            *self.unlight("float16", "bfloat16", "float32"),
        )
        self.say(
            f"The same happens with uint8 and int8: neither holds the other, "
            f"and the answer is {n['u8_i8']}."
        )
        self.clear()

    def spacing(self) -> None:
        """How far apart float16 and bfloat16 numbers are near 1000."""
        n, t = self.n, self.theme
        yellow, red = t.highlight_color, t.error_color
        top = TextAxes(
            (998, 1006),
            (0, 1),
            x_labels={v: str(v) for v in (998, 1000, 1002, 1004, 1006)},
            x_length=10,
            y_length=1,
        ).move_to(UP * 1.3)
        low = TextAxes(
            (998, 1006),
            (0, 1),
            x_labels={v: str(v) for v in (998, 1000, 1002, 1004, 1006)},
            x_length=10,
            y_length=1,
        ).move_to(DOWN * 1.2)

        def ticks(axes: TextAxes, step: float, color: str) -> VGroup:
            values = [998 + k * step for k in range(int(8 / step) + 1)]
            return VGroup(
                *(
                    Line(axes.c2p(v, 0), axes.c2p(v, 0.45), color=color, stroke_width=3)
                    for v in values
                )
            )

        names = VGroup(
            self.mono("float16", 20, t.forward_color)
            .next_to(top, UP, buff=0.1)
            .align_to(top, LEFT),
            self.mono("bfloat16", 20, t.forward_color)
            .next_to(low, UP, buff=0.1)
            .align_to(low, LEFT),
        )
        self.play(
            Create(top.x_axis),
            FadeIn(top.x_labels),
            Create(low.x_axis),
            FadeIn(low.x_labels),
            FadeIn(names),
        )
        self.say("Look closer, near 1000. Each tick is a number the type can store exactly.")
        self.play(
            Create(ticks(top, 0.5, t.forward_color)), Create(ticks(low, 4.0, t.forward_color))
        )
        self.say("float16 has a number every 0.5 here. bfloat16 only every 4.")
        mark_top = self.mono(f"1000 + 0.3 = {n['f16_1000']:g}", 20, yellow).next_to(
            top, DOWN, buff=0.35
        )
        mark_low = self.mono(
            f"1000 + 0.3 = {n['bf16_1000']:g}     1000 + 3 = {n['bf16_1003']:g}", 20, red
        ).next_to(low, DOWN, buff=0.35)
        self.play(FadeIn(mark_top))
        self.say(f"Add 0.3 to 1000 in float16 and you get {n['f16_1000']:g}: the nearest tick.")
        self.play(FadeIn(mark_low))
        self.say(
            f"In bfloat16 the 0.3 disappears, and even 3 jumps to {n['bf16_1003']:g}. "
            "Results land on the nearest tick."
        )
        self.say("That is why the dtype of a result matters: it decides which ticks exist.")
        self.clear()
        self.bring_back_map()

    def bring_back_map(self) -> None:
        """Show the dtype map again."""
        self.play(
            FadeIn(self.heads),
            FadeIn(self.cats),
            FadeIn(self.edges),
            *(FadeIn(m) for m in self.nodes.values()),
        )

    # 4. The zero-dim rule.
    def zero_dim(self) -> None:
        """Storyboard 4: dimensions outrank zero-dim tensors in a family."""
        n, t = self.n, self.theme
        blue, yellow, red = t.forward_color, t.highlight_color, t.error_color
        code = self.code("torch.tensor([1], dtype=torch.int8) + torch.tensor(1000)")
        self.play(FadeIn(code), self.light("int8", blue), self.light("int64", blue))
        self.say(
            "Inside one family there is a second rule. Here: int8 with one dimension, and a "
            "zero-dim int64 holding 1000."
        )
        self.say(
            "A zero-dim tensor is treated almost like a Python number. "
            "The tensor with dimensions wins."
        )
        self.play(*self.unlight("int64"), self.light("int8", yellow))
        result = self.code(
            f"... + torch.tensor(1000)  ->  [{n['zero_dim_value']}], {n['zero_dim']}", red
        )
        self.play(FadeOut(code), FadeIn(result))
        self.say(
            f"So the result is {n['zero_dim']}, and 1000 doesn't fit in 8 bits. "
            f"It wraps around: 1 + 1000 becomes {n['zero_dim_value']}."
        )
        other = self.code(
            f"... + torch.tensor([1000])  ->  [{n['one_dim_value']}], {n['one_dim']}", yellow
        )
        self.play(
            FadeOut(result), FadeIn(other), *self.unlight("int8"), self.light("int64", yellow)
        )
        self.say(
            f"Give 1000 one dimension, and both tensors count. "
            f"Then int64 wins and you get {n['one_dim_value']}."
        )
        self.play(FadeOut(other), *self.unlight("int64"))
        rows = (
            VGroup(
                self.mono(f"float32 [1.] + float64 zero-dim -> {n['same_cat']}", 18),
                self.mono(f"int64   [1]  + float64 zero-dim -> {n['new_cat']}", 18, yellow),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.15)
            .move_to(DOWN * 2.6)
        )
        self.play(FadeIn(rows[0]))
        self.say(f"Same family, so the dimensions win: float32 stays {n['same_cat']}.")
        self.play(FadeIn(rows[1]))
        self.say(
            "The one exception: a zero-dim tensor from a higher family brings its own dtype. "
            f"int64 plus a zero-dim float64 gives {n['new_cat']}."
        )
        self.play(FadeOut(rows))

    def overflow(self) -> None:
        """The misconception: the result does not make room for the value."""
        n, t = self.n, self.theme
        red = t.error_color
        code = self.code("torch.tensor([1.0], dtype=torch.float16) + 1e5")
        self.play(FadeIn(code), self.light("float16", t.forward_color))
        self.say("A common belief: PyTorch will pick a type big enough for the answer.")
        self.say("Here is float16 plus a Python 1e5. The Python number brings no dtype of its own.")
        self.play(self.light("float16", red))
        result = self.code(f"... + 1e5  ->  [{n['f16_big']}], {n['f16_big_dtype']}", red)
        self.play(FadeOut(code), FadeIn(result))
        self.say(
            f"So the result is {n['f16_big_dtype']}, whose largest number is "
            f"{n['finfo']['float16']['max']:.0f}. 100001 doesn't fit: inf."
        )
        self.say("The dtype is chosen from the types alone. The values are never looked at.")
        self.say("If a result might be large, convert first: x.float() + 1e5.")
        self.play(FadeOut(result), *self.unlight("float16"))
        self.clear()

    def division(self) -> None:
        """True division, floor division and in-place ops."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.tensor([3]) / 2         # {n['divide']}  {n['divide_dtype']}",
            f"torch.tensor([3, -3]) // 2    # {n['floor_div']}",
            "torch.tensor([1, 2]).add_(1.5)",
            f"# RuntimeError: {n['in_place']}",
            f"torch.can_cast(torch.float32, torch.int32)   # {n['can_cast_down']}",
            f"torch.can_cast(torch.int32, torch.float32)   # {n['can_cast_up']}",
            f"True + True   # {n['bool_bool']}, {n['bool_bool_dtype']}: or, not 2",
            colors={
                0: t.highlight_color,
                1: t.forward_color,
                3: t.error_color,
                6: t.highlight_color,
            },
            font_size=19,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say(
            f"Division is special. 3 / 2 between integers gives {n['divide'][0]}, "
            f"a {n['divide_dtype']}. True division always returns a float."
        )
        self.play(FadeIn(rows[1]))
        self.say(
            "For an integer answer, use //. It rounds down: "
            f"-3 // 2 is {n['floor_div'][1]}, not -1."
        )
        self.play(FadeIn(rows[2:4]))
        self.say(
            "Edge case: in-place ops can't change a tensor's dtype. Adding 1.5 into an int64 "
            "tensor in place is an error."
        )
        self.play(FadeIn(rows[4:6]))
        self.say(
            "can_cast tells you which way is safe: int32 to float32 is allowed, "
            "float32 to int32 is not."
        )
        self.play(FadeIn(rows[6]))
        self.say("And bool plus bool stays bool: True + True is True. It acts like or.")
        self.clear()

    # 5. Casting.
    def casting(self) -> None:
        """Storyboard 5: float to int truncates toward zero."""
        n, t = self.n, self.theme
        yellow, red = t.highlight_color, t.error_color
        axes = TextAxes(
            (-3, 3), (0, 1), x_labels=[-3, -2, -1, 0, 1, 2, 3], x_length=10, y_length=1
        ).move_to(DOWN * 0.2)
        code = self.mono("torch.tensor([-1.7, 2.7]).to(torch.int64)", 22).move_to(UP * 2.4)
        self.play(Create(axes.x_axis), FadeIn(axes.x_labels), FadeIn(code))
        self.say("Last, going the other way: casting a float to an integer with .to.")
        dots = VGroup()
        arrows = VGroup()
        for v, w in zip([-1.7, 2.7], n["truncated"], strict=True):
            dots.add(
                self.mono(f"{v:g}", 22, t.forward_color).next_to(axes.c2p(v, 0), UP, buff=0.95)
            )
            arrows.add(
                Arrow(axes.c2p(v, 0.6), axes.c2p(w, 0.6), buff=0, color=yellow, stroke_width=5)
            )
        self.play(FadeIn(dots))
        self.play(Create(arrows))
        result = self.mono(f"-> {n['truncated']}", 24, yellow).next_to(code, DOWN, buff=0.3)
        self.play(FadeIn(result))
        self.say(
            f"It cuts off the fraction, moving toward zero: -1.7 becomes {n['truncated'][0]}, "
            f"2.7 becomes {n['truncated'][1]}. No rounding."
        )
        self.say("Floor division went down instead, to -2. The two disagree for negatives.")
        warn = self.mono(
            "torch.tensor(300.0).to(torch.uint8): undefined, differs by machine", 20, red
        ).move_to(DOWN * 1.9)
        self.play(FadeIn(warn))
        self.say("A float too big for the target type is worse: the answer depends on the machine.")
        self.clear()

    def loss_scaling(self) -> None:
        """A deep-learning use: loss scaling keeps float16 gradients alive."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.tensor({GRAD:g}, dtype=torch.float16)          # {n['tiny_grad']:g}",
            f"torch.tensor({GRAD:g} * {SCALE:g}, dtype=torch.float16)  # {n['scaled_grad']:.6f}",
            f"... .float() / {SCALE:g}                            # {n['unscaled']:.3g}",
            "scaler = torch.amp.GradScaler()",
            "scaler.scale(loss).backward()",
            colors={0: t.error_color, 1: t.gradient_color, 2: t.gradient_color},
            font_size=19,
        ).move_to(UP * 0.5)
        self.play(FadeIn(rows[0]))
        self.say(
            "In deep learning: mixed precision trains in float16 to save memory and time. "
            "But gradients can be tiny."
        )
        self.say(
            f"A gradient of {GRAD:g} is below float16's smallest number. "
            f"It becomes {n['tiny_grad']:g}, and that weight stops learning."
        )
        self.play(FadeIn(rows[1]))
        self.say(
            f"The fix: multiply the loss by {SCALE:g} first. Every gradient is scaled too, "
            "and now it fits."
        )
        self.play(FadeIn(rows[2]))
        self.say("Before the update, convert to float32 and divide the scale back out.")
        self.play(FadeIn(rows[3:]))
        self.say(
            "GradScaler does this for you. With bfloat16 it isn't needed: "
            "its range is the same as float32's."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("bool < integer < floating < complex: the higher family wins", 25),
            self.words("in a family: dimensions > zero-dim > Python number", 25),
            self.words("a Python float into ints gives the default, float32", 25),
            self.words("float16 + bfloat16 = float32; .to(int) cuts toward zero", 25),
            self.words(
                "the dtype comes from the types, not the values: watch for overflow",
                25,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Know your dtypes, and the numbers will be where you expect.")
        self.wait(1)
