"""T.01 Tensor as an n-dimensional array.

Goal: a tensor is a grid of numbers. Its rank (``ndim``) is how many indices
it takes to pick one number, its shape lists the size of each dimension, and
every element shares one dtype and one device.

Misunderstanding it corrects: in physics a "tensor" is a multilinear map that
changes with the coordinates. In PyTorch the word means this array, nothing
more.

Steps: a number, a row, a table and a stack of tables, each with the line of
code that makes it and the index that picks one element; numel as a product;
an empty tensor; an image batch as rank 4; dtype and device.

Sources: PyTorch docs for ``torch.tensor``, ``Tensor.shape``, ``Tensor.ndim``,
``Tensor.numel``, ``torch.get_default_dtype`` and ``torch.nn.Conv2d`` (which
takes input of shape (N, C, H, W)). Encyclopedia entry T.01.

Render it with:

    manim -qm gallery/t01_tensor.py TensorFilm
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    DashedVMobject,
    FadeIn,
    FadeOut,
    Rectangle,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import TensorGrid, get_theme
from manim_torch.core.format import fmt

# The tensors the film builds, one rank at a time: name, the line shown, the
# same line as code, and the index the film uses to pick one element. A test
# checks that each line shown makes exactly the tensor drawn.
STEPS = (
    ("s", "torch.tensor(3.0)", lambda: torch.tensor(3.0), ()),
    ("v", "torch.tensor([1., 2., 3.])", lambda: torch.tensor([1.0, 2.0, 3.0]), (2,)),
    ("M", "torch.arange(6.).reshape(2, 3)", lambda: torch.arange(6.0).reshape(2, 3), (1, 2)),
    (
        "C",
        "torch.arange(24.).reshape(2, 3, 4)",
        lambda: torch.arange(24.0).reshape(2, 3, 4),
        (1, 2, 3),
    ),
)
EMPTY = ("torch.zeros(0, 5)", lambda: torch.zeros(0, 5))
# A small image batch the film can draw, and the size a real one often has.
IMAGES = ("torch.zeros(2, 3, 4, 4)", lambda: torch.zeros(2, 3, 4, 4))
REAL_IMAGES = ("torch.zeros(8, 3, 32, 32)", lambda: torch.zeros(8, 3, 32, 32))
# Same kind of values, three dtypes, then a mixed list.
DTYPE_STEPS = (
    ("torch.tensor([1., 2., 3.])", lambda: torch.tensor([1.0, 2.0, 3.0])),
    ("torch.tensor([1, 2, 3])", lambda: torch.tensor([1, 2, 3])),
    ("torch.tensor([True, False, True])", lambda: torch.tensor([True, False, True])),
)
MIXED = ("torch.tensor([1, 2.5])", lambda: torch.tensor([1, 2.5]))


def _dtype(t: torch.Tensor) -> str:
    return str(t.dtype).removeprefix("torch.")


def _index_text(index: tuple[int, ...]) -> str:
    return "[" + ", ".join(str(i) for i in index) + "]"


def t01_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    tensors = [make() for _, _, make, _ in STEPS]
    picked = [t[index].item() for t, (_, _, _, index) in zip(tensors, STEPS, strict=True)]
    empty = EMPTY[1]()
    images = IMAGES[1]()
    real = REAL_IMAGES[1]()
    typed = [make() for _, make in DTYPE_STEPS]
    mixed = MIXED[1]()
    return {
        "tensors": tensors,
        "shapes": [tuple(t.shape) for t in tensors],
        "ndims": [t.ndim for t in tensors],
        "numels": [t.numel() for t in tensors],
        "picked": picked,
        "size_product": math.prod(tensors[-1].shape),
        "empty_shape": tuple(empty.shape),
        "empty_ndim": empty.ndim,
        "empty_numel": empty.numel(),
        "images_shape": tuple(images.shape),
        "images_ndim": images.ndim,
        "images_numel": images.numel(),
        "real_shape": tuple(real.shape),
        "real_numel": real.numel(),
        "typed": typed,
        "dtypes": [_dtype(t) for t in typed],
        "mixed": mixed,
        "mixed_dtype": _dtype(mixed),
        "default_dtype": _dtype(torch.tensor(0.0)),
        "device": str(tensors[-1].device),
    }


class TensorFilm(Film):
    """The T.01 film: a number grows into a vector, a table and a stack."""

    film_id = "t01_tensor"
    title = "T.01  Tensor as an n-dimensional array"

    def construct(self) -> None:
        """Play the film."""
        n = t01_numbers()
        theme = replace(get_theme(), cell_size=0.55, font_size=20, label_size=20)
        focus = theme.highlight_color

        def code(text: str, size: float = 24) -> Text:
            return Text(text, font="Monospace", font_size=size, color=theme.text_color)

        def words(text: str, size: float = 24, color: str | None = None) -> Text:
            return Text(text, font=theme.font, font_size=size, color=color or theme.text_color)

        # 0. The promise.
        promise = VGroup(
            words("A tensor is a grid of numbers.", 32),
            words("Its rank is how many indices it takes to pick one number.", 26, focus),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(promise))
        self.say("This film builds one, a dimension at a time, and reads it with PyTorch.")
        self.play(FadeOut(promise))

        # 1-4. One rank at a time: the code, the grid, what PyTorch says, one element.
        explain = (
            (
                "Rank 0 is a single number. It has no dimensions, so its shape is ().",
                "No index needed: s.item() reads the one number.",
            ),
            (
                "Rank 1 lines numbers up in a row. One dimension, dim 0, of size 3.",
                "One index picks one element: v[2] is the third number.",
            ),
            (
                "Rank 2 stacks rows into a table. dim 0 counts rows, dim 1 counts columns.",
                "Two indices: M[1, 2] is row 1, column 2. Counting starts at 0.",
            ),
            (
                "Rank 3 stacks tables into layers. dim 0 picks the layer.",
                "Three indices: C[1, 2, 3] is layer 1, row 2, column 3.",
            ),
        )
        shown: VGroup | None = None
        for k, ((name, line, _, index), (what, how)) in enumerate(zip(STEPS, explain, strict=True)):
            tensor = n["tensors"][k]
            grid = TensorGrid(tensor, theme=theme).move_to(DOWN * 0.1)
            line_text = code(f"{name} = {line}").to_edge(UP, buff=1.0)
            fact = words(
                f"shape {n['shapes'][k]}   ndim {n['ndims'][k]}   numel {n['numels'][k]}",
                color=focus,
            ).next_to(grid, DOWN, buff=0.55)
            arrows = grid.axis_arrows()
            if shown is None:
                self.play(FadeIn(line_text))
                self.play(FadeIn(grid))
            else:
                self.play(ReplacementTransform(shown, VGroup(line_text, grid)), run_time=1.5)
            self.play(FadeIn(arrows))
            self.say(what)
            self.play(FadeIn(fact))

            if k == 3:
                # The front layer hides the back one: lay the layers side by side.
                self.say("Only the front layer's numbers show. Lay the layers side by side.")
                flat = TensorGrid(tensor, theme=theme, layers="side_by_side").move_to(UP * 0.35)
                flat_arrows = flat.axis_arrows()
                self.play(
                    ReplacementTransform(grid, flat),
                    ReplacementTransform(arrows, flat_arrows),
                    fact.animate.next_to(VGroup(flat, flat_arrows), DOWN, buff=0.4),
                    run_time=1.5,
                )
                grid, arrows = flat, flat_arrows

            pick = code(
                f"{name}.item()  # {fmt(n['picked'][k])}"
                if not index
                else f"{name}{_index_text(index)}  # {fmt(n['picked'][k])}",
                24,
            ).next_to(fact, DOWN, buff=0.35)
            box = SurroundingRectangle(grid.cell(*index).square, color=focus, buff=0.03)
            self.play(Create(box), grid.highlight(*index), FadeIn(pick))
            self.say(how)
            if k == 3:
                self.mark_poster()
            self.play(FadeOut(box), FadeOut(pick))
            shown = VGroup(line_text, grid, arrows, fact)

        # 5. The rule behind the numbers.
        assert shown is not None
        rule = VGroup(
            words("rank k: k indices pick one number", 28),
            words("shape (n₀, n₁, …): the size of each dimension", 28),
            words("numel = n₀ × n₁ × …", 28, focus),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(FadeOut(shown))
        self.play(Write(rule), run_time=2)
        self.say(f"For C that is 2 × 3 × 4 = {n['size_product']} numbers, as numel said.")
        self.say("For a scalar the product has no factors, so numel is 1.")
        self.play(FadeOut(rule))

        # 6. Edge case: a size-0 dimension.
        empty_line = code(f"e = {EMPTY[0]}").to_edge(UP, buff=1.0)
        outline = DashedVMobject(
            Rectangle(width=5 * theme.cell_size, height=theme.cell_size, color=theme.stroke_color),
            num_dashes=30,
        )
        nothing = words("no elements", 22, theme.muted_text_color).move_to(outline)
        empty_fact = words(
            f"shape {n['empty_shape']}   ndim {n['empty_ndim']}   numel {n['empty_numel']}",
            color=focus,
        ).next_to(outline, DOWN, buff=0.55)
        self.play(FadeIn(empty_line))
        self.play(Create(outline), FadeIn(nothing))
        self.say("A dimension can have size 0. Then there is nothing to draw.")
        self.play(FadeIn(empty_fact))
        self.say(
            f"numel is {n['empty_numel']}, yet the shape still remembers the 5 and ndim is "
            f"{n['empty_ndim']}."
        )
        self.play(FadeOut(VGroup(empty_line, outline, nothing, empty_fact)))

        # 7. Rank 4 in practice: a batch of images.
        small = replace(theme, cell_size=0.4, max_cells=200)
        images = TensorGrid(IMAGES[1](), show_values=False, theme=small).move_to(DOWN * 0.1)
        img_line = code(f"x = {IMAGES[0]}").to_edge(UP, buff=1.0)
        names = VGroup()
        for b in range(n["images_shape"][0]):
            block = VGroup(*(c for c in images.cells if c.index[0] == b))
            names.add(words(f"image {b}", 20, theme.muted_text_color).next_to(block, DOWN, 0.25))
        dims = words(
            "dims (N, C, H, W): image, colour channel, row, column", 22, theme.text_color
        ).next_to(names, DOWN, buff=0.4)
        img_fact = words(
            f"shape {n['images_shape']}   ndim {n['images_ndim']}   numel {n['images_numel']}",
            color=focus,
        ).next_to(dims, DOWN, buff=0.3)
        self.play(FadeIn(img_line))
        self.play(FadeIn(images), FadeIn(names))
        self.say("Rank 4 is where deep learning lives. A batch of images is a rank-4 tensor.")
        self.play(FadeIn(dims), FadeIn(img_fact))
        self.say("Each block is one image: 3 colour channels, each a 4 × 4 grid of pixels.")
        self.say("This is a layout of four dimensions, not a picture of them.")
        real = code(f"# a real batch: {REAL_IMAGES[0]}", 22).next_to(img_line, DOWN, buff=0.25)
        real.set_color(theme.muted_text_color)
        self.play(FadeIn(real))
        self.say(f"A real batch often has shape {n['real_shape']}: {n['real_numel']} numbers.")
        self.say("nn.Conv2d, the image layer, expects exactly this (N, C, H, W) layout.")
        self.play(FadeOut(VGroup(img_line, real, images, names, dims, img_fact)))

        # 8. The word "tensor".
        note = VGroup(
            words("In physics, a tensor is a map that changes with the coordinates.", 26),
            words("In PyTorch, a tensor is this grid of numbers. Nothing more.", 26, focus),
        ).arrange(DOWN, buff=0.45)
        self.play(FadeIn(note[0]))
        self.say("If you learned tensors in physics, note the different meaning.")
        self.play(FadeIn(note[1]))
        self.say("Here rank means ndim: the number of indices, not a physics rank.")
        self.play(FadeOut(note))

        # 9. One dtype for every element.
        rows = VGroup()
        for (line, _), tensor, dtype in zip(DTYPE_STEPS, n["typed"], n["dtypes"], strict=True):
            grid = TensorGrid(tensor, theme=theme)
            tag = words(dtype, 24, theme.dtype_color(tensor.dtype))
            rows.add(VGroup(code(line, 22), grid, tag).arrange(RIGHT, buff=0.5))
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to(UP * 0.4)
        for row in rows:
            self.play(FadeIn(row, shift=RIGHT * 0.2))
        self.say(
            f"Every element shares one dtype. Python floats give {n['default_dtype']}, "
            f"ints give {n['dtypes'][1]}."
        )
        self.say("The cell colour shows the dtype: blue for float, green for int, purple for bool.")
        mixed = VGroup(
            code(MIXED[0], 22),
            TensorGrid(n["mixed"], theme=theme),
            words(n["mixed_dtype"], 24, theme.dtype_color(n["mixed"].dtype)),
        ).arrange(RIGHT, buff=0.5)
        mixed.next_to(rows, DOWN, buff=0.6).align_to(rows, LEFT)
        self.play(FadeIn(mixed, shift=RIGHT * 0.2))
        self.say(
            f"Mix an int and a float and PyTorch picks one dtype for both: {n['mixed_dtype']}."
        )
        self.play(FadeOut(rows), FadeOut(mixed))

        # 10. The whole thing in code.
        lines = VGroup(
            *(
                code(f"{name}.ndim, {name}.numel()  # {ndim}, {numel}", 24)
                for (name, _, _, _), ndim, numel in zip(STEPS, n["ndims"], n["numels"], strict=True)
            ),
            code(f"C.dtype   # {_dtype(n['tensors'][-1])}", 24),
            code(f"C.device  # {n['device']}", 24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        lines.move_to(UP * 0.4)
        self.play(FadeIn(lines, shift=DOWN * 0.2))
        self.say(
            f"Every element also lives on one device, here {n['device']}. "
            "Moving a tensor moves all of it."
        )
        self.say("A grid, its shape, one dtype, one device. Every later film builds on this.")
        self.wait(1)
