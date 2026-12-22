"""T.03 Shape, rank and number of elements.

Goal: ``shape`` lists the size of each dimension, ``ndim`` counts the
dimensions and ``numel`` multiplies the sizes. The same numbers can sit in
many shapes, and the shape decides how a tensor behaves.

Misunderstanding it corrects: that (3,), (1, 3) and (3, 1) are the same
tensor. They hold the same three numbers, but adding a (1, 3) to a (3, 1)
gives nine numbers, and PyTorch raises no error.

Steps: count the cells of a (2, 3, 4) tensor one dimension at a time;
``torch.Size`` and negative dims; the same 24 numbers in other shapes, with
``-1`` working out a size; a reshape PyTorch refuses, and two -1s; size-1
dimensions and the shape bug they hide; squeeze, unsqueeze and flatten;
a dimension shrinking to 0, and a 0-dim scalar whose numel is 1; counting
a layer's parameters and their bytes; a batch of images flattened for a
linear layer, and a conv layer's parameters counted by hand.

Sources: PyTorch docs for ``Tensor.shape``, ``Tensor.size``, ``Tensor.dim``,
``Tensor.numel``, ``Tensor.reshape``, ``Tensor.unsqueeze``,
``Tensor.squeeze``, ``Tensor.flatten``, ``Tensor.element_size``,
broadcasting semantics, ``nn.Linear`` and ``nn.Conv2d``. Encyclopedia entry
T.03, https://deepmanim.org/concepts/t03.

Render it with:

    manim -qm gallery/t03_shape.py ShapeFilm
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
    FadeIn,
    FadeOut,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import TensorGrid, get_theme

SHAPE = (2, 3, 4)
# The same 24 numbers in other shapes. -1 asks PyTorch to work out that size.
RESHAPES = ((4, 6), (24,), (-1, 6))
BAD_SHAPE = (5, 5)
LAYER = (784, 256)  # nn.Linear(in_features, out_features)
BATCH = (64, 3, 32, 32)  # images: batch, channels, height, width
CONV = (3, 16, 3)  # nn.Conv2d(in_channels, out_channels, kernel_size)
ONES = (1, 3, 1, 4)


def _size(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "") + ")"


def t03_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.arange(24).reshape(*SHAPE)
    counts = [math.prod(x.shape[k:]) for k in range(x.ndim - 1, -1, -1)]

    reshaped = [x.reshape(*shape) for shape in RESHAPES]
    try:
        x.reshape(*BAD_SHAPE)
    except RuntimeError as error:
        refusal = str(error)
    else:  # pragma: no cover - PyTorch always refuses this one
        raise AssertionError("PyTorch accepted an impossible reshape")

    a = torch.tensor([1.0, 2.0, 3.0])
    row, col = a.unsqueeze(0), a.unsqueeze(1)
    added = row + col

    try:
        x.reshape(-1, -1)
        two_inferred = ""
    except RuntimeError as error:
        two_inferred = str(error)
    scalar = torch.tensor(5.0)
    try:
        len(scalar)
        no_len = ""
    except TypeError as error:
        no_len = str(error)
    ones = torch.zeros(*ONES)
    batch = torch.zeros(*BATCH)
    conv = torch.nn.Conv2d(*CONV)
    b_, c_, h_, w_ = batch.shape
    empty = x[:, :, :0]
    layer = torch.nn.Linear(*LAYER)
    params = {name: tuple(p.shape) for name, p in layer.named_parameters()}
    param_counts = {name: p.numel() for name, p in layer.named_parameters()}
    total = sum(p.numel() for p in layer.parameters())
    bytes_each = layer.weight.element_size()
    return {
        "x": x,
        "shape": tuple(x.shape),
        "ndim": x.ndim,
        "numel": x.numel(),
        "counts": counts,
        "size1": x.size(1),
        "size_last": x.size(-1),
        "reshaped": reshaped,
        "reshaped_shapes": [tuple(t.shape) for t in reshaped],
        "inferred": reshaped[-1].shape[0],
        "refusal": refusal,
        "a": a,
        "vectors": [a, row, col],
        "vector_shapes": [tuple(t.shape) for t in (a, row, col)],
        "vector_ndims": [t.ndim for t in (a, row, col)],
        "added": added,
        "added_shape": tuple(added.shape),
        "added_numel": added.numel(),
        "empty_shape": tuple(empty.shape),
        "empty_numel": empty.numel(),
        "two_inferred": two_inferred,
        "scalar_shape": tuple(scalar.shape),
        "scalar_ndim": scalar.ndim,
        "scalar_numel": scalar.numel(),
        "scalar_item": scalar.item(),
        "no_len": no_len,
        "len_x": len(x),
        "squeezed": tuple(ones.squeeze().shape),
        "squeeze0": tuple(ones.squeeze(0).shape),
        "squeeze1": tuple(ones.squeeze(1).shape),
        "unsqueeze_last": tuple(ones.unsqueeze(-1).shape),
        "flat": tuple(x.flatten().shape),
        "flat1": tuple(x.flatten(1).shape),
        "batch_flat": tuple(batch.flatten(1).shape),
        "batch_numel": batch.numel(),
        "batch_bytes": batch.numel() * batch.element_size(),
        "unpacked": (b_, c_, h_, w_),
        "tail_ok": batch.shape[1:] == (3, 32, 32),
        "tail": tuple(batch.shape[1:]),
        "conv_weight": tuple(conv.weight.shape),
        "conv_weight_numel": conv.weight.numel(),
        "conv_bias_numel": conv.bias.numel() if conv.bias is not None else 0,
        "params": params,
        "param_counts": param_counts,
        "total": total,
        "bytes_each": bytes_each,
        "total_bytes": total * bytes_each,
    }


class ShapeFilm(Film):
    """The T.03 film: count, reshape and break a tensor's shape."""

    film_id = "t03_shape"
    title = "T.03  Shape, rank and number of elements"

    def construct(self) -> None:
        """Play the film."""
        n = t03_numbers()
        theme = replace(get_theme(), cell_size=0.5, font_size=19, label_size=20)
        focus = theme.highlight_color
        x = n["x"]

        def code(text: str, size: float = 24) -> Text:
            return Text(text, font="Monospace", font_size=size, color=theme.text_color)

        def words(text: str, size: float = 24, color: str | None = None) -> Text:
            return Text(text, font=theme.font, font_size=size, color=color or theme.text_color)

        def facts(shape: tuple[int, ...], ndim: int, numel: int) -> Text:
            return words(f"shape {_size(shape)}   ndim {ndim}   numel {numel}", 24, focus)

        # 0. The promise.
        promise = VGroup(
            words("Three numbers describe a tensor's size.", 32),
            words("shape lists the sizes, ndim counts them, numel multiplies them.", 26, focus),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(promise))
        self.say("This film counts them by hand, then shows why the shape matters.")
        self.say("Most tensor bugs are shape bugs. Reading a shape well saves hours.")
        self.play(FadeOut(promise))

        # 1. Count the cells one dimension at a time.
        line = code("x = torch.arange(24).reshape(2, 3, 4)").to_edge(UP, buff=1.0)
        grid = TensorGrid(x, theme=theme, layers="side_by_side").move_to(UP * 0.4)
        arrows = grid.axis_arrows()
        self.play(FadeIn(line))
        self.play(FadeIn(grid), FadeIn(arrows))
        self.say("Two layers, each 3 rows of 4. How many numbers is that?")

        sweeps = (
            (VGroup(*(grid.cell(0, 0, j).square for j in range(4))), "4", "One row: 4 numbers."),
            (
                VGroup(*(grid.cell(0, i, j).square for i in range(3) for j in range(4))),
                f"3 × 4 = {n['counts'][1]}",
                f"Three rows make one layer: 3 × 4 = {n['counts'][1]}.",
            ),
            (
                grid.cells,
                f"2 × 3 × 4 = {n['counts'][2]}",
                f"Two layers: 2 × 3 × 4 = {n['counts'][2]}. That product is numel.",
            ),
        )
        box = None
        tally = None
        for cells, product, said in sweeps:
            new_box = SurroundingRectangle(cells, color=focus, buff=0.06)
            new_tally = words(product, 30, focus).next_to(VGroup(grid, arrows), DOWN, buff=0.45)
            if box is None:
                self.play(Create(new_box), FadeIn(new_tally))
            else:
                self.play(
                    ReplacementTransform(box, new_box), ReplacementTransform(tally, new_tally)
                )
            box, tally = new_box, new_tally
            self.say(said)
        assert box is not None and tally is not None
        fact = facts(n["shape"], n["ndim"], n["numel"]).move_to(tally)
        self.play(FadeOut(box), ReplacementTransform(tally, fact))
        self.say(
            f"PyTorch agrees: shape {_size(n['shape'])}, ndim {n['ndim']}, numel {n['numel']}."
        )
        self.mark_poster()

        # 2. torch.Size and negative dims.
        sizes = VGroup(
            code(f"x.shape     # torch.Size({list(n['shape'])})", 22),
            code(f"x.size(1)   # {n['size1']}", 22),
            code(f"x.size(-1)  # {n['size_last']}", 22),
            code(f"len(x.shape) == x.ndim  # {len(n['shape']) == n['ndim']}", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        left = VGroup(grid, fact)
        self.play(FadeOut(arrows), left.animate.scale(0.9).move_to(LEFT * 3.4 + UP * 0.3))
        sizes.next_to(left, RIGHT, buff=0.7)
        self.play(FadeIn(sizes, shift=DOWN * 0.1))
        self.say("x.shape is a torch.Size, a tuple of sizes. size(k) reads one of them.")
        self.say("Negative dims count from the end: size(-1) is the last dimension, 4.")
        self.say("The number of sizes in the shape is ndim. Here, 3: also called the rank.")
        self.play(FadeOut(VGroup(sizes, fact)), grid.animate.move_to(UP * 0.3))

        # 3. The same 24 numbers in other shapes.
        flat = replace(theme, cell_size=0.42)
        shown = grid
        label = line
        texts = (
            "reshape keeps the numbers and their order. Only the shape changes.",
            "Shape (24,): one dimension. numel stays 24, ndim drops to 1.",
            f"-1 asks PyTorch to work it out: 24 ÷ 6 = {n['inferred']} rows.",
        )
        badge = None
        for shape, tensor, said in zip(RESHAPES, n["reshaped"], texts, strict=True):
            new = TensorGrid(tensor, theme=flat).move_to(UP * 0.3)
            new_label = code(f"x.reshape{_size(shape)}").to_edge(UP, buff=1.0)
            new_badge = facts(tuple(tensor.shape), tensor.ndim, tensor.numel()).next_to(
                new, DOWN, buff=0.5
            )
            self.play(
                ReplacementTransform(shown, new),
                ReplacementTransform(label, new_label),
                *([ReplacementTransform(badge, new_badge)] if badge else [FadeIn(new_badge)]),
                run_time=1.5,
            )
            shown, label, badge = new, new_label, new_badge
            self.say(said)

        # 4. A reshape PyTorch refuses.
        bad = code(f"x.reshape{_size(BAD_SHAPE)}").to_edge(UP, buff=1.0)
        refusal = VGroup(
            words("RuntimeError:", 24, theme.error_color),
            words(n["refusal"], 24, theme.error_color),
        ).arrange(DOWN, buff=0.15)
        refusal.next_to(badge, DOWN, buff=0.4)
        self.play(ReplacementTransform(label, bad))
        self.play(FadeIn(refusal))
        self.say("5 × 5 is 25, not 24. A reshape can never add or drop a number.")
        twice = words(f"x.reshape(-1, -1): {n['two_inferred']}", 22, theme.error_color)
        twice.next_to(refusal, DOWN, buff=0.35)
        self.play(FadeIn(twice))
        self.say("And only one size can be -1. With two, 24 could split many ways.")
        refusal.add(twice)
        self.play(FadeOut(VGroup(shown, bad, badge, refusal)))

        # 5. Size-1 dimensions: same numbers, different tensors.
        names = ("a", "a.unsqueeze(0)", "a.unsqueeze(1)")
        cols = VGroup()
        for name, tensor, shape, ndim in zip(
            names, n["vectors"], n["vector_shapes"], n["vector_ndims"], strict=True
        ):
            cols.add(
                VGroup(
                    code(name, 22),
                    TensorGrid(tensor, theme=theme),
                    words(f"shape {_size(shape)}   ndim {ndim}", 22, focus),
                ).arrange(DOWN, buff=0.35)
            )
        cols.arrange(RIGHT, buff=1.0, aligned_edge=UP).move_to(UP * 0.6)
        intro = code("a = torch.tensor([1., 2., 3.])").to_edge(UP, buff=1.0)
        self.play(FadeIn(intro))
        for col in cols:
            self.play(FadeIn(col, shift=UP * 0.1))
        self.say("Three tensors, the same three numbers. A size-1 dim still counts in ndim.")
        self.say("A row (1, 3) and a column (3, 1) are different shapes.")
        self.say("Same numel, 3. Different ndim, and different behaviour.")

        # The bug: add the row and the column.
        added = TensorGrid(n["added"], theme=theme)
        added_line = code("a.unsqueeze(0) + a.unsqueeze(1)", 22)
        added_fact = words(
            f"shape {_size(n['added_shape'])}   numel {n['added_numel']}", 22, theme.error_color
        )
        equals = words("=", 28)
        VGroup(added_line, equals, added, added_fact).arrange(RIGHT, buff=0.4).move_to(DOWN * 1.7)
        self.play(cols.animate.shift(UP * 0.6), FadeOut(intro))
        self.play(FadeIn(added_line), FadeIn(equals), FadeIn(added))
        self.play(FadeIn(added_fact))
        self.say(
            f"Add them and you get {n['added_numel']} numbers, not 3. PyTorch raises no error."
        )
        self.say("Broadcasting stretched both. Check shapes when a result looks too big.")
        self.play(FadeOut(VGroup(cols, added, added_line, equals, added_fact)))

        # Squeeze, unsqueeze and flatten.
        moves = VGroup(
            code(f"y = torch.zeros{_size(ONES)}", 22),
            code(f"y.squeeze()       # {_size(n['squeezed'])}   every size-1 dim gone", 22),
            code(f"y.squeeze(0)      # {_size(n['squeeze0'])}", 22),
            code(f"y.squeeze(1)      # {_size(n['squeeze1'])}   size 3: nothing happens", 22),
            code(f"y.unsqueeze(-1)   # {_size(n['unsqueeze_last'])}", 22),
            code(f"x.flatten()       # {_size(n['flat'])}", 22),
            code(f"x.flatten(1)      # {_size(n['flat1'])}   keeps dim 0", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        moves.move_to(UP * 0.4)
        moves[3].set_color(theme.error_color)
        moves[6].set_color(focus)
        self.play(FadeIn(moves[:3]))
        self.say("squeeze removes size-1 dims. unsqueeze adds one where you ask.")
        self.say("Neither touches a number: numel stays 12 the whole time.")
        self.play(FadeIn(moves[3:5]))
        self.say("Edge case: squeeze(1) on a dim of size 3 does nothing, silently. No error.")
        self.play(FadeIn(moves[5:]))
        self.say("flatten joins dims into one. flatten(1) keeps the first dim and joins the rest.")
        self.play(FadeOut(moves))

        # 6. A dimension shrinks to 0.
        line0 = code("x[:, :, :0]").to_edge(UP, buff=1.0)
        grid0 = TensorGrid(x, theme=theme, layers="side_by_side").move_to(UP * 0.4)
        before = facts(n["shape"], n["ndim"], n["numel"]).next_to(grid0, DOWN, buff=0.6)
        self.play(FadeIn(line0), FadeIn(grid0), FadeIn(before))
        self.say("Keep no columns at all: the last dim becomes 0.")
        after = facts(n["empty_shape"], n["ndim"], n["empty_numel"]).move_to(before)
        self.play(
            grid0.animate.stretch(0.02, dim=0).set_opacity(0),
            ReplacementTransform(before, after),
            run_time=2,
        )
        self.say(
            f"numel is {n['empty_numel']}: one zero in the product empties the tensor. "
            "The shape keeps the other sizes."
        )
        self.play(FadeOut(VGroup(line0, grid0, after)))

        # A 0-dim tensor: the opposite case.
        zero = VGroup(
            code("s = torch.tensor(5.)", 22),
            code(f"s.shape   # torch.Size({list(n['scalar_shape'])})", 22),
            code(f"s.ndim    # {n['scalar_ndim']}", 22),
            code(f"s.numel() # {n['scalar_numel']}", 22),
            code(f"s.item()  # {n['scalar_item']}", 22),
            code(f"len(x)    # {n['len_x']}, the size of dim 0", 22),
            code(f"len(s)    # TypeError: {n['no_len']}", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        zero.move_to(UP * 0.4)
        zero[3].set_color(focus)
        zero[6].set_color(theme.error_color)
        self.play(FadeIn(zero[:3]))
        self.say("The opposite case: a 0-dim tensor. Its shape is empty, ().")
        self.play(FadeIn(zero[3:5]))
        self.say(f"Yet numel is {n['scalar_numel']}, not 0. A product of no sizes at all is 1.")
        self.say("So a shape of () holds one number. A 0 in the shape holds none.")
        self.play(FadeIn(zero[5:]))
        self.say("len gives the size of dim 0. A 0-dim tensor has no dim 0, so len fails.")
        self.play(FadeOut(zero))

        # 7. Deep learning: counting parameters.
        model = code(f"layer = nn.Linear({LAYER[0]}, {LAYER[1]})").to_edge(UP, buff=1.0)
        w_shape = n["params"]["weight"]
        rows = VGroup(
            code(f"layer.weight.shape  # {_size(w_shape)}", 22),
            code(f"layer.weight.numel()  # {n['param_counts']['weight']}", 22),
            code(f"layer.bias.numel()    # {n['param_counts']['bias']}", 22),
            code(f"sum(p.numel() for p in layer.parameters())  # {n['total']}", 22),
            code(f"layer.weight.element_size()  # {n['bytes_each']} bytes", 22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        rows.next_to(model, DOWN, buff=0.6)
        self.play(FadeIn(model))
        self.play(FadeIn(rows[0]))
        self.say(
            f"A layer from {LAYER[0]} inputs to {LAYER[1]} outputs keeps a weight of shape "
            f"{_size(w_shape)}."
        )
        self.play(FadeIn(rows[1]), FadeIn(rows[2]))
        self.say(
            f"{w_shape[0]} × {w_shape[1]} = {n['param_counts']['weight']} weights, "
            f"plus {n['param_counts']['bias']} biases."
        )
        self.play(FadeIn(rows[3]))
        self.say(f"Summing numel over the parameters gives the model size: {n['total']}.")
        self.play(FadeIn(rows[4]))
        self.say(
            f"Each float32 takes {n['bytes_each']} bytes, so this layer holds "
            f"{n['total_bytes']} bytes."
        )
        self.play(FadeOut(VGroup(model, rows)))

        # Deep learning: images, flattened, and a conv layer counted by hand.
        w = n["conv_weight"]
        imgs = VGroup(
            code(f"images.shape        # {_size(BATCH)}   batch, channels, height, width", 20),
            code(f"images.numel()      # {n['batch_numel']}", 20),
            code(f"B, C, H, W = images.shape     # {n['unpacked']}", 20),
            code(f"images.shape[1:] == (3, 32, 32)   # {n['tail_ok']}", 20),
            code(f"images.flatten(1)   # {_size(n['batch_flat'])}   3 × 32 × 32 = 3072", 20),
            code(f"conv = nn.Conv2d({CONV[0]}, {CONV[1]}, kernel_size={CONV[2]})", 20),
            code(f"conv.weight.shape   # {_size(w)}", 20),
            code(
                f"16 × 3 × 3 × 3 = {n['conv_weight_numel']} weights + "
                f"{n['conv_bias_numel']} biases = "
                f"{n['conv_weight_numel'] + n['conv_bias_numel']}",
                20,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28)
        imgs.move_to(UP * 0.4)
        imgs[4].set_color(focus)
        imgs[7].set_color(focus)
        self.play(FadeIn(imgs[:2]))
        self.say("A batch of 64 colour images, 32 by 32 pixels, is a 4-dim tensor.")
        self.say(f"numel: 64 × 3 × 32 × 32 = {n['batch_numel']} numbers.")
        self.say(f"In float32 that is {n['batch_bytes']} bytes, about 768 KB, for one batch.")
        self.play(FadeIn(imgs[2:4]))
        self.say("A shape is a tuple, so you can unpack it into names, and slice it.")
        self.say("Checking shape[1:] at the start of a model catches a wrong input early.")
        self.play(FadeIn(imgs[4]))
        self.say("A linear layer wants one row per image. flatten(1) keeps the batch of 64.")
        self.play(FadeIn(imgs[5:7]))
        self.say("A conv layer keeps one small 3 × 3 filter per input and output channel.")
        self.play(FadeIn(imgs[7]))
        self.say(
            f"Count by hand: 16 × 3 × 3 × 3 = {n['conv_weight_numel']}, plus 16 biases: "
            f"{n['conv_weight_numel'] + n['conv_bias_numel']}. Far fewer than the linear layer."
        )
        self.play(FadeOut(imgs))

        # 8. The summary.
        summary = VGroup(
            words("shape: the size of each dimension", 28),
            words("ndim: how many dimensions, size-1 ones included", 28),
            words("numel: the product of the sizes; shape () holds one number", 28, focus),
            words("reshape keeps numel; the shape decides the behaviour", 28),
            words("squeeze, unsqueeze and flatten move sizes, never numbers", 28),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(summary), run_time=2.5)
        self.say("Read the shape first. Most tensor bugs are shape bugs.")
        self.wait(1)
