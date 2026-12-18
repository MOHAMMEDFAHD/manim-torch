"""L.02 Outer and Kronecker products.

Goal: the outer product of a column a and a row b is the table of every
product, (a bᵀ)ᵢⱼ = aᵢ bⱼ. Every row is a multiple of b and every column a
multiple of a, so the matrix has rank 1: it sends every vector onto the line
through a. The Kronecker product does the same one level up: each entry of A
becomes a scaled copy of the whole matrix B.

Misunderstanding it corrects: that a * b gives the outer product. For a of
length 3 and b of length 4, a * b is an error; the shapes have to be made to
meet first, a[:, None] * b, or you call torch.outer.

Steps: a column and a row at the edges of an empty grid; the cells fill row
by row, one product each; the rows as multiples of b, and rank 1; what the
matrix does to vectors in the plane; a * b and the three ways that work; a
matrix product as a sum of outer products; the weight gradient of a linear
layer, which is an outer product; rank-1 updates and LoRA; kron, where each
cell of A opens into a block; kron's shape, the mixed-product rule and its
size.

Design choices: a and b in blue, the cell being filled and its two factors
yellow, errors vermilion, the gradient orange.

Limits: the outer product of more than two vectors (einsum 'i,j,k->ijk') is
mentioned only; tensor networks belong to L.05.

Sources: PyTorch docs for ``torch.outer``, ``torch.kron``,
``torch.einsum`` and ``torch.linalg.matrix_rank``. Hu et al., "LoRA:
Low-Rank Adaptation of Large Language Models" (2021). Encyclopedia entry
L.02, https://deepmanim.org/concepts/l02.

Render it with:

    manim -qm gallery/l02_outer.py OuterFilm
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
    Dot,
    FadeIn,
    FadeOut,
    Line,
    SurroundingRectangle,
    Text,
    TransformFromCopy,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import CodeLines, TensorGrid, TextAxes, get_theme
from manim_torch.core.format import fmt

A_VEC = [1.0, 2.0, 3.0]
B_VEC = [2.0, 0.0, -1.0, 1.0]
PLANE_A = [1.0, 2.0]
PLANE_B = [1.0, -1.0]
PLANE_X = [[2.0, 0.0], [1.5, 0.5], [0.0, 1.0], [1.0, 1.0]]
M = [[1.0, 2.0], [3.0, 4.0]]
N = [[5.0, 6.0], [7.0, 8.0]]
X_IN = [1.0, 0.0, 2.0, -1.0]
TARGET = [1.0, 0.0, 1.0]
W0 = [[0.5, -1.0, 0.0, 1.0], [1.0, 0.0, 0.5, 0.0], [0.0, 1.0, -1.0, 0.5]]
KA = [[1.0, 2.0], [0.0, -1.0]]
KB = [[1.0, 1.0], [1.0, -1.0]]
LORA_D, LORA_R = 4096, 8


def vec(values: list[float]) -> str:
    """A short vector: [2, 0.5, -1]."""
    return "[" + ", ".join(f"{v:g}" for v in values) + "]"


def clean(t: torch.Tensor) -> torch.Tensor:
    """Drop -0 so it prints as 0."""
    return t + 0.0


def l02_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a, b = torch.tensor(A_VEC), torch.tensor(B_VEC)
    outer = torch.outer(a, b)
    try:
        a * b
        times = ""
    except RuntimeError as e:
        times = str(e)
    try:
        torch.outer(torch.ones(2, 2), b)
        two_d = ""
    except RuntimeError as e:
        two_d = str(e)

    pa, pb = torch.tensor(PLANE_A), torch.tensor(PLANE_B)
    plane = torch.outer(pa, pb)
    images = (torch.tensor(PLANE_X) @ plane.T).tolist()

    m, n = torch.tensor(M), torch.tensor(N)
    pieces = [torch.outer(m[:, k], n[k]) for k in range(2)]

    x, target = torch.tensor(X_IN, dtype=torch.float64), torch.tensor(TARGET, dtype=torch.float64)
    w = torch.tensor(W0, dtype=torch.float64, requires_grad=True)
    error = w @ x - target
    (0.5 * (error**2).sum()).backward()
    assert w.grad is not None
    by_hand = torch.outer(error.detach(), x)

    ka, kb = torch.tensor(KA), torch.tensor(KB)
    kron = torch.kron(ka, kb)
    c = torch.tensor([[2.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    d = torch.tensor([[0.0, 1.0], [3.0, 1.0]], dtype=torch.float64)
    mixed = torch.allclose(
        torch.kron(ka.double(), kb.double()) @ torch.kron(c, d),
        torch.kron(ka.double() @ c, kb.double() @ d),
    )
    return {
        "a": a.tolist(),
        "b": b.tolist(),
        "outer": clean(outer),
        "rank": int(torch.linalg.matrix_rank(outer)),
        "zero_rank": int(torch.linalg.matrix_rank(torch.outer(torch.zeros(3), b))),
        "two_rank": int(
            torch.linalg.matrix_rank(
                outer + torch.outer(torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 1, 0, 0]))
            )
        ),
        "times_error": times,
        "two_d_error": two_d,
        "broadcast_same": bool(torch.equal(a[:, None] * b, outer)),
        "einsum_same": bool(torch.equal(torch.einsum("i,j->ij", a, b), outer)),
        "plane": plane.tolist(),
        "plane_rank": int(torch.linalg.matrix_rank(plane)),
        "images": images,
        "b_dot_x": (torch.tensor(PLANE_X) @ pb).tolist(),
        "mn": (m @ n).tolist(),
        "pieces": [p.tolist() for p in pieces],
        "pieces_sum": (pieces[0] + pieces[1]).tolist(),
        "error": error.detach().tolist(),
        "grad": clean(w.grad).tolist(),
        "grad_is_outer": bool(torch.allclose(w.grad, by_hand)),
        "grad_rank": int(torch.linalg.matrix_rank(w.grad)),
        "full_numbers": LORA_D * LORA_D,
        "lora_numbers": 2 * LORA_D * LORA_R,
        "kron": clean(kron),
        "kron_shape": tuple(kron.shape),
        "kron_eye": torch.kron(torch.eye(2), torch.ones(2, 2)).tolist(),
        "kron_vec_same": bool(torch.equal(torch.kron(a, b), outer.flatten())),
        "mixed": mixed,
        "big_entries": (100 * 100) ** 2,
        "big_bytes": (100 * 100) ** 2 * 4,
    }


class OuterFilm(Film):
    """The L.02 film: every product of a column and a row."""

    film_id = "l02_outer"
    title = "L.02  Outer and Kronecker products"

    def construct(self) -> None:
        """Play the film."""
        self.n = l02_numbers()
        self.theme = get_theme()
        self.promise()
        self.fill()
        self.rank_one()
        self.plane()
        self.times()
        self.sum_of_outers()
        self.gradient()
        self.lora()
        self.kron()
        self.kron_rules()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def box(self, mob: Any, color: str | None = None, buff: float = 0.05) -> SurroundingRectangle:
        """A box around a mobject."""
        return SurroundingRectangle(mob, color=color or self.theme.highlight_color, buff=buff)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        t = self.theme
        lines = VGroup(
            self.words("Every number in a times every number in b.", 30),
            self.words("torch.outer(a, b)     torch.kron(A, B)", 26, t.highlight_color),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("The dot product multiplies matching parts and adds them into one number.")
        self.say(
            "The outer product does the opposite: it multiplies every pair and keeps them all."
        )
        self.say("It is the smallest matrix there is, and it shows up all over deep learning.")
        self.play(FadeOut(lines))

    # 1 and 2. Fill the grid.
    def fill(self) -> None:
        """Storyboard 1 and 2: a column and a row, and the cells fill."""
        n, t = self.n, self.theme
        grid = TensorGrid(n["outer"], theme=t).move_to(DOWN * 0.4 + RIGHT * 0.5)
        col = TensorGrid(torch.tensor(n["a"]).view(-1, 1), theme=t)
        row = TensorGrid(torch.tensor(n["b"]).view(1, -1), theme=t)
        col.next_to(grid, LEFT, buff=0.35)
        row.next_to(grid, UP, buff=0.35)
        for g in (col, row):
            for c in g.cells:
                c.label.set_color(t.forward_color)
        names = VGroup(
            self.mono("a", 24, t.forward_color).next_to(col, LEFT, buff=0.25),
            self.mono("b", 24, t.forward_color).next_to(row, LEFT, buff=0.25),
        )
        code = self.mono("torch.outer(a, b)", 22).to_edge(RIGHT, buff=0.6).shift(UP * 2.3)
        self.play(FadeIn(col), FadeIn(row), FadeIn(names))
        self.say(
            f"a has {len(n['a'])} numbers, standing as a column. "
            f"b has {len(n['b'])}, lying as a row."
        )
        self.play(*(FadeIn(c.square) for c in grid.cells), FadeIn(code))
        self.say(
            f"Between them, an empty grid: {len(n['a'])} rows by {len(n['b'])} columns, "
            "one cell for every pair."
        )
        marks = VGroup(
            self.box(col.cell(0, 0)), self.box(row.cell(0, 0)), self.box(grid.cell(0, 0))
        )
        self.play(Create(marks))
        for j in range(len(n["b"])):
            if j:
                target = VGroup(
                    self.box(col.cell(0, 0)), self.box(row.cell(0, j)), self.box(grid.cell(0, j))
                )
                self.play(marks.animate.become(target), run_time=0.5)
            pair = VGroup(col.cell(0, 0).label, row.cell(0, j).label)
            self.play(TransformFromCopy(pair, grid.cell(0, j).label), run_time=0.7)
            if j == 0:
                self.say(
                    f"Cell (0, 0) takes a[0] times b[0]: {n['a'][0]:g} times {n['b'][0]:g} "
                    f"is {n['outer'][0, 0]:g}."
                )
        self.say("Along the first row, a[0] stays and b walks across.")
        for i in range(1, len(n["a"])):
            cells = VGroup(*(grid.cell(i, j) for j in range(len(n["b"]))))
            target = VGroup(self.box(col.cell(i, 0)), self.box(row), self.box(cells))
            self.play(marks.animate.become(target), run_time=0.6)
            self.play(
                *(
                    TransformFromCopy(
                        VGroup(col.cell(i, 0).label, row.cell(0, j).label), grid.cell(i, j).label
                    )
                    for j in range(len(n["b"]))
                ),
                run_time=1.0,
            )
            if i == 1:
                self.say(
                    f"Row 1 uses a[1] = {n['a'][1]:g}. Look at cell (1, 2): "
                    f"{n['a'][1]:g} times {n['b'][2]:g} is {n['outer'][1, 2]:g}."
                )
        self.play(FadeOut(marks))
        self.say(
            f"Twelve products, no sums. The result has shape ({len(n['a'])}, {len(n['b'])}): "
            "length of a by length of b."
        )
        self.mark_poster()
        self.grid, self.col, self.row, self.names, self.code = grid, col, row, names, code

    # 3. Rank 1.
    def rank_one(self) -> None:
        """Storyboard 3: rows are multiples of b, columns multiples of a."""
        n, t = self.n, self.theme
        grid = self.grid
        tags = VGroup(
            *(
                self.mono(f"= {n['a'][i]:g} x b", 20, t.highlight_color).next_to(
                    VGroup(*(grid.cell(i, j) for j in range(4))), RIGHT, buff=0.3
                )
                for i in range(3)
            )
        )
        self.play(FadeIn(tags, lag_ratio=0.4), FadeOut(self.code))
        self.say("Now read the rows. Row 0 is b itself, row 1 is twice b, row 2 is three times b.")
        self.say("Read the columns, and each one is a times a single number from b.")
        rank = (
            VGroup(
                self.mono(f"torch.linalg.matrix_rank(...) = {n['rank']}", 20, t.highlight_color),
                self.mono(f"a with a zero vector:        {n['zero_rank']}", 20),
                self.mono(f"sum of two outer products:   {n['two_rank']}", 20),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.18)
            .to_edge(DOWN, buff=1.0)
        )
        self.play(
            FadeOut(tags),
            self.grid.animate.shift(UP * 0.4),
            self.col.animate.shift(UP * 0.4),
            self.row.animate.shift(UP * 0.4),
            self.names.animate.shift(UP * 0.4),
        )
        self.play(FadeIn(rank[0]))
        self.say(
            "Twelve numbers, but only one direction of rows. "
            f"PyTorch measures the rank: {n['rank']}."
        )
        self.play(FadeIn(rank[1:]))
        self.say(
            f"Edge cases: if a is all zeros, the rank drops to {n['zero_rank']}. "
            f"Add a second outer product and it can rise to {n['two_rank']}."
        )
        self.clear()

    def plane(self) -> None:
        """What a rank-1 matrix does: every vector lands on one line."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        axes = TextAxes(
            (-3, 3),
            (-3, 5),
            x_labels=[-2, -1, 1, 2],
            y_labels=[-2, 2, 4],
            x_length=4.6,
            y_length=5.2,
        ).move_to(LEFT * 3.2 + DOWN * 0.3)
        line = Line(
            axes.c2p(-1.5, -3), axes.c2p(2.5, 5), color=yellow, stroke_opacity=0.4, stroke_width=3
        )
        p = n["plane"]
        rows = CodeLines(
            f"a = {vec(PLANE_A)}, b = {vec(PLANE_B)}",
            f"P = torch.outer(a, b) = {[[int(v) for v in r] for r in p]}",
            "P @ x = a * (b . x)",
            colors={2: yellow},
            font_size=19,
        ).move_to(RIGHT * 3.0 + UP * 1.6)
        self.play(Create(axes), FadeIn(rows[:2]))
        self.say("What does a rank-1 matrix do? Take a 2 by 2 one, and move some vectors with it.")
        self.play(FadeIn(rows[2]))
        self.say("P x is a times the number b dot x. So every answer is a multiple of a.")
        self.play(Create(line))
        listing = VGroup()
        for k, (xv, yv) in enumerate(zip(PLANE_X, n["images"], strict=True)):
            dot = Dot(axes.c2p(*xv), color=blue, radius=0.08)
            end = Dot(axes.c2p(*yv), color=yellow, radius=0.08)
            arrow = Arrow(
                axes.c2p(*xv),
                axes.c2p(*yv),
                buff=0.1,
                color=yellow,
                stroke_width=3,
                max_tip_length_to_length_ratio=0.15,
            )
            self.play(FadeIn(dot), run_time=0.4)
            self.play(Create(arrow), FadeIn(end), run_time=0.8)
            listing.add(
                self.mono(
                    f"x = {vec(xv)}   b.x = {n['b_dot_x'][k]:g}   ->  {vec(yv)}",
                    16,
                )
            )
            if k == 0:
                self.say(
                    f"x = (2, 0): b dot x is {n['b_dot_x'][0]:g}, so it lands on "
                    f"{n['b_dot_x'][0]:g} times a, at (2, 4)."
                )
        listing.arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(rows, DOWN, buff=0.4)
        self.play(FadeIn(listing))
        self.say(
            "Every vector lands on the yellow line through a. The whole plane is squashed onto it."
        )
        self.say("(1, 1) has b dot x = 0, so it lands at the origin. A rank-1 matrix loses a lot.")
        self.clear()

    def times(self) -> None:
        """The misconception: a * b is not the outer product."""
        n, t = self.n, self.theme
        red, yellow = t.error_color, t.highlight_color
        rows = CodeLines(
            "a * b",
            "# RuntimeError: " + n["times_error"].split(" at ")[0],
            "#   at " + n["times_error"].split(" at ", 1)[1],
            "a[:, None] * b                  # broadcasting: (3, 1) times (4,)",
            "torch.einsum('i,j->ij', a, b)   # name every index",
            "torch.outer(a, b)               # says what it means",
            f"same result: {n['broadcast_same'] and n['einsum_same']}",
            "torch.outer(matrix, b)",
            f"# RuntimeError: {n['two_d_error']}",
            colors={0: red, 1: red, 2: red, 6: yellow, 8: red},
            font_size=18,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("A common belief: a times b, with the star, gives the outer product.")
        self.play(FadeIn(rows[1:3]))
        self.say(
            "It doesn't. The star multiplies matching positions, so a and b must have the same "
            "length. 3 and 4 don't match."
        )
        self.play(FadeIn(rows[3]))
        self.say(
            "Stand a up as a column first. Broadcasting then stretches both into a 3 by 4 grid."
        )
        self.play(FadeIn(rows[4:7]))
        self.say("einsum and torch.outer give the same table. outer is the clearest to read.")
        self.play(FadeIn(rows[7:]))
        self.say("Edge case: outer only takes vectors. Give it a matrix and it refuses.")
        self.clear()

    def sum_of_outers(self) -> None:
        """A matrix product is a sum of outer products."""
        n, t = self.n, self.theme
        mn = TensorGrid(torch.tensor(n["mn"]), theme=t)
        p0 = TensorGrid(torch.tensor(n["pieces"][0]), theme=t)
        p1 = TensorGrid(torch.tensor(n["pieces"][1]), theme=t)
        eq = VGroup(mn, self.words("=", 30), p0, self.words("+", 30), p1).arrange(RIGHT, buff=0.9)
        eq.move_to(DOWN * 0.3)
        labels = VGroup(
            self.mono("M @ N", 19).next_to(mn, DOWN, buff=0.25),
            self.mono("outer(M[:, 0], N[0])", 16).next_to(p0, DOWN, buff=0.25),
            self.mono("outer(M[:, 1], N[1])", 16).next_to(p1, DOWN, buff=0.25),
        )
        top = self.mono(
            f"M = {[[int(v) for v in r] for r in M]}    N = {[[int(v) for v in r] for r in N]}", 20
        ).move_to(UP * 2.3)
        self.play(FadeIn(top), FadeIn(mn), FadeIn(labels[0]))
        self.say("Outer products also build every matrix product. Here is M times N.")
        self.play(FadeIn(eq[1:]), FadeIn(labels[1:]))
        self.say("Take column 0 of M and row 0 of N: their outer product. Then column 1 and row 1.")
        cell = VGroup(self.box(mn.cell(0, 0)), self.box(p0.cell(0, 0)), self.box(p1.cell(0, 0)))
        self.play(Create(cell))
        self.say(
            f"Add them up. Top left: {n['pieces'][0][0][0]:g} + {n['pieces'][1][0][0]:g} = "
            f"{n['mn'][0][0]:g}, the same as row 0 of M dotted with column 0 of N."
        )
        self.say(
            "So a matrix product is a sum of rank-1 pieces, one per inner index. "
            "L.15 runs this backwards."
        )
        self.clear()

    def gradient(self) -> None:
        """Deep-learning use: a linear layer's weight gradient is an outer product."""
        n, t = self.n, self.theme
        orange = t.gradient_color
        rows = CodeLines(
            "y = W @ x                 # W is 3 x 4",
            "loss = 0.5 * ((y - target) ** 2).sum()",
            "loss.backward()",
            f"y - target = [{', '.join(fmt(v) for v in n['error'])}]",
            f"x          = {vec(X_IN)}",
            colors={3: orange, 4: t.forward_color},
            font_size=19,
        ).move_to(UP * 1.9)
        grad = TensorGrid(torch.tensor(n["grad"]), theme=t).move_to(DOWN * 1.0 + LEFT * 1.6)
        for c in grad.cells:
            c.label.set_color(orange)
        name = self.mono("W.grad", 20, orange).next_to(grad, LEFT, buff=0.3)
        check = (
            VGroup(
                self.mono(f"= outer(y - target, x): {n['grad_is_outer']}", 19, t.highlight_color),
                self.mono(f"rank {n['grad_rank']}", 19),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            .next_to(grad, RIGHT, buff=0.5)
        )
        self.play(FadeIn(rows[:3]))
        self.say(
            "In deep learning: a linear layer, y = W x, with a squared-error loss, for one example."
        )
        self.play(FadeIn(rows[3:]))
        self.say("Backward needs the error at the output, y minus target, and the input x.")
        self.play(FadeIn(grad), FadeIn(name))
        self.say(
            "Here is W.grad from autograd. Look at its rows: each one is x, scaled by one error."
        )
        self.play(FadeIn(check))
        self.say(
            "It is exactly the outer product of the error and the input. For one example, "
            "the weight gradient always has rank 1."
        )
        self.say(
            "A batch adds one such outer product per example. "
            "That is the gradient of every dense layer."
        )
        self.clear()

    def lora(self) -> None:
        """Rank-1 updates and LoRA."""
        n, t = self.n, self.theme
        rows = (
            VGroup(
                self.mono(
                    f"full update of a {LORA_D} x {LORA_D} weight:  {n['full_numbers']:,} numbers",
                    20,
                ),
                self.mono(f"W + u vᵀ, one outer product:        {2 * LORA_D:,} numbers", 20),
                self.mono(
                    f"LoRA, rank {LORA_R}: W + B A          {n['lora_numbers']:,} numbers",
                    20,
                    t.highlight_color,
                ),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            .move_to(UP * 0.4)
        )
        self.play(FadeIn(rows[0]))
        self.say(
            f"That rank-1 shape saves memory. Changing every weight of a {LORA_D} by {LORA_D} "
            "layer takes almost 17 million numbers."
        )
        self.play(FadeIn(rows[1]))
        self.say(f"An outer product u vᵀ changes all of them with just {2 * LORA_D:,} numbers.")
        self.play(FadeIn(rows[2]))
        self.say(
            f"LoRA fine-tunes large models this way: a sum of {LORA_R} outer products, "
            f"{n['lora_numbers']:,} numbers, about 0.4 percent."
        )
        self.clear()

    # 4. Kronecker.
    def kron(self) -> None:
        """Storyboard 4: each cell of A opens into a copy of B."""
        n, t = self.n, self.theme
        ga = TensorGrid(torch.tensor(KA), theme=t)
        gb = TensorGrid(torch.tensor(KB), theme=t)
        gk = TensorGrid(n["kron"], theme=t)
        VGroup(ga, gb).arrange(DOWN, buff=0.8).move_to(LEFT * 4.3 + DOWN * 0.3)
        gk.move_to(RIGHT * 1.6 + DOWN * 0.3)
        names = VGroup(
            self.mono("A", 22).next_to(ga, LEFT, buff=0.3),
            self.mono("B", 22).next_to(gb, LEFT, buff=0.3),
            self.mono("torch.kron(A, B)", 20).next_to(gk, UP, buff=0.3),
        )
        self.play(FadeIn(ga), FadeIn(gb), FadeIn(names[:2]))
        self.say("Now one level up: the Kronecker product of two matrices, A and B.")
        self.play(*(FadeIn(c.square) for c in gk.cells), FadeIn(names[2]))
        self.say(
            "Instead of numbers times numbers, it multiplies each number of A by the whole of B."
        )
        colors = [t.highlight_color, t.forward_color, t.gradient_color, t.error_color]
        for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            block = VGroup(*(gk.cell(2 * i + p, 2 * j + q) for p in range(2) for q in range(2)))
            frame = SurroundingRectangle(block, color=colors[k], buff=0.04, stroke_width=4)
            src = self.box(ga.cell(i, j), colors[k])
            self.play(Create(src), TransformFromCopy(src, frame), run_time=0.8)
            self.play(
                *(
                    TransformFromCopy(
                        VGroup(ga.cell(i, j).label, gb.cell(p, q).label),
                        gk.cell(2 * i + p, 2 * j + q).label,
                    )
                    for p in range(2)
                    for q in range(2)
                ),
                run_time=0.9,
            )
            if k == 0:
                self.say(f"A[0, 0] = {KA[0][0]:g} opens into a block: {KA[0][0]:g} times B.")
            elif k == 1:
                self.say(f"A[0, 1] = {KA[0][1]:g}: the next block is twice B.")
            elif k == 2:
                self.say("A[1, 0] = 0: a block of zeros.")
        self.say(f"And A[1, 1] = {KA[1][1]:g}: B with its signs flipped. Four cells, four blocks.")
        self.clear()

    def kron_rules(self) -> None:
        """Kron's shape, block diagonals, the mixed-product rule and size."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f"torch.kron(A, B).shape   # (2*2, 2*2) = {n['kron_shape']}",
            "torch.kron(torch.eye(2), torch.ones(2, 2))",
            f"# {[[int(v) for v in r] for r in n['kron_eye']]}",
            f"torch.kron(a, b) == torch.outer(a, b).flatten()   # {n['kron_vec_same']}",
            f"kron(A, B) @ kron(C, D) == kron(A @ C, B @ D)    # {n['mixed']}",
            f"kron of two 100 x 100 matrices: {n['big_entries']:,} numbers, "
            f"{n['big_bytes'] // 10**6} MB",
            colors={
                2: t.forward_color,
                3: t.highlight_color,
                4: t.highlight_color,
                5: t.error_color,
            },
            font_size=17,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("The shape multiplies: an m by n with a p by q gives mp by nq.")
        self.play(FadeIn(rows[1:3]))
        self.say(
            "The identity with a block of ones gives a block diagonal: "
            "copies of B along the diagonal."
        )
        self.play(FadeIn(rows[3]))
        self.say("For two vectors, kron is the outer product laid out in one line.")
        self.play(FadeIn(rows[4]))
        self.say(
            "And kron keeps products apart: multiply two Kronecker products and the A side and "
            "B side multiply on their own. Checked in float64."
        )
        self.play(FadeIn(rows[5]))
        self.say(
            f"Edge case: sizes explode. Two 100 by 100 matrices give {n['big_entries']:,} numbers, "
            f"{n['big_bytes'] // 10**6} megabytes. Often you never build it."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("outer(a, b)[i, j] = a[i] * b[j]: shape (len a, len b)", 25),
            self.words("every row a multiple of b: rank 1, everything lands on a's line", 25),
            self.words("a * b is not it: use outer, einsum, or a[:, None] * b", 25),
            self.words("A @ B is a sum of outer products; a weight gradient is one", 25),
            self.words(
                "kron(A, B): each a_ij becomes the block a_ij * B",
                25,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Every pair, multiplied and kept: the outer product.")
        self.wait(1)
