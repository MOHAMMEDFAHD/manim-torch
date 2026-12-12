"""L.05 Einsum and tensor contraction.

Goal: read any einsum string. Each letter is an index, drawn as a leg on its
tensor. A letter that appears after the arrow survives; every other letter
is summed away. With three or more tensors, the order in which they are
paired can change the cost a hundredfold, and without opt_einsum PyTorch
simply goes left to right.

Misunderstanding it corrects: that a letter shared by two tensors is always
summed. In "bhqd,bhkd->bhqk" the letters b and h are shared too, but they
appear after the arrow, so they are kept: they are batch indices. Only d,
which is missing from the output, is summed.

Steps: matmul as two nodes joined by one leg, with real values and one entry
worked out; the trace as a leg that loops back, with other one-line cases;
attention scores, where d contracts and b, h pass through; a chain of three
matrices contracted in two orders, with FLOPs counted by PyTorch; the code,
including the error for a letter with two different sizes.

Design choices: tensors are nodes and indices are legs, as in tensor-network
diagrams, so "summed" means "the leg disappears". Kept letters are blue, the
summed letter yellow, in the string, the diagram and the formula. FLOPs come
from torch.utils.flop_counter, which counts a multiply-add as 2.

Limits: a node shows which indices a tensor has, not its values or layout.

Sources: PyTorch docs for ``torch.einsum``, ``torch.tensordot``,
``torch.backends.opt_einsum`` and ``torch.utils.flop_counter``. Encyclopedia
entry L.05.

Render it with:

    manim -qm gallery/l05_einsum.py EinsumFilm
"""

from __future__ import annotations

import textwrap
from typing import Any

import numpy as np
import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arc,
    Circle,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Line,
    Text,
    Transform,
    VGroup,
    Write,
)
from torch.utils.flop_counter import FlopCounterMode

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

SEED = 0
ATTENTION = (2, 4, 16, 64)  # batch, heads, tokens, head size
CHAIN = (10, 1000, 10, 1000)  # sizes of i, j, k, l


def flops(fn: Any) -> tuple[int, torch.Tensor]:
    """Run fn and return the FLOPs PyTorch counted, and its result."""
    with FlopCounterMode(display=False) as counter:
        out = fn()
    return int(counter.get_total_flops()), out


def l05_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.arange(1.0, 7.0).reshape(2, 3)
    b = torch.arange(1.0, 7.0).reshape(3, 2)
    c = torch.einsum("ij,jk->ik", a, b)
    m = torch.arange(1.0, 10.0).reshape(3, 3)
    x, y = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0, 5.0])

    g = torch.Generator().manual_seed(SEED)
    q, k = torch.randn(*ATTENTION, generator=g), torch.randn(*ATTENTION, generator=g)
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k)

    i, j, kk, ll = CHAIN
    p, r, s = (
        torch.randn(i, j, generator=g),
        torch.randn(j, kk, generator=g),
        torch.randn(kk, ll, generator=g),
    )
    first_j = flops(lambda: p @ r)[0]
    then_k = flops(lambda: (p @ r) @ s)[0] - first_j
    first_k = flops(lambda: r @ s)[0]
    then_j = flops(lambda: p @ (r @ s))[0] - first_k
    # Without opt_einsum, einsum pairs left to right. Turn it off so the film
    # shows the same thing whether or not the package is installed.
    with torch.backends.opt_einsum.flags(enabled=False):
        left_to_right, out_ltr = flops(lambda: torch.einsum("ij,jk,kl->il", p, r, s))
        reversed_order, out_rev = flops(lambda: torch.einsum("kl,jk,ij->il", s, r, p))

    try:
        torch.einsum("ij,jk->ik", a, torch.ones(2, 2))
        size_error = ""
    except RuntimeError as e:
        size_error = str(e)
    return {
        "a": a,
        "b": b,
        "c": c,
        "entry": [(a[0, n].item(), b[n, 1].item()) for n in range(3)],
        "matmul_same": bool(torch.equal(c, a @ b)),
        "m": m,
        "trace": torch.einsum("ii->", m).item(),
        "diag": torch.einsum("ii->i", m).tolist(),
        "transpose_same": bool(torch.equal(torch.einsum("ij->ji", a), a.T)),
        "dot": torch.einsum("i,i->", y, y).item(),
        "outer": torch.einsum("i,j->ij", x, y),
        "tensordot_same": bool(torch.equal(torch.tensordot(a, b, dims=([1], [0])), c)),
        "scores_shape": tuple(scores.shape),
        "scores_same": bool(torch.allclose(scores, q @ k.transpose(-1, -2), atol=1e-5)),
        "order_j_first": (first_j, then_k),
        "order_k_first": (first_k, then_j),
        "einsum_left_to_right": left_to_right,
        "einsum_reversed": reversed_order,
        "orders_agree": bool(torch.allclose(out_ltr, out_rev, rtol=1e-4, atol=1e-3)),
        "size_error": size_error,
    }


def count(n: int) -> str:
    """An integer with thousands separators: 40,000,000."""
    return f"{n:,}"


class EinsumFilm(Film):
    """The L.05 film: indices as legs, and the legs that get summed away."""

    film_id = "l05_einsum"
    title = "L.05  Einsum and tensor contraction"

    def construct(self) -> None:
        """Play the film."""
        self.n = l05_numbers()
        self.theme = get_theme()
        self.promise()
        self.matmul()
        self.trace_and_friends()
        self.attention()
        self.chain()
        self.code_beat()
        self.summary()

    # Small helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def spec(self, text: str, kept: str, summed: str, size: float = 34) -> Text:
        """An einsum string with kept letters blue and summed letters yellow."""
        t = self.theme
        colors = {c: t.forward_color for c in kept} | {c: t.highlight_color for c in summed}
        return Text(text, font="Monospace", font_size=size, t2c=colors)

    def node(self, name: str, spot: Any, radius: float = 0.42) -> VGroup:
        """A tensor: a circle with its name."""
        t = self.theme
        circle = Circle(radius=radius, color=t.stroke_color, stroke_width=3)
        circle.set_fill(t.background_color, opacity=1)
        label = Text(name, font=t.font, font_size=26, color=t.text_color)
        return VGroup(circle, label).move_to(spot)

    def leg(self, start: Any, end: Any, letter: str, color: str, label_side: Any = None) -> VGroup:
        """An index: a line from start to end, with its letter at the end."""
        line = Line(start, end, color=color, stroke_width=4)
        side = label_side if label_side is not None else (np.array(end) - np.array(start))
        side = side / (np.linalg.norm(side) or 1)
        label = Text(letter, font="Monospace", font_size=24, color=color).next_to(
            np.array(end), side, buff=0.12
        )
        return VGroup(line, label)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("One string describes any product of tensors.", 30),
            self.words(
                "Letters after the arrow stay. Every other letter is summed.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("torch.einsum reads a string like ij,jk->ik and does the arithmetic it describes.")
        self.play(FadeOut(lines))

    # 1. Matmul.
    def matmul(self) -> None:
        """Storyboard 1: two nodes, one shared leg."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        spec = self.spec("ij,jk->ik", kept="ik", summed="j").move_to(UP * 2.3 + LEFT * 3.4)
        self.play(Write(spec))
        self.say("Each letter names an index. A has indices i and j; B has j and k.")

        a_spot, b_spot = np.array([-5.2, 0.5, 0]), np.array([-1.6, 0.5, 0])
        a = self.node("A", a_spot)
        b = self.node("B", b_spot + RIGHT * 0.9)
        a_i = self.leg(a_spot + LEFT * 0.42, a_spot + LEFT * 1.2, "i", blue)
        a_j = self.leg(a_spot + RIGHT * 0.42, a_spot + RIGHT * 1.3, "j", yellow, UP)
        b_j = self.leg(b_spot + RIGHT * 0.48, b_spot + LEFT * 0.4 + RIGHT * 0.9, "j", yellow, UP)
        b_k = self.leg(b_spot + RIGHT * 1.32, b_spot + RIGHT * 2.1, "k", blue)
        self.play(FadeIn(a), FadeIn(b), Create(a_i), Create(a_j), Create(b_j), Create(b_k))
        self.say("Draw each tensor as a node, with one leg for each index.")

        joined = Line(a_spot + RIGHT * 0.42, b_spot + LEFT * 0.42, color=yellow, stroke_width=6)
        joined_label = Text("j", font="Monospace", font_size=24, color=yellow).next_to(
            joined, UP, buff=0.12
        )
        self.play(
            VGroup(b, b_k).animate.shift(LEFT * 0.9),
            FadeOut(a_j),
            FadeOut(b_j),
            Create(joined),
            FadeIn(joined_label),
        )
        self.say("Both have a leg called j, so the two legs join.")
        self.play(FadeOut(joined), FadeOut(joined_label))
        c = self.node("C", (a_spot + b_spot) / 2)
        c_i = self.leg(c[0].get_left(), c[0].get_left() + LEFT * 0.8, "i", blue)
        c_k = self.leg(c[0].get_right(), c[0].get_right() + RIGHT * 0.8, "k", blue)
        self.play(
            Transform(VGroup(a, b), c),
            Transform(a_i, c_i),
            Transform(b_k, c_k),
        )
        self.say("j is not after the arrow, so it is summed: the joined leg disappears.")
        self.say("What is left has legs i and k. That is the result, C.")

        mats = VGroup(
            BracketMatrix(n["a"], color=blue, font_size=24),
            Text("@", font="Monospace", font_size=28, color=t.text_color),
            BracketMatrix(n["b"], color=blue, font_size=24),
            Text("=", font="Monospace", font_size=28, color=t.text_color),
            BracketMatrix(n["c"], color=blue, font_size=24),
        ).arrange(RIGHT, buff=0.3)
        mats.move_to(RIGHT * 2.9 + UP * 0.7)
        self.play(FadeIn(mats))
        self.say("With real values: A is 2 x 3, B is 3 x 2, and C is A @ B.")

        a_mat, b_mat, c_mat = mats[0], mats[2], mats[4]
        focus = VGroup(
            a_mat.boxes([[True] * 3, [False] * 3], yellow),
            b_mat.boxes([[False, True]] * 3, yellow),
            c_mat.boxes([[False, True], [False, False]], yellow),
        )
        terms = " + ".join(f"{fmt(p)}·{fmt(q)}" for p, q in n["entry"])
        formula = VGroup(
            Text(
                "C[i, k] = Σ_j  A[i, j] · B[j, k]",
                font="Monospace",
                font_size=24,
                t2c={"j": yellow, "i": blue, "k": blue},
            ),
            Text(
                f"C[0, 1] = {terms} = {fmt(n['c'][0, 1].item())}",
                font="Monospace",
                font_size=24,
                color=yellow,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        formula.next_to(mats, DOWN, buff=0.6)
        self.play(FadeIn(focus), FadeIn(formula[0]))
        self.say("For each pair i, k, walk along j, multiply, and add.")
        self.play(FadeIn(formula[1]))
        self.say(f"Row 0 of A against column 1 of B gives {fmt(n['c'][0, 1].item())}.")
        self.mark_poster()
        self.say("Summing over j is the whole job.")
        self.clear()

    # 2. Trace and the one-line cases.
    def trace_and_friends(self) -> None:
        """Storyboard 2: the trace as a loop, and other one-line cases."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        spec = self.spec("ii->", kept="", summed="i").move_to(UP * 2.4 + LEFT * 5.4)
        spot = np.array([-3.4, -0.4, 0])
        m = self.node("M", spot)
        loop = Arc(
            radius=0.75, start_angle=-np.pi * 0.25, angle=np.pi * 1.5, color=yellow, stroke_width=5
        )
        loop.move_arc_center_to(spot + UP * 0.95)
        letter = Text("i", font="Monospace", font_size=24, color=yellow).next_to(loop, UP, buff=0.1)
        self.play(Write(spec), FadeIn(m))
        self.play(Create(loop), FadeIn(letter))
        self.say("A letter written twice on one tensor: both legs are i, so they join into a loop.")
        mat = BracketMatrix(n["m"], color=blue, font_size=24).move_to(RIGHT * 1.6 + UP * 0.4)
        diag = mat.boxes(torch.eye(3, dtype=torch.bool), yellow)
        result = Text(f"= {fmt(n['trace'])}", font="Monospace", font_size=30, color=yellow).next_to(
            mat, RIGHT, buff=0.4
        )
        self.play(FadeIn(mat), FadeIn(diag))
        self.say("The loop walks the diagonal, where both indices are equal.")
        self.play(FadeIn(result))
        self.say(f"No leg is left, so the answer is one number: the trace, {fmt(n['trace'])}.")
        self.clear()

        outer = " ".join(fmt(v) for v in n["outer"].flatten().tolist())
        rows = CodeLines(
            f'"ii->i"   diagonal       ({", ".join(fmt(v) for v in n["diag"])})',
            f'"ij->ji"  transpose      same as A.T: {n["transpose_same"]}',
            f'"i,i->"   dot product    y · y = {fmt(n["dot"])}',
            f'"i,j->ij" outer product  2 x 3: {outer}',
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say(
            "Keep i once and you get the diagonal. Swap the letters and you get the transpose."
        )
        self.play(FadeIn(rows[2:]))
        self.say("Shared letter, nothing kept: a dot product. Nothing shared: an outer product.")
        self.clear()

    # 3. Attention.
    def attention(self) -> None:
        """Storyboard 3 and the misconception: b and h are shared but kept."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        spec = self.spec("bhqd,bhkd->bhqk", kept="bhqk", summed="d").move_to(UP * 2.6)
        q_spot, k_spot = np.array([-2.4, -0.6, 0]), np.array([2.4, -0.6, 0])
        q, k = self.node("Q", q_spot), self.node("K", k_spot)
        hubs = [np.array([-0.55, 1.1, 0]), np.array([0.55, 1.1, 0])]
        batch = VGroup()
        for hub, letter in zip(hubs, "bh", strict=True):
            batch.add(
                Line(q_spot + UP * 0.42, hub, color=blue, stroke_width=4),
                Line(k_spot + UP * 0.42, hub, color=blue, stroke_width=4),
                Dot(hub, color=blue),
                self.leg(hub, hub + UP * 0.6, letter, blue),
            )
        q_leg = self.leg(q_spot + LEFT * 0.42, q_spot + LEFT * 1.3, "q", blue)
        k_leg = self.leg(k_spot + RIGHT * 0.42, k_spot + RIGHT * 1.3, "k", blue)
        d_leg = Line(q_spot + RIGHT * 0.42, k_spot + LEFT * 0.42, color=yellow, stroke_width=6)
        d_label = Text(f"d = {ATTENTION[3]}", font="Monospace", font_size=22, color=yellow).next_to(
            d_leg, DOWN, buff=0.15
        )
        self.play(Write(spec))
        self.say("Attention scores. Q and K are (batch, heads, tokens, head size).")
        self.play(
            FadeIn(q), FadeIn(k), Create(q_leg), Create(k_leg), Create(d_leg), FadeIn(d_label)
        )
        self.say("Q and K share d. It is missing after the arrow, so it will be summed.")
        self.play(Create(batch))
        self.say("They also share b and h. But b and h are after the arrow, so they are kept.")
        self.say("A common mistake: thinking every shared letter is summed. Only missing ones are.")
        self.play(FadeOut(d_leg), FadeOut(d_label))
        shapes = CodeLines(
            f"Q, K: {ATTENTION}",
            f"S:    {n['scores_shape']}",
            f"same as Q @ K.transpose(-1, -2): {n['scores_same']}",
            colors={2: yellow},
            font_size=20,
        ).to_edge(DOWN, buff=1.2)
        self.play(FadeIn(shapes))
        self.say("d is gone. For every batch and head, each query meets each key: a 16 x 16 grid.")
        self.say("b and h are batch indices: they run in parallel and are never added together.")
        self.clear()

    # 4. Three tensors, two orders.
    def chain(self) -> None:
        """Storyboard 4: the pairing order sets the cost."""
        n, t = self.n, self.theme
        blue, yellow = t.forward_color, t.highlight_color
        i, j, k, ll = CHAIN
        spec = self.spec("ij,jk,kl->il", kept="il", summed="jk").move_to(UP * 2.6)
        spots = [np.array([x, 1.0, 0]) for x in (-3.0, 0.0, 3.0)]
        nodes = VGroup(*(self.node(name, s) for name, s in zip("ABC", spots, strict=True)))
        edges = VGroup(
            self.leg(spots[0] + LEFT * 0.42, spots[0] + LEFT * 1.3, f"i={i}", blue),
            Line(spots[0] + RIGHT * 0.42, spots[1] + LEFT * 0.42, color=yellow, stroke_width=4),
            Line(spots[1] + RIGHT * 0.42, spots[2] + LEFT * 0.42, color=yellow, stroke_width=4),
            self.leg(spots[2] + RIGHT * 0.42, spots[2] + RIGHT * 1.3, f"l={ll}", blue),
        )
        sizes = VGroup(
            Text(f"j = {j}", font="Monospace", font_size=20, color=yellow).next_to(
                edges[1], UP, buff=0.12
            ),
            Text(f"k = {k}", font="Monospace", font_size=20, color=yellow).next_to(
                edges[2], UP, buff=0.12
            ),
        )
        self.play(Write(spec), FadeIn(nodes), Create(edges), FadeIn(sizes))
        self.say(f"Three matrices in a chain. j = {j} and k = {k} are summed; i and l stay.")
        self.say("PyTorch contracts two tensors at a time. Which pair goes first?")

        def line(name: str, a: str, x: int, b: str, y: int) -> str:
            steps = f"{a} first: {count(x):>11}   then {b}: {count(y):>11}"
            return f"{name}   {steps}   {count(x + y):>11}"

        first_j, then_k = n["order_j_first"]
        first_k, then_j = n["order_k_first"]
        rows = CodeLines(
            "order          step 1                 step 2                 total FLOPs",
            line("(A B) C", "j", first_j, "k", then_k),
            line("A (B C)", "k", first_k, "j", then_j),
            colors={1: yellow},
            font_size=20,
        ).move_to(DOWN * 1.2)
        self.play(FadeIn(rows[0]), FadeIn(rows[1]))
        self.say(f"Sum j first: A B is only {i} x {k}. Total {count(first_j + then_k)} FLOPs.")
        self.play(FadeIn(rows[2]))
        self.say(f"Sum k first: B C is {j} x {ll}, a million numbers.")
        self.say(f"Total {count(first_k + then_j)} FLOPs.")
        ratio = (first_k + then_j) // (first_j + then_k)
        self.say(f"Same answer, {ratio} times the work. The size of the middle result decides it.")
        self.clear()

        rows = CodeLines(
            "with torch.backends.opt_einsum.flags(enabled=False):",
            f'einsum("ij,jk,kl->il", A, B, C)   # {count(n["einsum_left_to_right"])} FLOPs',
            f'einsum("kl,jk,ij->il", C, B, A)   # {count(n["einsum_reversed"])} FLOPs',
            f"same result: {n['orders_agree']}",
            colors={1: yellow},
            font_size=21,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[0]))
        self.say("Without opt_einsum, torch.einsum pairs the tensors left to right.")
        self.play(FadeIn(rows[1:]))
        self.say("So the order you write the operands in sets the cost.")
        self.say("With the opt-einsum package installed, PyTorch searches for a cheap order.")
        self.say("Without it, write the operands in a cheap order yourself.")
        self.clear()

    # 5. Code.
    def code_beat(self) -> None:
        """Storyboard 5, the size error, and where it is used."""
        n, t = self.n, self.theme
        rows = CodeLines(
            f'torch.einsum("ij,jk->ik", A, B)          # same as A @ B: {n["matmul_same"]}',
            f"torch.tensordot(A, B, dims=([1], [0]))   # same as A @ B: {n['tensordot_same']}",
            f'torch.einsum("bhqd,bhkd->bhqk", Q, K)    # same as Q @ K.mT: {n["scores_same"]}',
            'torch.einsum("ij,jk->ik", A, torch.ones(2, 2))',
            *textwrap.wrap(f"# RuntimeError: {n['size_error']}", 64, subsequent_indent="#   "),
            colors={4: t.error_color, 5: t.error_color},
            font_size=20,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("Every einsum here matches the operator you would otherwise write.")
        self.play(FadeIn(rows[3:]))
        self.say("One letter must mean one size.")
        self.say("Here j is 3 in A and 2 in the second tensor, so PyTorch refuses.")
        self.say("Transformers are full of einsums.")
        self.say(
            "Attention scores, multi-head projections and bilinear layers are all contractions."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("each letter is an index: a leg on its tensor", 26),
            self.words("letters after the arrow are kept; all others are summed", 26),
            self.words("shared letters that are kept are batch indices, like b and h", 26),
            self.words("with 3+ tensors the pairing order sets the cost", 26),
            self.words(
                "without opt_einsum, PyTorch goes left to right", 26, self.theme.highlight_color
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Read the string, and you know the arithmetic.")
        self.wait(1)
