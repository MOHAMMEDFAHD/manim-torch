"""L.10 LU factorization with partial pivoting.

Goal: LU is Gaussian elimination written down. Each step subtracts a
multiple of the pivot row from a row below it; the multiples fill L, what is
left is U, and the row swaps are kept in P, so that A = P L U.

Misunderstanding it corrects: that rows only need swapping when a pivot is
exactly zero. A tiny pivot is just as bad: it makes huge multipliers that
wipe out the other numbers. With a pivot of 1e-20, elimination without swaps
returns x = (0, 1) where the answer is (1, 1). Swapping in the largest pivot
keeps every multiplier at most 1 in size.

Steps: the column searched for its largest entry; the swap, recorded in P;
each multiplier computed, its row updated, a zero made, and the multiplier
moved into L; U complete and P L U checked against A; the tiny pivot; the
determinant read off U; a singular matrix; factor once and solve many times
with lu_factor and lu_solve; the LU form of a weight matrix in Glow.

Design choices: the matrix being worked on sits in the middle, L on the left
and P on the right, in the order they multiply. The pivot is yellow,
multipliers are yellow, the zeros they make are grey, and errors are
vermilion.

Limits: the film eliminates a 3 x 3 matrix by hand, and PyTorch calls
LAPACK, which does the same steps in blocks. Only partial pivoting (row
swaps) is shown, not full pivoting.

Sources: PyTorch docs for ``torch.linalg.lu``, ``torch.linalg.lu_factor``,
``torch.linalg.lu_factor_ex``, ``torch.linalg.lu_solve`` and
``torch.lu_unpack``; Trefethen and Bau, Numerical Linear Algebra, lectures
20 to 22; Kingma and Dhariwal, Glow (2018), section 3.2. Encyclopedia entry
L.10.

Render it with:

    manim -qm gallery/l10_lu.py LUFilm
"""

from __future__ import annotations

from typing import Any

import torch
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    FadeIn,
    FadeOut,
    ReplacementTransform,
    SurroundingRectangle,
    Text,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import BracketMatrix, CodeLines, get_theme
from manim_torch.core.format import fmt

A_VALUES = [[2.0, 4.0, 6.0], [4.0, 4.0, 8.0], [1.0, 2.0, 4.0]]
RHS = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
TINY = 1e-20
SINGULAR = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 1.0, 1.0]]
SEED = 0


def eliminate(a: torch.Tensor) -> list[dict[str, Any]]:
    """Gaussian elimination with partial pivoting, one step at a time.

    Each step is a dict: a swap names its two rows, an elimination its row,
    pivot row and multiplier. Every step also keeps the matrix after it.
    """
    work = a.clone()
    n = work.shape[0]
    steps: list[dict[str, Any]] = []
    for p in range(n - 1):
        r = p + int(work[p:, p].abs().argmax())
        steps.append({"kind": "search", "column": p, "row": r, "after": work.clone()})
        if r != p:
            work[[p, r]] = work[[r, p]]
            steps.append({"kind": "swap", "rows": (p, r), "after": work.clone()})
        for i in range(p + 1, n):
            m = (work[i, p] / work[p, p]).item()
            work[i] = work[i] - m * work[p]
            work[i, p] = 0.0
            steps.append({"kind": "eliminate", "row": i, "pivot": p, "m": m, "after": work.clone()})
    return steps


def l10_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    a = torch.tensor(A_VALUES, dtype=torch.float64)
    steps = eliminate(a)
    p, low, up = torch.linalg.lu(a)
    lu, piv = torch.linalg.lu_factor(a)
    rhs = torch.tensor(RHS, dtype=torch.float64)

    # Mine: rows swapped by hand, multipliers in the order they were made.
    perm = torch.eye(3, dtype=torch.float64)
    mine_l = torch.eye(3, dtype=torch.float64)
    for step in steps:
        if step["kind"] == "swap":
            i, j = step["rows"]
            perm[[i, j]] = perm[[j, i]]
            mine_l[[i, j], :i] = mine_l[[j, i], :i]
        elif step["kind"] == "eliminate":
            mine_l[step["row"], step["pivot"]] = step["m"]

    # A 1e-20 pivot, eliminated without a swap.
    t = torch.tensor([[TINY, 1.0], [1.0, 1.0]], dtype=torch.float64)
    tb = torch.tensor([1.0, 2.0], dtype=torch.float64)
    big = t[1, 0] / t[0, 0]
    u22 = t[1, 1] - big * t[0, 1]
    x2 = (tb[1] - big * tb[0]) / u22
    x1 = (tb[0] - t[0, 1] * x2) / t[0, 0]

    g = torch.Generator().manual_seed(SEED)
    random_l = torch.linalg.lu(torch.randn(100, 100, generator=g)).L

    s = torch.tensor(SINGULAR)
    try:
        torch.linalg.lu_factor(s)
        factor_error = ""
    except RuntimeError as e:
        factor_error = str(e).split(" and ")[0]
    s_u = torch.linalg.lu(s).U
    s_info = int(torch.linalg.lu_factor_ex(s).info)

    w = torch.randn(8, 8, generator=g, dtype=torch.float64)
    w_u = torch.linalg.lu(w).U
    return {
        "a": a,
        "steps": steps,
        "p": p,
        "l": low,
        "u": up,
        "same_as_mine": bool(
            torch.equal(perm.T, p)
            and torch.equal(mine_l, low)
            and torch.equal(steps[-1]["after"], up)
        ),
        "plu_ok": bool(torch.allclose(p @ low @ up, a)),
        "lu": lu,
        "pivots": piv.tolist(),
        "det_p": torch.linalg.det(p).item(),
        "diag_u": up.diagonal().tolist(),
        "det": torch.linalg.det(a).item(),
        "lu_solve": torch.linalg.lu_solve(lu, piv, rhs),
        "lu_solve_ok": bool(
            torch.allclose(torch.linalg.lu_solve(lu, piv, rhs), torch.linalg.solve(a, rhs))
        ),
        "unpack_ok": bool(
            all(
                torch.equal(x, y)
                for x, y in zip(torch.lu_unpack(lu, piv), (p, low, up), strict=True)
            )
        ),
        "tiny_multiplier": big.item(),
        "tiny_u22": u22.item(),
        "tiny_no_swap": [x1.item() + 0.0, x2.item() + 0.0],
        "tiny_solve": torch.linalg.solve(t, tb).tolist(),
        "random_max_l": random_l.abs().max().item(),
        "singular_u": s_u,
        "factor_error": factor_error,
        "singular_info": s_info,
        "glow_from_u": w_u.diagonal().abs().log().sum().item(),
        "glow_slogdet": torch.linalg.slogdet(w).logabsdet.item(),
    }


def vec(values: list[float]) -> str:
    """A vector as (a, b), each number by fmt."""
    return "(" + ", ".join(fmt(v + 0.0) for v in values) + ")"


class LUFilm(Film):
    """The L.10 film: elimination, written down as P, L and U."""

    film_id = "l10_lu"
    title = "L.10  LU factorization with partial pivoting"

    def construct(self) -> None:
        """Play the film."""
        self.n = l10_numbers()
        self.theme = get_theme()
        self.promise()
        self.elimination()
        self.check()
        self.tiny_pivot()
        self.determinant()
        self.singular()
        self.reuse()
        self.glow()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def matrix(self, values: torch.Tensor, center: Any, size: float = 30) -> BracketMatrix:
        """A 3 x 3 matrix in the film's size, centred at center."""
        return BracketMatrix(values, font_size=size, row_height=0.7).move_to(center)

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        lines = VGroup(
            self.words("LU is Gaussian elimination, written down.", 30),
            self.words(
                "And why PyTorch swaps rows even when it doesn't have to.",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Behind solve, det and inv, PyTorch factors the matrix into three simple pieces.")
        self.play(FadeOut(lines))

    # 1. Elimination, step by step.
    def elimination(self) -> None:
        """Storyboard 1 to 4: search, swap, eliminate, and fill L."""
        n, t = self.n, self.theme
        yellow, grey = t.highlight_color, t.muted_text_color
        eye = torch.eye(3, dtype=torch.float64)
        work = self.matrix(n["a"], UP * 0.5)
        # Laid out for the final L, so the multipliers fit; shown as I for now.
        low = self.matrix(n["l"], LEFT * 4.6 + UP * 0.5, 26)
        for i in range(3):
            for j in range(i):
                low.cell(i, j).become(self.number(0.0).move_to(low.cell(i, j)))
        perm = self.matrix(eye, RIGHT * 4.6 + UP * 0.5, 26)
        name = self.mono("A", 30).next_to(work, UP, buff=0.35)
        names = VGroup(
            self.mono("L", 28).next_to(low, UP, buff=0.35),
            self.mono("P", 28).next_to(perm, UP, buff=0.35),
        )
        self.play(FadeIn(work), FadeIn(name))
        self.say(
            "Start with A. Elimination clears the numbers below the diagonal, column by column."
        )
        self.play(FadeIn(low), FadeIn(perm), FadeIn(names))
        self.say(
            "L will keep the multipliers. P will keep the row swaps. Both start as the identity."
        )

        note: Text | None = None

        def show(text: str, color: str | None = None) -> None:
            nonlocal note
            new = self.mono(text, 24, color).move_to(DOWN * 1.55)
            if note is None:
                self.play(FadeIn(new))
            else:
                self.play(ReplacementTransform(note, new))
            note = new

        for step in n["steps"]:
            kind = step["kind"]
            if kind == "search":
                p, r = step["column"], step["row"]
                column = VGroup(*(work.cell(i, p) for i in range(p, 3)))
                scan = SurroundingRectangle(column, color=yellow, buff=0.15)
                self.play(FadeIn(scan))
                self.say(f"Column {p + 1}: look down it for the largest number, in absolute value.")
                pick = SurroundingRectangle(work.cell(r, p), color=yellow, buff=0.1)
                self.play(ReplacementTransform(scan, pick))
                value = fmt(step["after"][r, p].item())
                if r == p:
                    self.say(f"It is {value}, already on the diagonal. No swap needed.")
                else:
                    self.say(f"It is {value}, in row {r + 1}. That will be the pivot.")
                self.play(FadeOut(pick))
            elif kind == "swap":
                i, j = step["rows"]
                show(f"swap rows {i + 1} and {j + 1}")
                work = self.swap(work, i, j, step["after"])
                perm = self.swap(perm, i, j, self.swapped(perm, i, j), size=26)
                self.say(f"Swap rows {i + 1} and {j + 1}. P does the same swap, so it remembers.")
            else:
                i, p, m = step["row"], step["pivot"], step["m"]
                below, pivot = fmt(self.entry(work, i, p)), fmt(self.entry(work, p, p))
                show(f"ℓ = {below} / {pivot} = {fmt(m)}", yellow)
                self.play(
                    work.cell(p, p).animate.set_color(yellow),
                    work.cell(i, p).animate.set_color(yellow),
                    run_time=0.4,
                )
                self.say(
                    f"Row {i + 1}: the multiplier is the number below the pivot over the pivot."
                )
                assert note is not None
                fly = self.mono(fmt(m), 26, yellow).move_to(note.get_right() + LEFT * 0.3)
                show(f"row {i + 1}  -=  {fmt(m)} x row {p + 1}")
                self.play(work.update_values(step["after"]))
                self.play(
                    work.cell(i, p).animate.set_color(grey),
                    work.cell(p, p).animate.set_color(yellow),
                    run_time=0.4,
                )
                self.say(f"Subtract {fmt(m)} times row {p + 1} from row {i + 1}: a zero appears.")
                target = low.cell(i, p)
                self.add(fly)
                self.play(fly.animate.move_to(target), FadeOut(target), run_time=1.2)
                self.remove(fly)
                target.become(self.number(m, yellow).move_to(fly))
                self.add(target)
                self.say(f"And {fmt(m)} goes into L, in row {i + 1}, column {p + 1}.")
                self.play(work.cell(p, p).animate.set_color(t.text_color), run_time=0.3)
        if note is not None:
            self.play(FadeOut(note))
        u_name = self.mono("U", 30).move_to(name)
        self.play(ReplacementTransform(name, u_name))
        self.say("Every number below the diagonal is zero. What is left is U, upper triangular.")
        self.say("L is lower triangular with ones on its diagonal, and holds every multiplier.")
        self.stage = VGroup(low, work, perm, names, u_name)

    def number(self, value: float, color: str | None = None) -> Text:
        """A number the size of the L and P matrices."""
        t = self.theme
        return Text(fmt(value + 0.0), font=t.font, font_size=26, color=color or t.text_color)

    def entry(self, m: BracketMatrix, i: int, j: int) -> float:
        """The number shown in a cell, as a float."""
        return float(m.text(i, j))

    def swapped(self, m: BracketMatrix, i: int, j: int) -> torch.Tensor:
        """The values of a drawn matrix with rows i and j swapped."""
        rows, cols = m.shape
        values = torch.tensor(
            [[self.entry(m, r, c) for c in range(cols)] for r in range(rows)], dtype=torch.float64
        )
        values[[i, j]] = values[[j, i]]
        return values

    def swap(
        self, m: BracketMatrix, i: int, j: int, after: torch.Tensor, size: float = 30
    ) -> BracketMatrix:
        """Animate rows i and j trading places, and return the matrix after."""
        rows = m.row(i), m.row(j)
        dy = rows[1].get_center()[1] - rows[0].get_center()[1]
        self.play(
            rows[0].animate.shift(UP * dy),
            rows[1].animate.shift(DOWN * dy),
            path_arc=1.2,
            run_time=1.2,
        )
        new = self.matrix(after, m.get_center(), size)
        # Remove every piece: rows moved on their own are separate in the scene.
        self.remove(m, *rows, *m.get_family())
        self.add(new)
        return new

    def check(self) -> None:
        """Storyboard 5: A = P L U, and torch.linalg.lu agrees."""
        n, t = self.n, self.theme
        low, work, perm, names, u_name = self.stage
        self.play(FadeOut(names), FadeOut(u_name))
        size = 24
        eq = (
            VGroup(
                self.matrix(n["a"], LEFT * 5.2, size),
                self.mono("=", 28),
                self.matrix(n["p"], LEFT * 2.0, size),
                self.matrix(n["l"], RIGHT * 1.0, size),
                self.matrix(n["u"], RIGHT * 4.3, size),
            )
            .arrange(RIGHT, buff=0.35)
            .move_to(UP * 0.6)
        )
        self.play(
            ReplacementTransform(perm, eq[2]),
            ReplacementTransform(low, eq[3]),
            ReplacementTransform(work, eq[4]),
        )
        self.play(FadeIn(eq[0]), FadeIn(eq[1]))
        tags = VGroup(
            *(
                self.mono(s, 24, t.muted_text_color).next_to(m, UP, buff=0.3)
                for s, m in zip(("A", "P", "L", "U"), (eq[0], eq[2], eq[3], eq[4]), strict=True)
            )
        )
        self.play(FadeIn(tags))
        self.say("PyTorch writes it with P on the left: A = P L U.")
        code = CodeLines(
            "P, L, U = torch.linalg.lu(A)",
            f"same P, L and U as by hand: {n['same_as_mine']}",
            f"torch.allclose(P @ L @ U, A): {n['plu_ok']}",
            colors={2: t.highlight_color},
            font_size=21,
        ).move_to(DOWN * 1.6)
        self.play(FadeIn(code))
        self.say("torch.linalg.lu returns the three matrices we built. They multiply back to A.")
        self.mark_poster()
        self.clear()

    def tiny_pivot(self) -> None:
        """The misconception: swaps are only for zero pivots."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "A = [[1e-20, 1], [1, 1]]    b = (1, 2)    answer close to (1, 1)",
            "# no swap: the pivot is 1e-20",
            f"ℓ = 1 / 1e-20 = {fmt(n['tiny_multiplier'])}      u22 = 1 - ℓ = {fmt(n['tiny_u22'])}",
            f"x = {vec(n['tiny_no_swap'])}",
            "# with the swap: the pivot is 1",
            f"torch.linalg.solve(A, b) = {vec(n['tiny_solve'])}",
            colors={3: t.error_color, 5: t.highlight_color},
            font_size=21,
        ).move_to(UP * 0.5)
        self.play(FadeIn(rows[0]))
        self.say("A common belief: rows only need swapping when a pivot is exactly zero.")
        self.say("Here the first pivot is 1e-20. Not zero, so we could keep going without a swap.")
        self.play(FadeIn(rows[1:3]))
        self.say(
            f"The multiplier is {fmt(n['tiny_multiplier'])}, and 1 minus it rounds to minus it."
        )
        self.play(FadeIn(rows[3]))
        self.say(f"The 1 was lost, and x comes out {vec(n['tiny_no_swap'])}. Far from (1, 1).")
        self.play(FadeIn(rows[4:]))
        self.say("Swap first and the pivot is 1. The answer is right.")
        self.say("Picking the largest pivot keeps every multiplier at most 1 in size.")
        self.say(
            f"On a random 100 x 100 matrix, the largest entry of L is {fmt(n['random_max_l'])}."
        )
        self.clear()

    def determinant(self) -> None:
        """The determinant, read from the factors (L.08)."""
        n, t = self.n, self.theme
        diag = n["diag_u"]
        product = " x ".join(fmt(d) for d in diag)
        rows = CodeLines(
            f"det P = {fmt(n['det_p'])}      # one swap",
            "det L = 1            # ones on the diagonal",
            f"det U = {product}",
            f"det A = {fmt(n['det'])}",
            colors={3: t.highlight_color},
            font_size=24,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:3]))
        self.say("Triangular matrices have an easy determinant: multiply the diagonal.")
        self.play(FadeIn(rows[3]))
        self.say(f"So det A = {fmt(n['det_p'])} x 1 x {product} = {fmt(n['det'])}.")
        self.say("That is how torch.linalg.det computes it, and slogdet too.")
        self.clear()

    def singular(self) -> None:
        """Edge case: a singular matrix still has an LU."""
        n, t = self.n, self.theme
        u = self.matrix(n["singular_u"], LEFT * 4.2 + UP * 0.6, 26)
        rows = CodeLines(
            "S = [[1, 2, 3], [2, 4, 6], [1, 1, 1]]",
            "torch.linalg.lu(S)            # works",
            "torch.linalg.lu_factor_ex(S)  # info =" + f" {n['singular_info']}",
            "torch.linalg.lu_factor(S)",
            f"# RuntimeError: {n['factor_error']}",
            colors={4: t.error_color},
            font_size=20,
        )
        VGroup(u, rows).arrange(RIGHT, buff=0.8).move_to(UP * 0.6)
        tag = self.mono("U", 26, t.muted_text_color).next_to(u, UP, buff=0.3)
        box = SurroundingRectangle(u.cell(2, 2), color=t.error_color, buff=0.1)
        self.play(FadeIn(rows[:2]), FadeIn(u), FadeIn(tag))
        self.say("Row 2 of S is twice row 1, so S is singular. The factorization still finishes.")
        self.play(FadeIn(box))
        self.say("The sign is on U's diagonal: the last pivot is 0, so det S = 0.")
        self.play(FadeIn(rows[2:]))
        self.say(
            f"lu_factor_ex reports it: info = {n['singular_info']}, the 1-based place of the zero."
        )
        self.say("lu_factor raises instead, because solving with that U would divide by zero.")
        self.clear()

    def reuse(self) -> None:
        """Storyboard 6: factor once, solve many times."""
        n, t = self.n, self.theme
        lu = self.matrix(n["lu"], LEFT * 4.2 + UP * 0.6, 26)
        x = n["lu_solve"]
        rows = CodeLines(
            "LU, pivots = torch.linalg.lu_factor(A)",
            f"pivots = {n['pivots']}      # 1-based, like LAPACK",
            "X = torch.linalg.lu_solve(LU, pivots, B)   # B: 3 x 2",
            f"# X columns: {vec(x[:, 0].tolist())} and {vec(x[:, 1].tolist())}",
            f"same as torch.linalg.solve(A, B): {n['lu_solve_ok']}",
            f"torch.lu_unpack(LU, pivots) gives P, L, U back: {n['unpack_ok']}",
            colors={4: t.highlight_color},
            font_size=19,
        )
        VGroup(lu, rows).arrange(RIGHT, buff=0.8).move_to(UP * 0.6)
        below = [[i > j for j in range(3)] for i in range(3)]
        marks = lu.boxes(below, color=t.highlight_color)
        tag = self.mono("LU, packed", 24, t.muted_text_color).next_to(lu, UP, buff=0.3)
        self.play(FadeIn(lu), FadeIn(tag), FadeIn(rows[0]))
        self.say("lu_factor keeps L and U in one matrix. L's ones are not stored.")
        self.play(FadeIn(marks))
        self.say("Below the diagonal: the multipliers of L. On and above it: U.")
        self.play(FadeIn(rows[1]))
        self.say(f"pivots = {n['pivots']}: at step 1 row 1 swapped with row 2; then no more swaps.")
        self.play(FadeIn(rows[2:5]))
        self.say("Factoring costs about n³ work. Each new right-hand side then costs only n².")
        self.say("So factor once and reuse it, for any number of right-hand sides.")
        self.play(FadeIn(rows[5]))
        self.say("lu_unpack turns the packed form back into P, L and U.")
        self.clear()

    def glow(self) -> None:
        """A deep-learning use: the LU weights of Glow."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "# Glow: an invertible 1 x 1 convolution, W is 8 x 8",
            "W = P @ L @ U     # L and U are what the model learns",
            "log|det W| = U.diagonal().abs().log().sum()",
            f"# from U: {fmt(n['glow_from_u'], 6)}",
            f"# torch.linalg.slogdet(W): {fmt(n['glow_slogdet'], 6)}",
            colors={3: t.highlight_color, 4: t.highlight_color},
            font_size=22,
        ).move_to(UP * 0.4)
        self.play(FadeIn(rows[:2]))
        self.say("In deep learning: normalizing flows need log|det W| at every step.")
        self.say("Glow stores its mixing weights already split into P, L and U.")
        self.play(FadeIn(rows[2:]))
        self.say("Then the log-determinant is a sum over U's diagonal: n work instead of n³.")
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("elimination clears each column below the pivot", 26),
            self.words("the multipliers fill L; what is left is U; swaps go in P", 26),
            self.words("A = P L U, from torch.linalg.lu", 26),
            self.words("det A = det P x product of U's diagonal", 26),
            self.words("factor once with lu_factor, then lu_solve for each b", 26),
            self.words(
                "swap in the largest pivot, even when the pivot is not zero",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Eliminate, write it down, and reuse it.")
        self.wait(1)
