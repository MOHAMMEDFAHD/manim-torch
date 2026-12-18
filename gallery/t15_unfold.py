"""T.15 Sliding windows.

Goal: x.unfold(0, w, h) cuts a length-n axis into windows of length w that
start h apart, W[j, t] = x[j*h + t], and it copies nothing. It is a view with
two strides: the window index hops h*s cells and the position inside a window
hops s. For x = arange(7), unfold(0, 3, 2) has strides (2, 1), and windows
that overlap read the same cells.

Misunderstanding it corrects: that the windows are copies. They share cells,
so W.add_(1) adds 1 twice to every cell two windows share, without a word of
warning. Use .clone() before you write.

Steps: a ribbon of seven cells; a frame of width 3 that drops a row into W at
every stop and hops 2; the wires, where cells 2 and 4 get two each; the
address of W[1, 2] worked out from the strides; how the step sets the number
of windows, and the cell a step of 3 leaves out; the window that is too long;
the silent double add, and .clone(); the gradient, which counts the overlaps;
the same windows built by hand with as_strided, and the strides that run off
the end of memory; a 1-D convolution as windows times a kernel; image patches
from two unfolds.

Design choices: the sliding frame is yellow, the wires and forward values
blue, gradients orange, and the double add vermilion.

Limits: F.unfold (im2col for images, with padding and dilation) is C.06.
fold, the way back, appears only through the gradient.

Sources: PyTorch docs for ``torch.Tensor.unfold``, ``torch.as_strided``,
``torch.Tensor.stride`` and ``torch.nn.functional.conv1d``; PyTorch notes,
"Tensor Views". Dosovitskiy et al., "An Image is Worth 16x16 Words" (2021),
for patches. Encyclopedia entry T.15.

Render it with:

    manim -qm gallery/t15_unfold.py UnfoldFilm
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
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
    TransformFromCopy,
    VGroup,
    Write,
)

from _film import Film
from manim_torch import (
    BracketMatrix,
    CodeLines,
    MemoryRibbon,
    TensorGrid,
    ViewLink,
    get_theme,
)

N, SIZE, STEP = 7, 3, 2
SIGNAL = [0.0, 0.0, 1.0, 3.0, 4.0, 4.0, 2.0, 0.0]
KERNEL = [1.0, 0.0, -1.0]


def count(n: int, size: int, step: int) -> int:
    """How many windows of ``size`` fit in ``n`` cells, ``step`` apart."""
    return (n - size) // step + 1


def t15_numbers() -> dict[str, Any]:
    """Every number the film shows, read from PyTorch."""
    x = torch.arange(float(N))
    w = x.unfold(0, SIZE, STEP)
    reads: dict[str, int] = {}
    for j in range(w.shape[0]):
        for t in range(SIZE):
            a = w.storage_offset() + j * w.stride(0) + t * w.stride(1)
            reads[str(a)] = reads.get(str(a), 0) + 1

    step1 = x.unfold(0, SIZE, 1)
    step3 = x.unfold(0, SIZE, 3)
    try:
        x.unfold(0, N + 1, 1)
        too_long = ""
    except RuntimeError as e:
        too_long = str(e)

    added = torch.arange(float(N))
    added.unfold(0, SIZE, STEP).add_(1)
    cloned = torch.arange(float(N)).unfold(0, SIZE, STEP).clone()
    cloned.add_(1)

    leaf = torch.arange(float(N), requires_grad=True)
    leaf.unfold(0, SIZE, STEP).sum().backward()
    assert leaf.grad is not None

    by_hand = x.as_strided((3, SIZE), (STEP, 1))
    bad_strides = (STEP, 2)
    try:
        x.as_strided((3, SIZE), bad_strides)
        bad = ""
    except RuntimeError as e:
        bad = str(e)
    need = (2 * bad_strides[0] + 2 * bad_strides[1] + 1) * x.element_size()

    sig = torch.tensor(SIGNAL)
    k = torch.tensor(KERNEL)
    windows = sig.unfold(0, SIZE, 1)
    conv = F.conv1d(sig.view(1, 1, -1), k.view(1, 1, -1)).flatten()

    img = torch.arange(16).reshape(4, 4)
    patches = img.unfold(0, 2, 2).unfold(1, 2, 2)
    return {
        "x": x,
        "w": w,
        "w_stride": w.stride(),
        "w_offset": w.storage_offset(),
        "w_shared": w.untyped_storage().data_ptr() == x.untyped_storage().data_ptr(),
        "w_numel": w.numel(),
        "storage_size": w.untyped_storage().nbytes() // w.element_size(),
        "w_contiguous": w.is_contiguous(),
        "reads": reads,
        "count": count(N, SIZE, STEP),
        "w12": float(w[1, 2]),
        "w12_address": w.storage_offset() + 1 * w.stride(0) + 2 * w.stride(1),
        "step1_shape": tuple(step1.shape),
        "step3": step3,
        "step3_count": count(N, SIZE, 3),
        "left_out": [a for a in range(N) if a not in set(step3.flatten().int().tolist())],
        "too_long": too_long,
        "added": added,
        "cloned": cloned,
        "cloned_stride": cloned.stride(),
        "cloned_size": cloned.untyped_storage().nbytes() // cloned.element_size(),
        "grad": leaf.grad,
        "by_hand_same": bool(torch.equal(by_hand, w)),
        "bad": bad,
        "bad_need": need,
        "bad_have": N * x.element_size(),
        "sig": sig,
        "k": k,
        "windows": windows,
        "y": windows @ k,
        "conv": conv,
        "conv_same": bool(torch.equal(windows @ k, conv)),
        "img": img,
        "patches_shape": tuple(patches.shape),
        "patches_stride": patches.stride(),
        "patch01": patches[0, 1],
        "patches_shared": patches.untyped_storage().data_ptr() == img.untyped_storage().data_ptr(),
    }


class UnfoldFilm(Film):
    """The T.15 film: sliding windows are a view with two strides."""

    film_id = "t15_unfold"
    title = "T.15  Sliding windows"

    def construct(self) -> None:
        """Play the film."""
        self.n = t15_numbers()
        self.theme = get_theme()
        self.promise()
        self.slide()
        self.wires()
        self.address()
        self.steps()
        self.double_add()
        self.gradient()
        self.by_hand()
        self.convolution()
        self.patches()
        self.summary()

    # Helpers.
    def words(self, text: str, size: float = 24, color: str | None = None) -> Text:
        """A line of plain text."""
        t = self.theme
        return Text(text, font=t.font, font_size=size, color=color or t.text_color)

    def mono(self, text: str, size: float = 22, color: str | None = None) -> Text:
        """A line in the monospace font."""
        return Text(text, font="Monospace", font_size=size, color=color or self.theme.text_color)

    def ribbon(self, tensor: torch.Tensor, pointer: bool = False) -> MemoryRibbon:
        """The storage behind tensor, along the bottom."""
        r = MemoryRibbon(tensor, theme=self.theme)
        if not pointer:
            r.remove(r.pointer)
        return r.move_to(DOWN * 1.6)

    def frame(self, ribbon: MemoryRibbon, first: int, color: str | None = None) -> Any:
        """A box around SIZE ribbon cells starting at first."""
        cells = VGroup(*(ribbon.cell(a) for a in range(first, first + SIZE)))
        return SurroundingRectangle(
            cells, color=color or self.theme.highlight_color, buff=0.08, stroke_width=5
        )

    def row(self, grid: TensorGrid, j: int) -> VGroup:
        """Row j of a 2-D grid."""
        return VGroup(*(grid.cell(j, t) for t in range(grid.shape[1])))

    def clear(self) -> None:
        """Fade out everything but the title and subtitle."""
        keep = set(self.foreground_mobjects)
        self.play(*(FadeOut(m) for m in self.mobjects if m not in keep))

    def promise(self) -> None:
        """Beat 0: what the film shows."""
        t = self.theme
        lines = VGroup(
            self.words("Every window of a signal, and not one number copied.", 30),
            self.words("x.unfold(0, size, step)", 28, t.highlight_color),
        ).arrange(DOWN, buff=0.4)
        self.play(FadeIn(lines))
        self.say("Convolutions, moving averages and image patches all look at windows.")
        self.say("PyTorch hands you every window at once, and stores none of them twice.")
        self.say("By the end you will see how, and the one way it can bite you.")
        self.play(FadeOut(lines))

    # 1 to 3. The frame slides.
    def slide(self) -> None:
        """Storyboard 1 to 3: a frame of width 3 hops by 2 and drops rows."""
        n, t = self.n, self.theme
        w = n["w"]
        ribbon = self.ribbon(w)
        code = self.mono(f"x = torch.arange({N}.)", 24).move_to(UP * 2.4)
        self.play(FadeIn(code), FadeIn(ribbon))
        self.say(f"x holds {N} numbers, 0 to 6, side by side in memory. Under each, its address.")
        new_code = self.mono(f"W = x.unfold(0, {SIZE}, {STEP})", 24).move_to(code)
        self.play(ReplacementTransform(code, new_code))
        self.say(
            f"unfold(0, {SIZE}, {STEP}): along axis 0, windows {SIZE} long, starting {STEP} apart."
        )

        grid = TensorGrid(w, theme=t).move_to(UP * 0.9)
        box = self.frame(ribbon, 0)
        self.play(Create(box))
        self.say("The first window starts at 0 and covers cells 0, 1 and 2.")
        for j in range(n["count"]):
            if j:
                self.play(box.animate.become(self.frame(ribbon, j * STEP)), run_time=0.9)
            first = j * STEP
            labels = [ribbon.cell(first + i).label for i in range(SIZE)]
            self.play(
                *(TransformFromCopy(lab, grid.cell(j, i).label) for i, lab in enumerate(labels)),
                FadeIn(VGroup(*(grid.cell(j, i).square for i in range(SIZE)))),
                run_time=1.0,
            )
            if j == 0:
                self.say("It becomes row 0 of W.")
            elif j == 1:
                self.say(f"Hop {STEP}. The second window starts at 2 and becomes row 1.")
            else:
                self.say(f"Hop {STEP} again: cells 4, 5 and 6 make row 2.")
        self.say(f"One more hop would need cells 6, 7 and 8. There are only {N}, so we stop.")
        formula = self.mono(
            "windows = (n - size) // step + 1\n"
            f"        = ({N} - {SIZE}) // {STEP} + 1 = {n['count']}",
            19,
            t.highlight_color,
        ).move_to(RIGHT * 3.7 + UP * 0.9)
        self.play(FadeIn(formula), FadeOut(box))
        self.say("That gives the count: whole windows only, so floor division, plus one.")
        self.play(FadeOut(formula))
        self.grid, self.ribbon_w, self.code = grid, ribbon, new_code

    # 4. Wires and strides.
    def wires(self) -> None:
        """Storyboard 4: wires show the shared cells; strides (2, 1)."""
        n, t = self.n, self.theme
        grid, ribbon = self.grid, self.ribbon_w
        link = ViewLink(grid, ribbon, theme=t)
        self.play(FadeIn(link))
        self.say("Now the wires. Each number in W points at the memory cell it reads.")
        twice = [int(a) for a, c in n["reads"].items() if c > 1]
        boxes = VGroup(
            *(
                SurroundingRectangle(ribbon.cell(a), color=t.highlight_color, buff=0.06)
                for a in twice
            )
        )
        self.play(Create(boxes))
        self.say(
            f"Cells {twice[0]} and {twice[1]} have two wires each. Neighbouring windows share them."
        )
        self.say("W shows 9 numbers, but they all live in x's 7 cells.")
        facts = (
            VGroup(
                self.mono(f"W.stride()         = {n['w_stride']}", 21),
                self.mono(f"W.storage_offset() = {n['w_offset']}", 21),
                self.mono(f"same memory as x:    {n['w_shared']}", 21, t.highlight_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.22)
            .move_to(RIGHT * 4.1 + UP * 0.9)
        )
        self.play(FadeOut(self.code), FadeIn(facts[:2]))
        self.say(
            f"The strides say it all. Down a row: {n['w_stride'][0]} cells, the step. "
            f"Along a row: {n['w_stride'][1]} cell."
        )
        self.play(FadeIn(facts[2]))
        self.say("Same memory as x. W is a view: unfold only wrote down two strides.")
        self.mark_poster()
        self.link, self.facts, self.twice_boxes = link, facts, boxes

    def address(self) -> None:
        """A worked example: the address of W[1, 2]."""
        n, t = self.n, self.theme
        grid, ribbon = self.grid, self.ribbon_w
        self.play(FadeOut(self.twice_boxes))
        work = (
            VGroup(
                self.mono("address of W[j, t]", 21),
                self.mono("  = offset + j * 2 + t * 1", 21),
                self.mono(
                    f"W[1, 2]: 0 + 1 * 2 + 2 * 1 = {n['w12_address']}", 21, t.highlight_color
                ),
                self.mono(f"x[{n['w12_address']}] = {n['w12']:g}", 21, t.highlight_color),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            .move_to(RIGHT * 4.1 + UP * 0.9)
        )
        self.play(FadeOut(self.facts), FadeIn(work[:2]))
        self.say("Let us find one number by hand, the way PyTorch does.")
        self.say("Every element's address is the offset, plus each index times its stride.")
        a = n["w12_address"]
        marks = VGroup(
            SurroundingRectangle(grid.cell(1, 2), color=t.highlight_color, buff=0.05),
            SurroundingRectangle(ribbon.cell(a), color=t.highlight_color, buff=0.05),
        )
        self.play(FadeIn(work[2]), Create(marks))
        self.say(f"For row 1, position 2: 0 plus 1 times 2 plus 2 times 1. Address {a}.")
        self.play(FadeIn(work[3]))
        self.say(f"And x[{a}] is {n['w12']:g}, the number in the box. That is W[j, t] = x[2j + t].")
        self.clear()

    def steps(self) -> None:
        """The step sets the count; a step of 3 leaves a cell out; too long fails."""
        n, t = self.n, self.theme
        x = n["x"]
        rows = CodeLines(
            f"x.unfold(0, 3, 1).shape  # {n['step1_shape']}",
            f"x.unfold(0, 3, 3)        # {n['step3_count']} windows: cell 6 is left out",
            f"x.unfold(0, {N + 1}, 1)",
            f"# RuntimeError: {n['too_long']}",
            colors={0: t.forward_color, 1: t.highlight_color, 3: t.error_color},
            font_size=19,
        ).move_to(UP * 2.3)

        one = x.unfold(0, SIZE, 1)
        ribbon = self.ribbon(one)
        grid = TensorGrid(one, theme=t).scale(0.7).next_to(ribbon, UP, buff=1.3)
        link = ViewLink(grid, ribbon, theme=t)
        self.play(FadeIn(rows[0]), FadeIn(ribbon), FadeIn(grid))
        self.play(FadeIn(link))
        self.say(
            f"The step decides how many windows you get. Step 1: ({N} - 3) // 1 + 1 = "
            f"{n['step1_shape'][0]} windows."
        )
        self.say("Each window overlaps the next in two cells. The middle cells get three wires.")
        self.play(FadeOut(link), FadeOut(grid), FadeOut(ribbon))

        three = n["step3"]
        ribbon = self.ribbon(three)
        grid = TensorGrid(three, theme=t).next_to(ribbon, UP, buff=1.2)
        link = ViewLink(grid, ribbon, theme=t)
        left = n["left_out"][0]
        miss = SurroundingRectangle(ribbon.cell(left), color=t.error_color, buff=0.06)
        self.play(FadeIn(rows[1]), FadeIn(ribbon), FadeIn(grid))
        self.play(FadeIn(link))
        self.say("Step 3: the windows touch but no longer overlap. Every cell has one wire...")
        self.play(Create(miss))
        self.say(
            f"...except cell {left}. A window starting at 6 would need cells 7 and 8. "
            "unfold drops the tail quietly."
        )
        self.say("If the tail matters, pad x first so the last window fits.")
        self.play(FadeOut(link), FadeOut(grid), FadeOut(ribbon), FadeOut(miss))
        self.play(FadeIn(rows[2:]))
        self.say("Edge case: a window longer than x. Not even one fits, and PyTorch says so.")
        self.clear()

    def double_add(self) -> None:
        """The misconception: overlapping windows are not copies."""
        n, t = self.n, self.theme
        red = t.error_color
        fresh = torch.arange(float(N))
        w = fresh.unfold(0, SIZE, STEP)
        ribbon = self.ribbon(w)
        grid = TensorGrid(w, theme=t).move_to(UP * 0.9)
        link = ViewLink(grid, ribbon, theme=t)
        self.play(FadeIn(ribbon), FadeIn(grid), FadeIn(link))
        self.say("A common belief: unfold gives you nine separate numbers to play with.")
        code = self.mono("W.add_(1)", 26, red).move_to(RIGHT * 4.1 + UP * 1.8)
        self.play(FadeIn(code))
        self.say("So add 1 to every number of W, in place. What happens to x?")

        added = n["added"]
        new_ribbon = self.ribbon(added).move_to(ribbon)
        twice = [int(a) for a, c in n["reads"].items() if c > 1]
        for a in twice:
            new_ribbon.cell(a).label.set_color(red)
        self.play(
            *(
                ReplacementTransform(ribbon.cell(a).label, new_ribbon.cell(a).label)
                for a in range(N)
            ),
            run_time=1.2,
        )
        result = (
            VGroup(
                self.mono(f"x = {[int(v) for v in added.tolist()]}", 20),
                self.mono(f"x[2] went 2 -> {int(added[2])}", 20, red),
                self.mono(f"x[4] went 4 -> {int(added[4])}", 20, red),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            .next_to(code, DOWN, buff=0.35)
        )
        boxes = VGroup(*(SurroundingRectangle(ribbon.cell(a), color=red, buff=0.06) for a in twice))
        self.play(FadeIn(result[0]))
        self.say("Every cell went up by 1, except two.")
        self.play(FadeIn(result[1:]), Create(boxes))
        self.say(
            f"Cells {twice[0]} and {twice[1]} went up by 2. "
            "Two wires each, so each was added to twice."
        )
        self.say(
            "No error, no warning. Writing into overlapping windows changes shared cells twice."
        )
        self.play(FadeOut(result), FadeOut(boxes), FadeOut(code))

        fix = (
            VGroup(
                self.mono("C = W.clone()", 22, t.highlight_color),
                self.mono(f"C.stride()  = {n['cloned_stride']}", 20),
                self.mono(f"cells in memory: {n['cloned_size']}", 20),
            )
            .arrange(DOWN, aligned_edge=LEFT, buff=0.2)
            .move_to(RIGHT * 4.1 + UP * 1.2)
        )
        self.play(FadeIn(fix))
        self.say(
            f"The fix: .clone(). Now every window has its own cells: "
            f"{n['cloned_size']} of them, stride {n['cloned_stride']}."
        )
        self.say("Read windows freely. Clone them before you write.")
        self.clear()

    def gradient(self) -> None:
        """The gradient counts how many windows read each cell."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "x = torch.arange(7., requires_grad=True)",
            "x.unfold(0, 3, 2).sum().backward()",
            colors={},
            font_size=22,
        ).move_to(UP * 2.2)
        ribbon = self.ribbon(n["x"]).shift(UP * 1.4)
        grad = MemoryRibbon(n["grad"], theme=t)
        grad.remove(grad.pointer)
        grad.next_to(ribbon, DOWN, buff=0.9)
        for cell in grad.cells:
            cell.label.set_color(t.gradient_color)
        name = self.mono("x.grad", 22, t.gradient_color).next_to(grad, LEFT, buff=0.4)
        xname = self.mono("x", 22).next_to(ribbon, LEFT, buff=0.4)
        self.play(FadeIn(rows), FadeIn(ribbon), FadeIn(xname))
        self.say(
            "Overlap also shows up in training. Sum all nine window numbers and backpropagate."
        )
        self.play(FadeIn(grad), FadeIn(name))
        self.say(
            f"x.grad is {[int(v) for v in n['grad'].tolist()]}. "
            "Each cell's gradient counts the windows that read it."
        )
        twice = [int(a) for a, c in n["reads"].items() if c > 1]
        boxes = VGroup(
            *(SurroundingRectangle(grad.cell(a), color=t.gradient_color, buff=0.06) for a in twice)
        )
        self.play(Create(boxes))
        self.say(
            f"Cells {twice[0]} and {twice[1]} sit in two windows, so their gradients add up to 2."
        )
        self.say("Going back, autograd adds the shared cells together. That sum is called fold.")
        self.clear()

    def by_hand(self) -> None:
        """as_strided builds the same view; wrong strides run past memory."""
        n, t = self.n, self.theme
        rows = CodeLines(
            "x.as_strided(size=(3, 3), stride=(2, 1))",
            f"# equal to x.unfold(0, 3, 2): {n['by_hand_same']}",
            "x.as_strided(size=(3, 3), stride=(2, 2))",
            f"# needs {n['bad_need']} bytes, x has {n['bad_have']}: RuntimeError",
            colors={1: t.highlight_color, 3: t.error_color},
            font_size=21,
        ).move_to(UP * 2.0)
        ribbon = self.ribbon(n["x"])
        self.play(FadeIn(rows[:2]), FadeIn(ribbon))
        self.say("unfold is a friendly name. Underneath, it is a size and a stride.")
        starts = VGroup(
            *(
                self.mono(f"row {j}", 17, t.highlight_color).next_to(
                    ribbon.cell(j * STEP), UP, buff=0.5 + 0.35 * j
                )
                for j in range(3)
            )
        )
        self.play(FadeIn(starts))
        self.say("as_strided lets you write them yourself. Size (3, 3), stride (2, 1): the same W.")
        self.play(FadeOut(starts))
        gap = ribbon.cell(1).get_center() - ribbon.cell(0).get_center()
        ghost = VGroup()
        for a in (N, N + 1):
            box = (
                ribbon.cell(N - 1)
                .square.copy()
                .move_to(ribbon.cell(N - 1).get_center() + gap * (a - N + 1))
            )
            box.set_fill(opacity=0).set_stroke(t.error_color, opacity=0.8)
            ghost.add(box, self.mono(str(a), 16, t.error_color).next_to(box, DOWN, buff=0.12))
        reads = VGroup(
            *(SurroundingRectangle(ribbon.cell(a), color=t.error_color, buff=0.05) for a in (4, 6))
        )
        last = self.mono(
            "last row reads 4, 6, 8: 0 + 2 * 2 + 2 * 2 = 8, but x ends at 6", 20, t.error_color
        ).next_to(rows, DOWN, buff=0.45)
        self.play(FadeIn(rows[2:]))
        self.say("Make one stride wrong, and the last element would sit past the end of x.")
        self.play(FadeIn(last), Create(reads), FadeIn(ghost))
        self.say(
            f"Address 8 needs {n['bad_need']} bytes of storage; x has {n['bad_have']}. "
            "PyTorch checks and refuses."
        )
        self.say(
            "Inside the bounds it checks nothing more. Prefer unfold: it gets the strides right."
        )
        self.clear()

    def convolution(self) -> None:
        """Deep-learning use: a 1-D convolution is windows times a kernel."""
        n, t = self.n, self.theme
        sig = MemoryRibbon(n["sig"], theme=t)
        sig.remove(sig.pointer)
        sig.move_to(UP * 2.1)
        self.play(FadeIn(sig))
        self.say("In deep learning: here is a short signal, 8 samples.")
        windows = BracketMatrix(n["windows"], font_size=20, row_height=0.42)
        kernel = BracketMatrix(n["k"], font_size=20, row_height=0.42, color=t.highlight_color)
        y = BracketMatrix(n["y"], font_size=20, row_height=0.42, color=t.forward_color)
        times = self.words("@", 28)
        eq = self.words("=", 28)
        eqn = VGroup(windows, times, kernel, eq, y).arrange(RIGHT, buff=0.3).move_to(DOWN * 0.5)
        names = VGroup(
            self.mono("sig.unfold(0, 3, 1)", 17).next_to(windows, UP, buff=0.15),
            self.mono("k", 17, t.highlight_color).next_to(kernel, UP, buff=0.15),
            self.mono("y", 17, t.forward_color).next_to(y, UP, buff=0.15),
        )
        self.play(FadeIn(windows), FadeIn(names[0]))
        self.say("Unfold it with size 3 and step 1: six windows, one per row.")
        self.play(FadeIn(times), FadeIn(kernel), FadeIn(names[1]))
        self.say("Take a kernel k = [1, 0, -1]. It compares each sample with the one two steps on.")
        self.play(FadeIn(eq), FadeIn(y), FadeIn(names[2]))
        self.say(
            "Multiply every window by k: one dot product per row. "
            f"y = {[int(v) for v in n['y'].tolist()]}."
        )
        r = 1
        marks = VGroup(
            SurroundingRectangle(windows.row(r), color=t.highlight_color, buff=0.06),
            SurroundingRectangle(y.cell(r), color=t.forward_color, buff=0.06),
            self.frame(sig, r),
        )
        self.play(Create(marks))
        w1 = [int(v) for v in n["windows"][r].tolist()]
        self.say(
            f"Row {r}: {w1[0]} times 1, plus {w1[1]} times 0, plus {w1[2]} times -1. "
            f"That is {int(n['y'][r])}."
        )
        check = self.mono(
            f"F.conv1d(sig, k) gives the same numbers: {n['conv_same']}", 20, t.highlight_color
        ).next_to(eqn, DOWN, buff=0.4)
        self.play(FadeOut(marks), FadeIn(check))
        self.say(
            "That is exactly what nn.Conv1d computes. A convolution is windows times a kernel."
        )
        self.say("Swap k for [1/3, 1/3, 1/3] and you get a moving average instead.")
        self.say("C.06 does the same for images with F.unfold, and calls it im2col.")
        self.clear()

    def patches(self) -> None:
        """Image patches from two unfolds, as in a Vision Transformer."""
        n, t = self.n, self.theme
        grid = TensorGrid(n["img"], theme=t)
        rows = CodeLines(
            "P = img.unfold(0, 2, 2).unfold(1, 2, 2)",
            f"P.shape    {n['patches_shape']}",
            f"P.stride() {n['patches_stride']}",
            f"P[0, 1] =  {n['patch01'].tolist()}",
            f"same memory as img: {n['patches_shared']}",
            colors={3: t.highlight_color, 4: t.highlight_color},
            font_size=19,
        )
        VGroup(grid, rows).arrange(RIGHT, buff=0.8).move_to(UP * 0.4)
        self.play(FadeIn(grid))
        self.say("Unfold works on any axis, and you can unfold twice. Take a 4 by 4 image.")
        colors = [t.highlight_color, t.forward_color, t.gradient_color, t.text_color]
        boxes = VGroup()
        for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            cells = [grid.cell(2 * i + a, 2 * j + b) for a in range(2) for b in range(2)]
            boxes.add(
                SurroundingRectangle(VGroup(*cells), color=colors[k], buff=0.05, stroke_width=4)
            )
        self.play(FadeIn(rows[0]), Create(boxes))
        self.say("Windows of 2 with step 2 down the rows, then again along the columns.")
        self.play(FadeIn(rows[1:3]))
        self.say(
            f"P has shape {n['patches_shape']}: a 2 by 2 grid of patches, each 2 by 2. "
            "Four strides, still one memory."
        )
        self.play(FadeIn(rows[3:]))
        self.say("P[0, 1] is the top-right patch: 2, 3, 6, 7.")
        self.say(
            "A Vision Transformer cuts its image into 16 by 16 patches "
            "this way, before anything else."
        )
        self.clear()

    def summary(self) -> None:
        """The last card."""
        lines = VGroup(
            self.words("x.unfold(dim, size, step): W[j, t] = x[j*step + t]", 26),
            self.words("windows = (n - size) // step + 1; the tail is dropped", 26),
            self.words("a view: strides (step, 1), no numbers copied", 26),
            self.words("conv1d is unfold times a kernel; patches are two unfolds", 26),
            self.words(
                "overlapping windows share cells: clone before you write",
                26,
                self.theme.highlight_color,
            ),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        self.play(Write(lines), run_time=2.5)
        self.say("Sliding windows are one memory read many ways.")
        self.wait(1)
