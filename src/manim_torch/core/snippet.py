"""Run a short code snippet and keep what it printed.

A code panel in a film shows code and the output it prints. To make sure the
output on screen is the real one, :func:`run_snippet` runs the snippet when
the film renders, in a fresh namespace, and captures its standard output.

The snippet is run with :func:`exec`, so only run code you wrote or trust,
as with any Python file.
"""

from __future__ import annotations

import contextlib
import io
import textwrap
from dataclasses import dataclass, field
from typing import Any

__all__ = ["SnippetError", "SnippetResult", "run_snippet"]


class SnippetError(RuntimeError):
    """A snippet raised an exception. The message says which line."""


@dataclass(frozen=True)
class SnippetResult:
    """What running a snippet gave.

    Attributes:
        source: The code that ran, with common indentation removed and no
            blank lines at the ends.
        lines: ``source`` split into lines.
        stdout: Everything the snippet printed, exactly.
        namespace: The snippet's variables after it ran, for checking values.
    """

    source: str
    lines: tuple[str, ...]
    stdout: str
    namespace: dict[str, Any] = field(repr=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> SnippetResult:
        # A record of a run, so a copy is the same record. The namespace holds
        # modules, which can't be deep-copied, and Manim copies drawings often.
        return self


def run_snippet(source: str, filename: str = "<snippet>") -> SnippetResult:
    """Run ``source`` in a fresh namespace and capture what it prints.

    Nothing from the caller's variables is visible to the snippet, so it must
    import what it uses, like a small script.

    Args:
        source: Python code. Common leading indentation is removed first, so
            a triple-quoted string can be indented with the code around it.
        filename: Shown in error messages.

    Raises:
        ValueError: If ``source`` has no code.
        SnippetError: If the snippet doesn't compile or raises. The message
            names the line and repeats it.

    Example:
        >>> result = run_snippet('''
        ...     import torch
        ...     x = torch.arange(6).reshape(2, 3)
        ...     print(x.stride())
        ... ''')
        >>> print(result.stdout, end="")
        (3, 1)
        >>> result.lines[2]
        'print(x.stride())'
    """
    code = textwrap.dedent(source).strip("\n")
    if not code.strip():
        raise ValueError("the snippet is empty")
    lines = tuple(code.split("\n"))
    namespace: dict[str, Any] = {"__name__": "__snippet__"}
    buffer = io.StringIO()
    try:
        compiled = compile(code, filename, "exec")
    except SyntaxError as error:
        number = error.lineno or 1
        raise SnippetError(
            f"line {number} of the snippet doesn't compile: {error.msg}\n    {lines[number - 1]}"
        ) from error
    try:
        with contextlib.redirect_stdout(buffer):
            exec(compiled, namespace)
    except Exception as error:
        number = _failing_line(error, filename)
        raise SnippetError(
            f"line {number}: {lines[number - 1]} raised {type(error).__name__}: {error}"
        ) from error
    return SnippetResult(source=code, lines=lines, stdout=buffer.getvalue(), namespace=namespace)


def _failing_line(error: BaseException, filename: str) -> int:
    # The deepest traceback frame that belongs to the snippet itself. The
    # snippet's own module frame is always there, so a line is always found.
    number = 1
    tb = error.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == filename:
            number = tb.tb_lineno
        tb = tb.tb_next
    return number
