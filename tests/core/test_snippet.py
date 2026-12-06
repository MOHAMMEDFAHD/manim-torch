import copy

import pytest
import torch

from manim_torch.core.snippet import SnippetError, run_snippet


def test_output_is_what_the_code_prints():
    result = run_snippet(
        """
        import torch
        A = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
        x = torch.tensor([1.0, 1.0])
        print(A @ x)
        """
    )
    a = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
    assert result.stdout == f"{a @ torch.tensor([1.0, 1.0])}\n"
    assert result.lines[0] == "import torch"
    assert len(result.lines) == 4
    assert torch.equal(result.namespace["A"], a)


def test_blank_lines_inside_are_kept_and_ends_are_trimmed():
    result = run_snippet("\n\nx = 1\n\nprint(x)\n\n")
    assert result.lines == ("x = 1", "", "print(x)")
    assert result.stdout == "1\n"


def test_the_namespace_is_fresh():
    secret = 42  # noqa: F841
    with pytest.raises(SnippetError, match="NameError"):
        run_snippet("print(secret)")
    first = run_snippet("y = 1")
    assert "y" not in run_snippet("z = 2").namespace
    assert first.namespace["__name__"] == "__snippet__"


def test_errors_name_the_line():
    with pytest.raises(SnippetError, match=r"line 2: y = 1 / 0 raised ZeroDivisionError"):
        run_snippet("x = 1\ny = 1 / 0\n")
    with pytest.raises(SnippetError, match="line 2 of the snippet doesn't compile"):
        run_snippet("x = 1\ny = (\n")


def test_errors_raised_deeper_still_point_at_the_snippet_line():
    with pytest.raises(SnippetError, match=r"line 2: torch.ones\(2\) \+ torch.ones\(3\)"):
        run_snippet("import torch\ntorch.ones(2) + torch.ones(3)\n")


def test_an_error_inside_exec_points_at_the_exec_line():
    with pytest.raises(SnippetError, match=r"line 1: exec\('1 \+'\) raised SyntaxError"):
        run_snippet("exec('1 +')")


def test_empty_snippets_raise():
    with pytest.raises(ValueError, match="empty"):
        run_snippet("\n   \n")


def test_deep_copies_are_the_same_record():
    result = run_snippet("import torch\nx = torch.ones(2)")
    assert copy.deepcopy(result) is result
