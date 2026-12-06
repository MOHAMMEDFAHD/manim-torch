"""The single number formatter for everything manim-torch shows.

Every number that reaches the screen passes through :func:`fmt`. It is the
only place where a value computed by PyTorch may change on its way to the
screen, and the only change it makes is rounding for display.
"""

from __future__ import annotations

import math

import torch

__all__ = ["DEFAULT_DIGITS", "fmt"]

DEFAULT_DIGITS = 3
"""Significant digits used when no other number is given."""

_FIXED_MIN = 1e-3
_FIXED_MAX = 1e4

Number = bool | int | float | complex


def fmt(value: Number | torch.Tensor, digits: int = DEFAULT_DIGITS) -> str:
    """Return ``value`` as display text, rounded to ``digits`` significant digits.

    Integers and booleans are shown exactly. A real number between 0.001 and
    10000 in absolute value is written in fixed notation with trailing zeros
    removed; smaller or larger numbers use scientific notation. Complex numbers
    are written as ``a+bi``. A 0-d tensor (or a one-element tensor) is read
    with ``.item()`` first.

    Args:
        value: A Python number or a tensor with exactly one element.
        digits: Significant digits for real numbers, at least 1.

    Returns:
        The formatted text.

    Raises:
        ValueError: If ``digits`` is less than 1, or ``value`` is a tensor
            with more than one element.

    Example:
        >>> fmt(3.14159)
        '3.14'
        >>> fmt(torch.tensor(-0.000012345))
        '-1.23e-05'
        >>> fmt(2 - 0.5j)
        '2-0.5i'
    """
    if digits < 1:
        raise ValueError(f"digits must be at least 1, got {digits}")
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"fmt needs a tensor with exactly one element, got shape {tuple(value.shape)}"
            )
        value = value.item()
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, complex):
        real = _fmt_real(value.real, digits)
        imag = _fmt_real(abs(value.imag), digits)
        sign = "-" if math.copysign(1.0, value.imag) < 0 and value.imag != 0 else "+"
        return f"{real}{sign}{imag}i"
    return _fmt_real(float(value), digits)


def _fmt_real(x: float, digits: int) -> str:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0:
        return "0"
    # Round to the significant digits first, then choose the notation from the
    # rounded value, so 0.00099999 and 0.001 both read "0.001".
    rounded = float(f"{x:.{digits - 1}e}")
    if not _FIXED_MIN <= abs(rounded) < _FIXED_MAX:
        return _fmt_scientific(x, digits)
    decimals = max(digits - 1 - math.floor(math.log10(abs(rounded))), 0)
    text = f"{rounded:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _fmt_scientific(x: float, digits: int) -> str:
    mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent):+03d}"
