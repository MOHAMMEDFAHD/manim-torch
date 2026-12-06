from decimal import Decimal

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from manim_torch.core.format import DEFAULT_DIGITS, fmt


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (3.14159, "3.14"),
        (-0.000012345, "-1.23e-05"),
        (12345.678, "1.23e+04"),
        (9.996, "10"),
        (99.96, "100"),
        (9999.6, "1e+04"),
        (0.00099999, "0.001"),
        (0.0009, "9e-04"),
        (1.5, "1.5"),
        (1.0, "1"),
        (0.0, "0"),
        (-0.0, "0"),
        (0.1 + 0.2, "0.3"),
        (float("nan"), "nan"),
        (float("inf"), "inf"),
        (float("-inf"), "-inf"),
        (7, "7"),
        (-3, "-3"),
        (True, "True"),
        (False, "False"),
        (2 - 0.5j, "2-0.5i"),
        (1j, "0+1i"),
    ],
)
def test_known_values(value, text):
    assert fmt(value) == text


def test_digits_argument():
    assert fmt(3.14159, digits=1) == "3"
    assert fmt(3.14159, digits=5) == "3.1416"


def test_tensors_are_read_with_item():
    assert fmt(torch.tensor(2.5)) == "2.5"
    assert fmt(torch.tensor([7])) == "7"
    assert fmt(torch.tensor(True)) == "True"


def test_rejects_bad_input():
    with pytest.raises(ValueError, match="digits"):
        fmt(1.0, digits=0)
    with pytest.raises(ValueError, match="exactly one element"):
        fmt(torch.zeros(2))


@given(st.floats(allow_nan=False, allow_infinity=False, width=64))
def test_text_reads_back_within_display_precision(x):
    # Decimal, not float: 1.8e+308 is a correct display of 1.795e+308 but
    # overflows a float.
    back, exact = Decimal(fmt(x)), Decimal(x)
    assert x == 0 or abs(back - exact) <= abs(exact) * Decimal(10) ** (1 - DEFAULT_DIGITS)


@given(st.floats(allow_nan=False, allow_infinity=False, width=64))
def test_float_text_has_at_most_digits_significant_digits(x):
    mantissa = fmt(x).split("e")[0].lstrip("-")
    # Leading zeros never count; trailing zeros of a whole number (1000) do not either.
    digits = mantissa.replace(".", "").lstrip("0") if "." in mantissa else mantissa.strip("0")
    assert len(digits) <= DEFAULT_DIGITS


def test_one_digit_scientific_has_no_decimal_point():
    assert fmt(12345.0, digits=1) == "1e+04"
