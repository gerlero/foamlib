"""A negated macro `-$h` (OpenFOAM reads the sign and the variable as one token)."""

from foamlib import loads


def test_negated_macro_in_list() -> None:
    assert loads(b"h 1; v (-$h 0 0);") == {"h": 1, "v": ["-$h", 0, 0]}


def test_negated_macro_value() -> None:
    assert loads(b"h 1; m -$h;") == {"h": 1, "m": "-$h"}


def test_negative_numbers_unchanged() -> None:
    assert loads(b"v (-1 -2.5 0);") == {"v": [-1, -2.5, 0]}
