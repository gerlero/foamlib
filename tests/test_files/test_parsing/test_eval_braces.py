"""`#eval{ ... }` and `#eval { ... }` (the brace form of #eval)."""

from foamlib import loads


def test_eval_braces() -> None:
    assert loads(b"a 1; x #eval{ 2*$a };") == {"a": 1, "x": "#eval{ 2*$a }"}


def test_eval_braces_with_space() -> None:
    assert loads(b"a 1; y #eval { 2*$a };") == {"a": 1, "y": "#eval{ 2*$a }"}


def test_eval_quoted_unchanged() -> None:
    assert loads(b'a 1; z #eval "2*$a";') == {"a": 1, "z": ("#eval", '"2*$a"')}
