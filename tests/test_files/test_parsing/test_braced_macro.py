"""`${var}`, `${VAR:-default}` and `${{ expr }}` macros (OpenFOAM ISstream::readVariable)."""

from foamlib import loads


def test_braced_macro() -> None:
    assert loads(b"a 1; b ${a};") == {"a": 1, "b": "${a}"}


def test_braced_macro_with_default() -> None:
    assert loads(b"c ${FOAM_API:-unset};") == {"c": "${FOAM_API:-unset}"}


def test_braced_macro_nested() -> None:
    assert loads(b"n ${_${FOAM_EXECUTABLE}};") == {"n": "${_${FOAM_EXECUTABLE}}"}


def test_inline_expression() -> None:
    assert loads(b"a 1; d ${{ 2*$a }};") == {"a": 1, "d": "${{ 2*$a }}"}


def test_braced_macro_in_list() -> None:
    assert loads(b"v (${a} 0 0);") == {"v": ["${a}", 0, 0]}
