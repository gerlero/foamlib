"""`#include "x";`: OpenFOAM accepts (and ignores) a trailing semicolon after a directive."""

from foamlib import loads


def test_include_with_semicolon() -> None:
    parsed = loads(b'a\n{\n    #include "meshQualityDict";\n    b 1;\n}\n')
    assert parsed == {"a": {"#include": '"meshQualityDict"', "b": 1}}


def test_top_level_include_with_semicolon() -> None:
    assert loads(b'#include "x";\nb 1;\n') == {"#include": '"x"', "b": 1}
