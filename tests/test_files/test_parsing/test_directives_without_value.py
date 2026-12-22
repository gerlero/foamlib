"""Directives without an argument, such as `#else`, `#endif` and `#print`."""

from pathlib import Path

import pytest

from foamlib import FoamFile, dumps, loads


def test_conditional() -> None:
    parsed = loads(b"x steady;\n#ifeq ($x steady)\nb 1;\n#else\nc 2;\n#endif\nd 3;\n")
    assert parsed == {
        "x": "steady",
        "#ifeq": ["$x", "steady"],
        "b": 1,
        "#else": None,
        "c": 2,
        "#endif": None,
        "d": 3,
    }
    assert loads(dumps(parsed)) == parsed


@pytest.mark.parametrize(
    "directive",
    [
        "#else",
        "#endif",
        "#codeBlock",
        "#endCodeBlock",
        "#print",
        "#dump",
        "#exit",
    ],
)
@pytest.mark.parametrize("end", ["\n", " // comment\n", ";\n", " "])
def test_in_dictionary(directive: str, end: str) -> None:
    parsed = loads(f"RAS\n{{\n    model kEpsilon;\n    {directive}{end}    b 1;\n}}\n")
    assert parsed == {"RAS": {"model": "kEpsilon", directive: None, "b": 1}}
    assert loads(dumps(parsed)) == parsed


def test_edit_file(tmp_path: Path) -> None:
    path = tmp_path / "momentumTransport"
    path.write_text("RAS\n{\n    model kEpsilon;\n    #print // all\n}\n\nb 1;\n")

    file = FoamFile(path)
    assert file["RAS", "#print"] is None

    file["b"] = 2
    del file["RAS", "#print"]
    assert "// all" in path.read_text()
    assert file == {"RAS": {"model": "kEpsilon"}, "b": 2}
