"""Values that end with a dictionary, such as `#codeStream { ... };`."""

from pathlib import Path

import pytest

from foamlib import FoamFile, dumps, loads
from foamlib._files._parsing import ParsedFile
from foamlib.typing import Data

CODE_STREAM = b"""
    vertices #codeStream
    {
        codeInclude
        #{
            #include "pointField.H"
        #};
        code
        #{
            os << points;
        #};
    };
    scale 0.001;
"""


def test_code_stream() -> None:
    parsed = ParsedFile(CODE_STREAM)
    value = parsed[("vertices",)]
    assert isinstance(value, tuple)
    directive, dictionary = value
    assert directive == "#codeStream"
    assert isinstance(dictionary, dict)
    assert list(dictionary) == ["codeInclude", "code"]
    code = dictionary["code"]
    assert isinstance(code, str)
    assert code.startswith("#{")
    assert "os << points;" in code
    assert code.endswith("#}")
    assert parsed[("scale",)] == 0.001


@pytest.mark.parametrize(
    ("contents", "expected"),
    [
        (b"a b {c 1;};", ("b", {"c": 1})),
        (b"a b 2 c {d 1;};", (("b", 2, "c"), {"d": 1})),
        (b"a b {};", ("b", {})),
        (b"a b // comment\n{c 1;} /* comment */ ;", ("b", {"c": 1})),
        (b"a b {c d {e 1;}; f {g 2;}};", ("b", {"c": ("d", {"e": 1}), "f": {"g": 2}})),
        (b"a (b (c d {e 1;};));", ["b", [("c", ("d", {"e": 1}))]]),
        # Without a ";" after it, the dictionary belongs to the last word in the list
        (b"a (b c {d 1;} e {f 2;});", ["b", ("c", {"d": 1}), ("e", {"f": 2})]),
    ],
)
def test_read_and_write(contents: bytes, expected: Data) -> None:
    for start, end in ((b"", b""), (b"sub {", b"}")):
        parsed = ParsedFile(start + contents + b" z 3;" + end).as_dict()
        assert parsed == loads(start + contents + b" z 3;" + end)
        if start:
            parsed = parsed["sub"]
            assert isinstance(parsed, dict)
        assert parsed == {"a": expected, "z": 3}
        assert loads(dumps({"a": expected}, ensure_header=False)) == {"a": expected}


def test_edit(tmp_path: Path) -> None:
    path = tmp_path / "fvSchemes"
    path.write_text("""divSchemes
{
    default none;
    div(phi,Yi_h) Gauss multivariateSelection
    {
        h limitedLinear 1;
    };
    div(phi,K) Gauss linear;
}
""")
    file = FoamFile(path)
    assert file["divSchemes", "div(phi,Yi_h)"] == (
        ("Gauss", "multivariateSelection"),
        {"h": ("limitedLinear", 1)},
    )
    file["divSchemes", "div(phi,K)"] = ("Gauss", "upwind")
    file["divSchemes", "div(phi,Yi_h)"] = (
        ("Gauss", "multivariateSelection"),
        {"h": "upwind"},
    )
    assert (
        path.read_text()
        == """divSchemes
{
    default none;
    div(phi,Yi_h) Gauss multivariateSelection {h upwind;};
    div(phi,K) Gauss upwind;
}
"""
    )


def test_dictionary_must_come_last() -> None:
    with pytest.raises(TypeError):
        dumps({"a": ({"b": 1}, 2)})
    with pytest.raises(TypeError):
        dumps({"a": ("b", {"c": 1}, 2)})


def test_semicolon_after_dictionary_is_required() -> None:
    with pytest.raises(ValueError, match="parsing failed"):
        loads(b"a 1\nb {c 2;}\nd 3;")
