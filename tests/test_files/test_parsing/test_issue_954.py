"""An integer that follows another number is data, not the size prefix of the next list."""

import pytest

from foamlib import loads


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # blockMesh edges: the end vertex label happens to equal the point size
        (
            b"edges (arc 1 3 (0.1 0.2 0.3));",
            {"edges": ["arc", 1, 3, [0.1, 0.2, 0.3]]},
        ),
        (
            b"edges (project 0 1 (innerSphere));",
            {"edges": ["project", 0, 1, ["innerSphere"]]},
        ),
        # arc angle equal to the axis size
        (
            b"edges (arc 0 1 3 (0 0 1));",
            {"edges": ["arc", 0, 1, 3, [0, 0, 1]]},
        ),
        (
            b"edges (arc 1 // end vertex\n 3 (0.1 0.2 0.3));",
            {"edges": ["arc", 1, 3, [0.1, 0.2, 0.3]]},
        ),
        (
            b"edges (arc 1 /* end vertex */ 3 (0.1 0.2 0.3));",
            {"edges": ["arc", 1, 3, [0.1, 0.2, 0.3]]},
        ),
        # table dimensions
        (
            b"values 2 2 ((1 2) (3 4));",
            {"values": (2, 2, [[1, 2], [3, 4]])},
        ),
    ],
)
def test_integer_after_number_is_kept(text: bytes, expected: object) -> None:
    assert loads(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (b"inGroups 2(wall viewFactorWall);", {"inGroups": ["wall", "viewFactorWall"]}),
        (b"k a 2(b c);", {"k": ("a", ["b", "c"])}),
        (b"k (a 2(b c) d);", {"k": ["a", ["b", "c"], "d"]}),
        (b"k (List<word> 2(a b));", {"k": ["List<word>", ["a", "b"]]}),
        (b"k (3(1 2 3) 4(1 2 3 4));", {"k": [[1, 2, 3], [1, 2, 3, 4]]}),
        (b"k 2{a b;};", {"k": [("a", "b"), ("a", "b")]}),
        # "N{...}" is a uniform list, even right after a number
        (b"k 1 2{0};", {"k": (1, [0, 0])}),
        (b"k (1 2{0});", {"k": [1, [0, 0]]}),
        (b"k 1.5 2{0};", {"k": (1.5, [0, 0])}),
        (b"k (1.5 2{0});", {"k": [1.5, [0, 0]]}),
        # a quoted string is not a number, even if it contains "//"
        (b'k "1//2" 3(a b c);', {"k": ('"1//2"', ["a", "b", "c"])}),
        (b'k "12//34" 2(a b);', {"k": ('"12//34"', ["a", "b"])}),
        (b'k "1.5//x" 3(a b c);', {"k": ('"1.5//x"', ["a", "b", "c"])}),
        (b'k " 1//2" 3(a b c);', {"k": ('" 1//2"', ["a", "b", "c"])}),
        (b'k "1//2" 2{0};', {"k": ('"1//2"', [0, 0])}),
        (b"k /* 123 */ 3(a b c);", {"k": ["a", "b", "c"]}),
        (b"k // 123\n3(a b c);", {"k": ["a", "b", "c"]}),
        (b"k v1 3(a b c);", {"k": ("v1", ["a", "b", "c"])}),
        # numeric keyword entries inside lists keep size prefixes on their values
        (b"k (1 2(a b););", {"k": [(1, ["a", "b"])]}),
        (b"k 1(1 2(a b););", {"k": [(1, ["a", "b"])]}),
        (b"k 1{1 2(a b);};", {"k": [(1, ["a", "b"])]}),
        (b"k (1.5 2(a b););", {"k": [(1.5, ["a", "b"])]}),
        (b"k 1{1.5 2(a b);};", {"k": [(1.5, ["a", "b"])]}),
        (
            b"k (1 2(a b) 3(c d e););",
            {"k": [(1, (["a", "b"], ["c", "d", "e"]))]},
        ),
        (
            b"k 1{1 2(a b) 3(c d e);};",
            {"k": [(1, (["a", "b"], ["c", "d", "e"]))]},
        ),
        (b"k (1 2 3(a b c););", {"k": [(1, (2, 3, ["a", "b", "c"]))]}),
        (b"k 1{1 2 3(a b c);};", {"k": [(1, (2, 3, ["a", "b", "c"]))]}),
        (
            b"k (1 2(a b); 3 2(c d););",
            {"k": [(1, ["a", "b"]), (3, ["c", "d"])]},
        ),
        (b"k (1 0(););", {"k": [(1, [])]}),
        (b"k 1{1 0();};", {"k": [(1, [])]}),
        (b"k (1 2 2{a};);", {"k": [(1, (2, ["a", "a"]))]}),
        (b"k 1{1 2 2{a};};", {"k": [(1, (2, ["a", "a"]))]}),
        (b"k (1 1(1 2(a b);););", {"k": [(1, [(1, ["a", "b"])])]}),
        (b"k 1{1 1(1 2(a b););};", {"k": [(1, [(1, ["a", "b"])])]}),
    ],
)
def test_size_prefix_is_still_dropped(text: bytes, expected: object) -> None:
    assert loads(text) == expected
