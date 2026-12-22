"""Long lists must be parsed in linear time."""

from typing import Any

import pytest

from foamlib import DimensionSet, loads
from foamlib._files._parsing import _parser


@pytest.mark.parametrize(
    "item",
    [
        "patch{i}",
        "cellLabels{i}",
        "6({i} 1 2 3 4 5)",
        "hex ({i} 1 2 3 4 5 6 7) (1 1 1) simpleGrading (1 1 1)",
    ],
)
def test_parsing_work_grows_linearly(
    monkeypatch: pytest.MonkeyPatch, item: str
) -> None:
    # Trying each item as "keyword value;" parsed the rest of the list every
    # time, so the number of entries parsed grew quadratically
    parsed_entries = 0
    parse_data_entry = _parser._parse_data_entry

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal parsed_entries
        parsed_entries += 1
        return parse_data_entry(*args, **kwargs)

    monkeypatch.setattr(_parser, "_parse_data_entry", counting)

    def work(n: int) -> int:
        nonlocal parsed_entries
        parsed_entries = 0
        loads(f"x ({' '.join(item.format(i=i) for i in range(n))});")
        return parsed_entries

    assert work(200) < 2.5 * work(100)


def test_items_are_parsed_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # The entries read while trying an item as "keyword value;" are kept as
    # the next items instead of being parsed again
    parsed_entries = 0
    parse_data_entry = _parser._parse_data_entry

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal parsed_entries
        parsed_entries += 1
        return parse_data_entry(*args, **kwargs)

    monkeypatch.setattr(_parser, "_parse_data_entry", counting)
    n = 100
    assert loads(f"x ({' '.join(f'patch{i}' for i in range(n))});") == {
        "x": [f"patch{i}" for i in range(n)]
    }
    assert parsed_entries <= n + 3


def test_kept_items_are_the_same_as_parsed_items() -> None:
    # A dimension set is a tuple, but it is one item
    assert loads("x ($v [0 1 0 0 0 0 0]);") == {"x": ["$v", DimensionSet(length=1)]}


def test_label_keywords_keep_their_value_parser() -> None:
    # After a failed "keyword value;" attempt, cellLabels still gets its own
    # (here binary) value parser
    contents = b"(plain cellLabels 1(\x07\x00\x00\x00);)"
    ret: Any = _parser._parse_list(contents, 0)
    assert ret[1] == len(contents)
    [plain, (keyword, labels)] = ret[0]
    assert (plain, keyword, labels.tolist()) == ("plain", "cellLabels", [7])

    # A failed faceLabels attempt does not stop the next item from being tried
    # as "keyword value;"
    contents = b"2(faceLabels 0 foo bar;)"
    assert _parser._parse_list(contents, 0) == (
        ["faceLabels", (0, ("foo", "bar"))],
        len(contents),
    )


def test_nested_numeric_keyword_entries_parse_linearly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed_entries = 0
    parse_data_entry = _parser._parse_data_entry

    def counting(*args: Any, **kwargs: Any) -> Any:
        nonlocal parsed_entries
        parsed_entries += 1
        return parse_data_entry(*args, **kwargs)

    monkeypatch.setattr(_parser, "_parse_data_entry", counting)

    def work(depth: int) -> int:
        nonlocal parsed_entries
        parsed_entries = 0
        loads("k (" + "1 1(" * depth + "a" + ");" * depth + ");")
        return parsed_entries

    assert work(14) < 2.5 * work(7)
