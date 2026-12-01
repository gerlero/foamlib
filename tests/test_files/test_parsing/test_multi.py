import pytest
from multicollections import MultiDict

from foamlib import loads
from foamlib._files._parsing import ParsedFile

CONTENTS = b"""
#include "filename1"
subdict1 {
#include "filename2"
key value;
#include "filename3"
}
subdict2 {
#include "filename4"
key2 value2;
}
#include "filename5"
"""


def test_loads() -> None:
    parsed = loads(CONTENTS)
    assert isinstance(parsed, MultiDict)
    items = list(parsed.items())

    assert len(items) == 4
    assert items[0] == ("#include", '"filename1"')
    assert items[1][0] == "subdict1"
    assert isinstance(items[1][1], MultiDict)
    subdict1_items = list(items[1][1].items())
    assert len(subdict1_items) == 3
    assert subdict1_items[0] == ("#include", '"filename2"')
    assert subdict1_items[1] == ("key", "value")
    assert subdict1_items[2] == ("#include", '"filename3"')
    assert items[2][0] == "subdict2"
    assert isinstance(items[2][1], dict)
    subdict2_items = list(items[2][1].items())
    assert len(subdict2_items) == 2
    assert subdict2_items[0] == ("#include", '"filename4"')
    assert subdict2_items[1] == ("key2", "value2")
    assert items[3] == ("#include", '"filename5"')


def test_parsed_as_dict() -> None:
    parsed = ParsedFile(CONTENTS)
    d = parsed.as_dict()
    assert isinstance(d, MultiDict)
    items = list(d.items())
    assert len(items) == 4
    assert items[0] == ("#include", '"filename1"')
    assert items[1][0] == "subdict1"
    assert isinstance(items[1][1], MultiDict)
    subdict1_items = list(items[1][1].items())
    assert len(subdict1_items) == 3
    assert subdict1_items[0] == ("#include", '"filename2"')
    assert subdict1_items[1] == ("key", "value")
    assert subdict1_items[2] == ("#include", '"filename3"')
    assert items[2][0] == "subdict2"
    assert isinstance(items[2][1], dict)
    subdict2_items = list(items[2][1].items())
    assert len(subdict2_items) == 2
    assert subdict2_items[0] == ("#include", '"filename4"')
    assert subdict2_items[1] == ("key2", "value2")
    assert items[3] == ("#include", '"filename5"')


def test_parsed_mutation() -> None:
    parsed = ParsedFile(CONTENTS)
    parsed.add(("#include",), '"filename6"', b'"filename6"')
    assert len(list(parsed.getall(("#include",)))) == 3
    parsed.add(("key",), "value", b"value")
    with pytest.raises(AssertionError):
        parsed.add(("key",), "value", b"value")
    with pytest.raises(AssertionError):
        parsed.add(("subdict1",), "value", b"value")
    with pytest.raises(AssertionError):
        parsed.add(("#subdict1",), ..., b"{}")
    assert parsed.popone(("#include",)) == '"filename1"'
    assert list(parsed.getall(("#include",))) == ['"filename5"', '"filename6"']


def test_duplicate_subdict_overwritten_by_subdict() -> None:
    contents = b"""
    foo
    {
        #include "old"
        a 1;
        b 2;
        nested { x 10; }
    }
    foo
    {
        a 3;
    }
    """
    with pytest.warns(UserWarning, match="Duplicate non-directive file entry"):
        parsed = ParsedFile(contents)

    assert parsed[("foo", "a")] == 3
    assert ("foo", "b") not in parsed
    assert ("foo", "nested") not in parsed
    assert ("foo", "nested", "x") not in parsed
    assert ("foo", "#include") not in parsed
    assert parsed.as_dict() == {"foo": {"a": 3}}
    with pytest.warns(UserWarning, match="Duplicate non-directive file entry"):
        assert parsed.as_dict() == loads(contents)


def test_duplicate_subdict_overwritten_by_value() -> None:
    contents = b"""
    foo
    {
        a 1;
        b 2;
    }
    foo 42;
    """
    with pytest.warns(UserWarning, match="Duplicate non-directive file entry"):
        parsed = ParsedFile(contents)

    assert parsed[("foo",)] == 42
    assert ("foo", "a") not in parsed
    assert ("foo", "b") not in parsed
    assert parsed.as_dict() == {"foo": 42}
    with pytest.warns(UserWarning, match="Duplicate non-directive file entry"):
        assert parsed.as_dict() == loads(contents)


def test_duplicate_nested_subdict() -> None:
    contents = b"""
    outer
    {
        foo { a 1; }
        foo { b 2; }
    }
    """
    with pytest.warns(UserWarning, match="Duplicate non-directive file entry"):
        parsed = ParsedFile(contents)

    assert ("outer", "foo", "a") not in parsed
    assert parsed[("outer", "foo", "b")] == 2
    assert parsed.as_dict() == {"outer": {"foo": {"b": 2}}}
