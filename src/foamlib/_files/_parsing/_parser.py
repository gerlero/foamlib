import contextlib
import dataclasses
import math
import re
import sys
from types import EllipsisType
from typing import Literal, assert_never, overload
from warnings import warn

if sys.version_info >= (3, 15):
    from typing import TypeForm
else:
    from typing_extensions import TypeForm

import numpy as np
from multicollections import MultiDict

from foamlib._files._util import add_to_mapping
from foamlib._files.types import _NAMED_DIMENSIONS

from ...typing import (
    Data,
    DataEntry,
    Dict,
    Dimensioned,
    DimensionSet,
    Field,
    FileDict,
    KeywordEntry,
    List,
    StandaloneData,
    StandaloneDataEntry,
    SubDict,
    Tensor,
)
from .exceptions import FoamFileDecodeError

_IS_TOKEN_START = [False] * 256
for c in b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_#$./":
    _IS_TOKEN_START[c] = True

_IS_TOKEN_CONTINUATION = _IS_TOKEN_START.copy()
for c in b"0123456789._<>#$:+-*/|^%&=!":
    _IS_TOKEN_CONTINUATION[c] = True

_IS_WHITESPACE = [False] * 256
for c in b" \n\t\r\f\v":
    _IS_WHITESPACE[c] = True

_IS_WHITESPACE_NO_NEWLINE = _IS_WHITESPACE.copy()
_IS_WHITESPACE_NO_NEWLINE[ord(b"\n")] = False

_IS_POSSIBLE_FLOAT = [False] * 256
for c in b"0123456789.-+eEinfnatyINFNATY":
    _IS_POSSIBLE_FLOAT[c] = True

_IS_POSSIBLE_INTEGER = [False] * 256
for c in b"0123456789-+":
    _IS_POSSIBLE_INTEGER[c] = True

# The quantifiers are possessive ("++", "*+") so that a list that does not match
# is rejected in linear time, without trying every way to split a run of
# digits or whitespace
_COMMENTS = re.compile(rb"(?:(?:/\*(?:[^*]|\*(?!/))*+\*/)|(?://(?:\\\n|[^\n])*+))++")
_SKIP = re.compile(rb"(?:\s++|" + _COMMENTS.pattern + rb")++")
_POSSIBLE_FLOAT = re.compile(rb"[0-9.\-+einfatyEINFATY]++", re.ASCII)
_POSSIBLE_INTEGER = re.compile(rb"[0-9\-+]++", re.ASCII)


class ParseError(Exception):
    def __init__(
        self, contents: bytes | bytearray, pos: int, /, *, expected: str
    ) -> None:
        self._contents = contents
        self.pos = pos
        self._expected = expected
        super().__init__()

    def make_fatal(self) -> FoamFileDecodeError:
        return FoamFileDecodeError(self._contents, self.pos, expected=self._expected)


def _skip(
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    newline_ok: bool = True,
) -> int:
    is_whitespace = _IS_WHITESPACE if newline_ok else _IS_WHITESPACE_NO_NEWLINE

    with contextlib.suppress(IndexError):
        while True:
            while is_whitespace[contents[pos]]:
                pos += 1

            next1 = contents[pos]
            next2 = contents[pos + 1]

            if next1 == ord("/") and next2 == ord("/"):
                pos += 2
                while True:
                    if contents[pos] == ord("\n"):
                        if newline_ok:
                            pos += 1
                        break
                    if contents[pos] == ord("\\"):
                        with contextlib.suppress(IndexError):
                            if contents[pos + 1] == ord("\n"):
                                pos += 1
                        pos += 1
                        continue
                    pos += 1
                continue

            if next1 == ord("/") and next2 == ord("*"):
                if (pos := contents.find(b"*/", pos + 2)) == -1:
                    raise FoamFileDecodeError(
                        contents,
                        len(contents),
                        expected="*/",
                    )
                pos += 2
                continue
            break

    return pos


def _read_delimited(
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    begin: int,
    end: int,
) -> tuple[str, int]:
    """Read a raw delimited string, mirroring ``ISstream::readDelimited``."""
    start = pos
    depth = 0
    while pos < len(contents):
        char = contents[pos]
        if char == begin:
            depth += 1
        elif char == end:
            depth -= 1
            if depth <= 0:
                pos += 1
                break
        pos += 1
    if depth != 0:
        raise ParseError(contents, pos, expected=chr(end))
    return contents[start:pos].decode("ascii"), pos


def _expect(
    contents: bytes | bytearray, pos: int, expected: bytes | bytearray, /
) -> int:
    length = len(expected)
    if contents[pos : pos + length] != expected:
        raise ParseError(contents, pos, expected=repr(expected.decode("ascii")))

    return pos + length


def _parse_token(contents: bytes | bytearray, pos: int, /) -> tuple[str, int]:
    try:
        first = contents[pos]
    except IndexError:
        raise ParseError(contents, pos, expected="token") from None
    try:
        second = contents[pos + 1]
    except IndexError:
        second = None

    if first == ord(b"-") and second == ord(b"$"):
        # -$name: negated variable (primitiveEntry expands it with a leading '-')
        token, end = _parse_token(contents, pos + 1)
        return "-" + token, end

    if (first_ok := _IS_TOKEN_START[first]) and second is None:
        return contents[pos : pos + 1].decode("ascii"), pos + 1

    if first == ord(b"$") and second == ord(b"{"):
        # ${name}, ${name:-default}, ${{ expression }}: brace-delimited macro,
        # nesting allowed (ISstream::readVariable)
        body, end = _read_delimited(contents, pos + 1, begin=ord("{"), end=ord("}"))
        return "$" + body, end

    if first_ok and (first != ord(b"#") or second != ord(b"{")):
        end = pos + 1
        depth = 0
        char = contents[end]
        with contextlib.suppress(IndexError):
            while True:
                if (depth == 0 and _IS_TOKEN_CONTINUATION[char]) or (
                    depth > 0 and char not in b"()[]{}"
                ):
                    end += 1
                elif char == ord(b"(") or (
                    depth > 0 and char in (ord(b"["), ord(b"{"))
                ):
                    depth += 1
                    end += 1
                elif depth > 0 and char in (ord(b")"), ord(b"]"), ord(b"}")):
                    depth -= 1
                    end += 1
                else:
                    break
                char = contents[end]

        if depth != 0:
            raise ParseError(contents, pos, expected=")")

        try:
            token = contents[pos:end].decode("ascii")
        except UnicodeDecodeError:
            raise ParseError(contents, pos, expected="token") from None
        if token in ("#eval", "#calc"):
            # #eval{ expression } / #eval { expression }: brace-delimited argument
            peek = _skip(contents, end, newline_ok=True)
            if contents[peek : peek + 1] == b"{":
                body, end = _read_delimited(
                    contents, peek, begin=ord("{"), end=ord("}")
                )
                token = token + body
        return token, end

    if first == ord(b'"'):
        end = pos + 1
        with contextlib.suppress(IndexError):
            while True:
                char = contents[end]
                if char == ord(b"\\"):
                    end += 2
                elif char == ord(b'"'):
                    try:
                        return contents[pos : end + 1].decode(), end + 1
                    except UnicodeDecodeError:
                        raise ParseError(
                            contents, pos, expected="quoted string"
                        ) from None
                else:
                    end += 1

        raise ParseError(contents, pos, expected="end of quoted string")

    if first == ord(b"#") and second == ord(b"{"):
        if (end := contents.find(b"#}", pos + 2)) == -1:
            raise ParseError(contents, len(contents), expected="#}")
        try:
            return contents[pos : end + 2].decode(), end + 2
        except UnicodeDecodeError:
            raise ParseError(contents, pos, expected="token") from None

    raise ParseError(contents, pos, expected="token")


@overload
def _parse_number(
    contents: bytes | bytearray, pos: int, /, *, target: type[int]
) -> tuple[int, int]: ...


@overload
def _parse_number(
    contents: bytes | bytearray, pos: int, /, *, target: type[float]
) -> tuple[float, int]: ...


@overload
def _parse_number(
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    target: TypeForm[int | float] = int | float,
) -> tuple[int | float, int]: ...


def _parse_number(
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    target: TypeForm[int | float] = int | float,
) -> tuple[int | float, int]:
    is_numeric = _IS_POSSIBLE_INTEGER if target is int else _IS_POSSIBLE_FLOAT
    end = pos
    with contextlib.suppress(IndexError):
        while is_numeric[contents[end]]:
            end += 1

        if _IS_TOKEN_CONTINUATION[contents[end]]:
            raise ParseError(contents, pos, expected="number")

    if pos == end:
        raise ParseError(contents, pos, expected="number")

    chars = contents[pos:end]
    if target is not float:
        try:
            return int(chars), end
        except ValueError as e:
            if target is int:
                raise ParseError(contents, pos, expected="integer") from e
    try:
        return float(chars), end
    except ValueError as e:
        if target is float:
            raise ParseError(contents, pos, expected="float") from e
        raise ParseError(contents, pos, expected="number") from e


class _ASCIINumericListParser[DType: (float, int), *ElShape]:
    def __init__(self, *, dtype: type[DType], elshape: tuple[*ElShape]) -> None:
        self._dtype = dtype
        self._elshape: tuple[()] | tuple[int] = elshape  # ty: ignore[invalid-assignment]

        match self._elshape:
            case ():
                self._pattern = re.compile(
                    rb"(?:(?:"
                    + _SKIP.pattern
                    + rb")?(?:"
                    + _POSSIBLE_FLOAT.pattern
                    + rb"))*(?:"
                    + _SKIP.pattern
                    + rb")?\)"
                )
                self._uncommented_pattern = re.compile(
                    rb"(?:\s*+(?:" + _POSSIBLE_FLOAT.pattern + rb"))*+\s*+\)", re.ASCII
                )
            case (int() as dim,):
                self._pattern = re.compile(
                    rb"(?:(?:"
                    + _SKIP.pattern
                    + rb")?\("
                    + (rb"(?:" + _POSSIBLE_FLOAT.pattern + rb")" + _SKIP.pattern) * dim
                    + rb"\))*(?:"
                    + _SKIP.pattern
                    + rb")?\)"
                )
                self._uncommented_pattern = re.compile(
                    rb"(?:\s*+\("
                    + (rb"(?:" + _POSSIBLE_FLOAT.pattern + rb")\s*+") * dim
                    + rb"\)\s*+)*+\)",
                    re.ASCII,
                )
            case _:
                assert_never(self._elshape)

    @overload
    def __call__(
        self: "_ASCIINumericListParser[int, *ElShape]",
        contents: bytes | bytearray,
        pos: int,
        /,
        *,
        empty_ok: bool = ...,
    ) -> tuple[np.ndarray[tuple[int, *ElShape], np.dtype[np.int64]], int]: ...  # ty: ignore[invalid-type-arguments]

    @overload
    def __call__(
        self: "_ASCIINumericListParser[float, *ElShape]",
        contents: bytes | bytearray,
        pos: int,
        /,
        *,
        empty_ok: bool = ...,
    ) -> tuple[np.ndarray[tuple[int, *ElShape], np.dtype[np.float64]], int]: ...  # ty: ignore[invalid-type-arguments]

    def __call__(
        self,
        contents: bytes | bytearray,
        pos: int,
        /,
        *,
        empty_ok: bool = False,
    ) -> tuple[np.ndarray[tuple[int, *ElShape], np.dtype[np.float64 | np.int64]], int]:  # ty: ignore[invalid-type-arguments]
        try:
            count, pos = _parse_number(contents, pos, target=int)
        except ParseError:
            count = None
        else:
            if count < 0:
                raise ParseError(contents, pos, expected="non-negative list count")
            if count == 0 and not empty_ok:
                raise ParseError(contents, pos, expected="non-empty numeric list")
            pos = _skip(contents, pos)

        if count is not None and contents[pos : pos + 1] == b"{":
            pos += 1
            pos = _skip(contents, pos)

            if not self._elshape:
                value, pos = _parse_number(contents, pos, target=self._dtype)
                pos = _expect(contents, pos, b"}")
                return np.full((count,), value, dtype=self._dtype), pos

            pos = _expect(contents, pos, b"(")
            values = []
            for _ in range(self._elshape[0]):
                pos = _skip(contents, pos)
                value, pos = _parse_number(contents, pos, target=self._dtype)
                values.append(value)
            pos = _skip(contents, pos)
            pos = _expect(contents, pos, b")")
            pos = _expect(contents, pos, b"}")
            return np.full((count, *self._elshape), values, dtype=self._dtype), pos

        pos = _expect(contents, pos, b"(")
        if match := self._uncommented_pattern.match(contents, pos):
            data = contents[pos : match.end() - 1]
            pos = match.end()

        elif match := self._pattern.match(contents, pos):
            data = contents[pos : match.end() - 1]
            pos = match.end()
            data = _COMMENTS.sub(b" ", data)

        if not match:
            raise ParseError(
                contents,
                pos,
                expected=f"numeric list of type {self._dtype} and shape {self._elshape}",
            )

        if self._elshape:
            data = data.replace(b"(", b" ").replace(b")", b" ")

        try:
            data = data.decode("ascii")
        except UnicodeDecodeError as e:
            raise ParseError(
                contents,
                pos,
                expected=f"numeric list of type {self._dtype} and shape {self._elshape}",
            ) from e

        try:
            ret = np.fromstring(data, sep=" ", dtype=self._dtype)
        except ValueError as e:
            raise ParseError(
                contents,
                pos,
                expected=f"numeric list of type {self._dtype} and shape {self._elshape}",
            ) from e

        if self._elshape:
            try:
                ret = ret.reshape((-1, *self._elshape))
            except ValueError as e:
                raise ParseError(
                    contents,
                    pos,
                    expected=f"numeric list of type {self._dtype} and shape {self._elshape}",
                ) from e

        if count is None:
            if not empty_ok and len(ret) == 0:
                raise ParseError(contents, pos, expected="non-empty numeric list")
        elif len(ret) != count:
            raise ParseError(
                contents, pos, expected=f"{count} elements (got {len(ret)})"
            )

        return ret, pos


_parse_ascii_integer_list = _ASCIINumericListParser(dtype=int, elshape=())
_parse_ascii_float_list = _ASCIINumericListParser(dtype=float, elshape=())
_parse_ascii_vector_list = _ASCIINumericListParser(dtype=float, elshape=(3,))
_parse_ascii_symm_tensor_list = _ASCIINumericListParser(dtype=float, elshape=(6,))
_parse_ascii_tensor_list = _ASCIINumericListParser(dtype=float, elshape=(9,))


# Sizes can't start with 0 and labels can't be negative, so that a -1 can
# mark where each face opens
_UNCOMMENTED_FACES_LIKE_LIST = re.compile(
    rb"(?:\s*+[1-9][0-9]*+\s*+\(\s*+[0-9\s]*+\))*+\s*\)", re.ASCII
)
_FACES_LIKE_LIST = re.compile(
    rb"(?:(?:\s++|"
    + _COMMENTS.pattern
    + rb")*+[1-9][0-9]*+(?:\s++|"
    + _COMMENTS.pattern
    + rb")*+\((?:[0-9\s]++|"
    + _COMMENTS.pattern
    + rb")*+\))*+(?:\s++|"
    + _COMMENTS.pattern
    + rb")*+\)",
    re.ASCII,
)


def _parse_ascii_faces_like_list(
    contents: bytes | bytearray, pos: int, /
) -> tuple[
    list[np.ndarray[tuple[Literal[3, 4]], np.dtype[np.int64]]] | List,
    int,
]:
    """Parse a list of faces of any size, in one pass.

    Faces with 3 and 4 vertices only give arrays, as they always have.
    Otherwise each face is a list of ints, as the generic parser gives.
    """
    try:
        count, pos = _parse_number(contents, pos, target=int)
    except ParseError:
        count = None
    else:
        pos = _skip(contents, pos)

    pos = _expect(contents, pos, b"(")

    if match := _UNCOMMENTED_FACES_LIKE_LIST.match(contents, pos):
        data = bytes(contents[pos : match.end() - 1])
    elif match := _FACES_LIKE_LIST.match(contents, pos):
        data = _COMMENTS.sub(b" ", contents[pos : match.end() - 1])
    else:
        raise ParseError(contents, pos, expected="faces-like list")

    values = np.fromstring(
        data.replace(b"(", b" -1 ").replace(b")", b" ").decode("ascii"),
        sep=" ",
        dtype=int,
    )
    starts = np.flatnonzero(values == -1) + 1
    sizes = np.diff(starts, append=len(values) + 2) - 2

    # Each face must have as many vertices as its size says
    if (count is not None and len(sizes) != count) or not np.array_equal(
        values[starts - 2], sizes
    ):
        raise ParseError(contents, pos, expected="faces-like list")

    slices = map(slice, starts.tolist(), (starts + sizes).tolist())
    if ((sizes == 3) | (sizes == 4)).all():
        return list(map(values.__getitem__, slices)), match.end()
    return list(map(values.tolist().__getitem__, slices)), match.end()


@overload
def _parse_binary_numeric_list[
    T: (np.float64, np.float32, np.int64, np.int32, np.bool_),
](
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    dtype: type[T],
    elshape: tuple[()],
    empty_ok: bool = False,
) -> tuple[np.ndarray[tuple[int], np.dtype[T]], int]: ...


@overload
def _parse_binary_numeric_list[
    T: (np.float64, np.float32, np.int64, np.int32, np.bool_),
    N: int,
](
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    dtype: type[T],
    elshape: tuple[N],
    empty_ok: bool = False,
) -> tuple[np.ndarray[tuple[int, N], np.dtype[T]], int]: ...


def _parse_binary_numeric_list[
    T: (np.float64, np.float32, np.int64, np.int32, np.bool_),
    N: int,
](
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    dtype: type[T],
    elshape: tuple[()] | tuple[N],
    empty_ok: bool = False,
) -> tuple[np.ndarray[tuple[int] | tuple[int, N], np.dtype[T]], int]:
    count, pos = _parse_number(contents, pos, target=int)
    if count < 0:
        raise ParseError(contents, pos, expected="non-negative list count")
    if count == 0 and not empty_ok:
        raise ParseError(contents, pos, expected="non-empty numeric list")
    pos = _skip(contents, pos)
    pos = _expect(contents, pos, b"(")

    if elshape:
        (dim,) = elshape
        assert isinstance(dim, int)
        elsize = dim
    else:
        elsize = 1
    items = count * elsize
    end = pos + items * np.dtype(dtype).itemsize

    _ = _expect(contents, end, b")")

    ret = np.frombuffer(contents, dtype=dtype, count=items, offset=pos).copy()

    if elshape:
        try:
            ret = ret.reshape((-1, *elshape))
        except ValueError as e:
            raise ParseError(contents, pos, expected="binary numeric list") from e

    return ret, end + 1  # ty: ignore[invalid-explicit-return]


def _parse_tensor(contents: bytes | bytearray, pos: int, /) -> tuple[Tensor, int]:
    if contents[pos : pos + 1] == b"(":
        pos += 1
        values: list[float] = []
        for _ in range(9):
            pos = _skip(contents, pos)
            try:
                value, pos = _parse_number(contents, pos, target=float)
            except ParseError:
                break
            values.append(value)

        pos = _skip(contents, pos)
        pos = _expect(contents, pos, b")")

        if len(values) not in (3, 6, 9):
            raise ParseError(contents, pos, expected="3, 6, or 9 values for tensor")

        return np.array(values), pos

    try:
        return _parse_number(contents, pos, target=float)
    except ParseError as e:
        raise ParseError(contents, pos, expected="tensor") from e


def _parse_field(contents: bytes | bytearray, pos: int, /) -> tuple[Field, int]:
    token, pos = _parse_token(contents, pos)
    match token:
        case "uniform":
            pos = _skip(contents, pos)
            return _parse_tensor(contents, pos)

        case "nonuniform":
            pos = _skip(contents, pos)
            token, pos = _parse_token(contents, pos)

            match token:
                case "List<scalar>":
                    elshape = ()
                    pos = _skip(contents, pos)
                    with contextlib.suppress(ParseError):
                        return _parse_ascii_float_list(contents, pos, empty_ok=True)
                case "List<vector>":
                    elshape = (3,)
                    pos = _skip(contents, pos)
                    with contextlib.suppress(ParseError):
                        return _parse_ascii_vector_list(contents, pos, empty_ok=True)
                case "List<symmTensor>":
                    elshape = (6,)
                    pos = _skip(contents, pos)
                    with contextlib.suppress(ParseError):
                        return _parse_ascii_symm_tensor_list(
                            contents, pos, empty_ok=True
                        )
                case "List<tensor>":
                    elshape = (9,)
                    pos = _skip(contents, pos)
                    with contextlib.suppress(ParseError):
                        return _parse_ascii_tensor_list(contents, pos, empty_ok=True)
                case _:
                    raise ParseError(
                        contents,
                        pos,
                        expected="one of: List<scalar>, List<vector>, List<symmTensor>, or List<tensor>",
                    )

            with contextlib.suppress(ParseError):
                return _parse_binary_numeric_list(
                    contents, pos, dtype=np.float64, elshape=elshape, empty_ok=True
                )
            return _parse_binary_numeric_list(
                contents, pos, dtype=np.float32, elshape=elshape, empty_ok=True
            )

        case _:
            raise ParseError(contents, pos, expected="'uniform' or 'nonuniform'")


_PRIMITIVE_LIST_KEYWORDS = ("cellLabels", "faceLabels", "pointLabels", "flipMap")
_PRIMITIVE_LIST_KEYWORDS_BYTES = tuple(k.encode() for k in _PRIMITIVE_LIST_KEYWORDS)


def _is_number(entry: object, /) -> bool:
    return isinstance(entry, (int, float)) and not isinstance(entry, bool)


def _parse_list(
    contents: bytes | bytearray, pos: int, /
) -> tuple[list[DataEntry | KeywordEntry | Dict], int]:
    try:
        count, pos = _parse_number(contents, pos, target=int)
    except ParseError:
        count = None
    else:
        if count < 0:
            raise ParseError(contents, pos, expected="non-negative list count")
        pos = _skip(contents, pos)

    if contents[pos : pos + 1] == b"(":
        pos += 1
        ret: list[DataEntry | KeywordEntry | Dict] = []
        # Reading an item as "keyword value;" parses the items after it as the
        # value. If no ";" follows them, the attempt fails at the same position
        # for every item up to there, so it is not repeated (keeps this O(n)).
        no_semicolon_before = -1
        while count is None or len(ret) < count:
            pos = _skip(contents, pos)
            if count is None and contents[pos : pos + 1] == b")":
                pos += 1
                break

            # These keywords have their own value parser, so the position
            # where their attempt fails says nothing about the other items
            generic = True
            if contents.startswith(_PRIMITIVE_LIST_KEYWORDS_BYTES, pos):
                with contextlib.suppress(ParseError):
                    token, _ = _parse_token(contents, pos)
                    generic = token not in _PRIMITIVE_LIST_KEYWORDS

            after_number = bool(ret) and _is_number(ret[-1])

            if generic and pos < no_semicolon_before:
                item, pos = _parse_data_entry(contents, pos, after_number=after_number)
                after = _skip(contents, pos)
                if contents[after : after + 1] == b"{":
                    with contextlib.suppress(ParseError):
                        value, pos = _parse_dictionary(contents, after)
                        item = (item, value)
            else:
                item = None
                if contents[pos : pos + 1] == b"{":
                    with contextlib.suppress(ParseError):
                        item, pos = _parse_dictionary(contents, pos)
                if item is None:
                    # Try "keyword value;", parsing the keyword and the value
                    # only once
                    item, pos = _parse_data_entry(
                        contents, pos, after_number=after_number
                    )
                    value_pos = _skip(contents, pos)
                    if contents[value_pos : value_pos + 1] == b"{":
                        with contextlib.suppress(ParseError):
                            value, pos = _parse_dictionary(contents, value_pos)
                            item = (item, value)
                    else:
                        try:
                            value, end = _parse_data(
                                contents,
                                value_pos,
                                keyword=item if isinstance(item, str) else None,
                                after_number=_is_number(item),
                            )
                        except ParseError as e:
                            if generic:
                                no_semicolon_before = e.pos
                        else:
                            end = _skip(contents, end)
                            dictionary = None
                            if contents[end : end + 1] == b"{":
                                # Part of the value only if followed by ";"
                                with contextlib.suppress(ParseError):
                                    d, after = _parse_dictionary(contents, end)
                                    after = _skip(contents, after)
                                    if contents[after : after + 1] == b";":
                                        dictionary, end = d, after
                            if contents[end : end + 1] == b";":
                                if (
                                    _is_number(item)
                                    and isinstance(value, tuple)
                                    and not isinstance(value, DimensionSet)
                                    and isinstance(value[0], int)
                                    and not isinstance(value[0], bool)
                                    and value[0] >= 0
                                    and isinstance(value[1], list)
                                    and len(value[1]) == value[0]
                                ):
                                    # `item` is the keyword of a keyword entry,
                                    # not a preceding number in the value, so a
                                    # matching leading `N(...)` size prefix is
                                    # dropped without reparsing the value.
                                    _, num_end = _parse_number(
                                        contents, value_pos, target=int
                                    )
                                    after_num = _skip(contents, num_end)
                                    if contents[after_num : after_num + 1] == b"(":
                                        value = (
                                            value[1]
                                            if len(value) == 2
                                            else (value[1], value[2], *value[3:])
                                        )
                                item = (
                                    (item, value)
                                    if dictionary is None
                                    else (item, (value, dictionary))
                                )
                                pos = end + 1
                            elif generic:
                                no_semicolon_before = end
                                # No ";", so the entries parsed as the value
                                # are the next items of the list. Keep them
                                # instead of parsing them again, unless
                                # parsing them as items could give something
                                # else: they'd go past the count, one is a
                                # keyword with its own value parser, or the
                                # last one is followed by a dictionary.
                                # (a dimension set is a tuple, but one entry)
                                entries = (
                                    list(value)
                                    if isinstance(value, tuple)
                                    and not isinstance(value, DimensionSet)
                                    else [value]
                                )
                                if (
                                    (
                                        count is None
                                        or len(ret) + 1 + len(entries) <= count
                                    )
                                    and not any(
                                        isinstance(entry, str)
                                        and entry in _PRIMITIVE_LIST_KEYWORDS
                                        for entry in entries
                                    )
                                    and contents[end : end + 1] != b"{"
                                ):
                                    ret.append(item)
                                    ret.extend(entries[:-1])
                                    item = entries[-1]
                                    pos = end

            ret.append(item)

        if count is not None:
            pos = _skip(contents, pos)
            pos = _expect(contents, pos, b")")

    elif count is not None and contents[pos : pos + 1] == b"{":
        pos += 1
        pos = _skip(contents, pos)
        item: DataEntry | KeywordEntry | Dict
        try:
            item, pos = _parse_dictionary(contents, pos)
        except ParseError:
            try:
                item, pos = _parse_keyword_entry(contents, pos)
            except ParseError:
                item, pos = _parse_data_entry(contents, pos)
        pos = _skip(contents, pos)
        pos = _expect(contents, pos, b"}")

        ret: list[DataEntry | KeywordEntry | Dict] = [item]
        ret *= count

    else:
        raise ParseError(contents, pos, expected="list")

    return ret, pos


def _parse_primitive_list(
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    dtype: type[int] | type[bool],
) -> tuple[np.ndarray[tuple[int], np.dtype[np.int32 | np.int64 | np.bool_]], int]:
    # Empty binary lists may omit the parentheses entirely.
    with contextlib.suppress(ParseError):
        count, end = _parse_number(contents, pos, target=int)
        end = _skip(contents, end)
        if count == 0 and contents[end : end + 1] not in (b"(", b"{"):
            return np.empty(0, dtype=dtype), end

    with contextlib.suppress(ParseError):
        values, end = _parse_ascii_integer_list(contents, pos, empty_ok=True)
        if dtype is int:
            return values, end
        if np.isin(values, (0, 1)).all():
            return values.astype(bool), end

    if dtype is bool:
        with contextlib.suppress(ParseError):
            values, end = _parse_list(contents, pos)
            if all(
                isinstance(value, (int, bool)) and value in (0, 1) for value in values
            ):
                return np.array(values, dtype=bool), end

    result = None
    for binary_dtype in (np.int32, np.int64) if dtype is int else (np.bool_,):
        with contextlib.suppress(ParseError):
            candidate = _parse_binary_numeric_list(
                contents, pos, dtype=binary_dtype, elshape=(), empty_ok=True
            )
            if binary_dtype is np.bool_ and np.any(candidate[0].view(np.uint8) > 1):
                continue
            # Prefer 32-bit labels when followed by a value terminator, rather
            # than mistaking following entries for part of a 64-bit payload.
            with contextlib.suppress(FoamFileDecodeError):
                end = _skip(contents, candidate[1])
                if contents[end : end + 1] in (b"", b";", b")", b"}"):
                    while contents[end : end + 1] in (b";", b")", b"}"):
                        end = _skip(contents, end + 1)
                    # Bytes inside a 64-bit label can resemble comment starts.
                    # Such comments must not swallow the remaining raw payload.
                    if b"\0" not in contents[candidate[1] : end] and (
                        end == len(contents)
                        or _IS_TOKEN_START[contents[end]]
                        or contents[end] in b'"([0123456789-+'
                    ):
                        return candidate
            # A ')' byte inside a label may also match the shorter candidate.
            if result is None or candidate[1] > result[1]:
                result = candidate

    if result is None:
        raise ParseError(contents, pos, expected=f"list of {dtype.__name__} values")
    return result


def _parse_typed_list(
    contents: bytes | bytearray, pos: int, /
) -> tuple[np.ndarray[tuple[int], np.dtype[np.int32 | np.int64 | np.bool_]], int]:
    token, pos = _parse_token(contents, pos)
    match token:
        case "List<label>":
            dtype = int
        case "List<bool>":
            dtype = bool
        case _:
            raise ParseError(contents, pos, expected="List<label> or List<bool>")
    pos = _skip(contents, pos)
    return _parse_primitive_list(contents, pos, dtype=dtype)


_UNIT_SYMBOLS: dict[str, tuple[int, int, int, int, int, int, int]] = {
    # Default SI unit set (OpenFOAM etc/controlDict, DimensionSets/SICoeffs)
    "kg": (1, 0, 0, 0, 0, 0, 0),
    "m": (0, 1, 0, 0, 0, 0, 0),
    "s": (0, 0, 1, 0, 0, 0, 0),
    "K": (0, 0, 0, 1, 0, 0, 0),
    "mol": (0, 0, 0, 0, 1, 0, 0),
    "A": (0, 0, 0, 0, 0, 1, 0),
    "Cd": (0, 0, 0, 0, 0, 0, 1),
    "Hz": (0, 0, -1, 0, 0, 0, 0),
    "N": (1, 1, -2, 0, 0, 0, 0),
    "Pa": (1, -1, -2, 0, 0, 0, 0),
    "J": (1, 2, -2, 0, 0, 0, 0),
    "W": (1, 2, -3, 0, 0, 0, 0),
    "area": (0, 2, 0, 0, 0, 0, 0),
    "volume": (0, 3, 0, 0, 0, 0, 0),
    "density": (1, -3, 0, 0, 0, 0, 0),
    "acceleration": (0, 1, -2, 0, 0, 0, 0),
    "kinematicPressure": (0, 2, -2, 0, 0, 0, 0),
    "cm": (0, 1, 0, 0, 0, 0, 0),
    "mm": (0, 1, 0, 0, 0, 0, 0),
    "km": (0, 1, 0, 0, 0, 0, 0),
}

_UNIT_MULTIPLIERS: dict[str, float] = {
    # Scaled units: the only SICoeffs entries whose multiplier is not 1
    "cm": 1e-2,
    "mm": 1e-3,
    "km": 1e3,
}

# dimensionSet::smallExponent
_SMALL_EXPONENT = math.sqrt(sys.float_info.epsilon)

# Characters rejected by symbols::tokeniser::valid(), i.e. that end a unit symbol
_SYMBOL_SEPARATORS = "\"'/;:{}()[]^* \t\n\r\f\v"
_SYMBOL_OPERATORS = "*/^()"

_MULTIPLY_PRIORITY = 2
_POWER_PRIORITY = 3

_SymbolToken = tuple[str, str | float]


class _SymbolTokenizer:
    """Token stream for a symbolic dimension set (``symbols::tokeniser``)."""

    def __init__(self, contents: bytes | bytearray, pos: int, first: str, /) -> None:
        self.contents = contents
        self.pos = pos
        self._pending: list[_SymbolToken] = []
        self._split(first)

    def _split(self, word: str, /) -> None:
        """Break a word into unit symbols, numbers and operators."""
        start = 0
        for i, char in enumerate(word):
            if char in _SYMBOL_SEPARATORS:
                if i > start:
                    self._push(word[start:i])
                if not char.isspace():
                    self._pending.append(("punctuation", char))
                start = i + 1
        if start < len(word):
            self._push(word[start:])

    def _push(self, word: str, /) -> None:
        if word[0].isdigit() or word[0] == "-":
            try:
                number: int | float = int(word)
            except ValueError:
                try:
                    number = float(word)
                except ValueError:
                    raise FoamFileDecodeError(
                        self.contents, self.pos, expected=f"a number (got {word!r})"
                    ) from None
            self._pending.append(("number", number))
        else:
            self._pending.append(("symbol", word))

    def next(self) -> _SymbolToken | None:
        """Return the next token, or None at the end of the dimension set."""
        while not self._pending:
            self.pos = _skip(self.contents, self.pos)
            char = self.contents[self.pos : self.pos + 1].decode("ascii", "replace")
            if char in ("", "]"):
                return None
            if char in _SYMBOL_OPERATORS:
                self.pos += 1
                return ("punctuation", char)
            word, self.pos = _parse_token(self.contents, self.pos)
            self._split(word)
        return self._pending.pop(0)

    def put_back(self, token: _SymbolToken, /) -> None:
        self._pending.insert(0, token)


def _parse_unit_symbols(
    tokenizer: _SymbolTokenizer,
    last_priority: int = 0,
    /,
) -> tuple[list[float], float]:
    """Evaluate a symbolic dimension expression (``symbols::parseNoBegin``).

    Returns the dimension exponents and the scale multiplier of the units used.
    """
    exponents: list[float] = [0] * 7
    multiplier = 1.0
    have_symbol = False

    token = tokenizer.next()
    while token is not None:
        kind, value = token

        if kind == "symbol":
            assert isinstance(value, str)
            try:
                dims = _UNIT_SYMBOLS[value]
            except KeyError:
                raise FoamFileDecodeError(
                    tokenizer.contents,
                    tokenizer.pos,
                    expected=f"known dimensions name or unit symbol (got {value!r})",
                ) from None
            exponents = [e + d for e, d in zip(exponents, dims)]
            multiplier *= _UNIT_MULTIPLIERS.get(value, 1.0)
            have_symbol = True

        elif value == "(":
            sub_exponents, sub_multiplier = _parse_unit_symbols(tokenizer)
            if tokenizer.next() != ("punctuation", ")"):
                raise FoamFileDecodeError(
                    tokenizer.contents, tokenizer.pos, expected=")"
                )
            exponents = [e + s for e, s in zip(exponents, sub_exponents)]
            multiplier *= sub_multiplier
            have_symbol = True

        elif value == ")":
            tokenizer.put_back(token)
            break

        elif value in ("*", "/"):
            if _MULTIPLY_PRIORITY <= last_priority:
                tokenizer.put_back(token)
                break
            sub_exponents, sub_multiplier = _parse_unit_symbols(
                tokenizer, _MULTIPLY_PRIORITY
            )
            sign = 1 if value == "*" else -1
            exponents = [e + sign * s for e, s in zip(exponents, sub_exponents)]
            multiplier *= sub_multiplier**sign
            have_symbol = False

        elif value == "^":
            if _POWER_PRIORITY <= last_priority:
                tokenizer.put_back(token)
                break
            exponent = tokenizer.next()
            if exponent is None or exponent[0] != "number":
                raise FoamFileDecodeError(
                    tokenizer.contents, tokenizer.pos, expected="an exponent after '^'"
                )
            power = exponent[1]
            assert not isinstance(power, str)
            exponents = [e * power for e in exponents]
            try:
                multiplier **= power
            except OverflowError:
                raise FoamFileDecodeError(
                    tokenizer.contents, tokenizer.pos, expected="a finite unit scale"
                ) from None
            have_symbol = True

        else:
            raise FoamFileDecodeError(
                tokenizer.contents,
                tokenizer.pos,
                expected=f"a unit symbol or operator (got {value!r})",
            )

        token = tokenizer.next()
        if have_symbol and token is not None and token[0] != "punctuation":
            # Consecutive symbols are multiplied
            tokenizer.put_back(token)
            token = ("punctuation", "*")

    return exponents, multiplier


def _parse_dimensions_and_multiplier(
    contents: bytes | bytearray, pos: int, /
) -> tuple[DimensionSet, float, int]:
    pos = _expect(contents, pos, b"[")
    pos = _skip(contents, pos)

    multiplier = 1.0

    if contents[pos : pos + 1] == b"]":
        pos += 1
        return DimensionSet(), multiplier, pos

    try:
        first_dim, pos = _parse_number(contents, pos)
    except ParseError:
        try:
            name, pos = _parse_token(contents, pos)
        except ParseError:
            if contents[pos : pos + 1] != b"(":
                raise
            name = ""
        try:
            ret = _NAMED_DIMENSIONS[name]
            assert isinstance(ret, DimensionSet)
        except KeyError:
            tokenizer = _SymbolTokenizer(contents, pos, name)
            exponents, multiplier = _parse_unit_symbols(tokenizer)
            if tokenizer.next() is not None:
                raise FoamFileDecodeError(contents, tokenizer.pos, expected="]")
            ret = DimensionSet(*exponents)
            pos = tokenizer.pos
    else:
        dims = [first_dim]
        for _ in range(6):
            pos = _skip(contents, pos)
            if contents[pos : pos + 1] == b"]":
                break
            try:
                dim, pos = _parse_number(contents, pos)
            except ParseError:
                break
            dims.append(dim)
        if len(dims) not in (5, 7):
            raise FoamFileDecodeError(
                contents,
                pos,
                expected=f"5 or 7 dimensions (got {len(dims)})",
            )
        dims.extend([0] * (7 - len(dims)))
        ret = DimensionSet(*dims)

    pos = _skip(contents, pos)
    pos = _expect(contents, pos, b"]")

    return ret, multiplier, pos


def _parse_dimensions(
    contents: bytes | bytearray, pos: int, /
) -> tuple[DimensionSet, int]:
    ret, multiplier, pos = _parse_dimensions_and_multiplier(contents, pos)

    if abs(multiplier - 1.0) > _SMALL_EXPONENT:
        # operator>>(Istream&, dimensionSet&): scaled units are only meaningful
        # where the multiplier can be applied to a value
        raise FoamFileDecodeError(
            contents,
            pos,
            expected="unscaled units (scaled units are only allowed in a"
            " dimensioned value)",
        )

    return ret, pos


def _parse_dimensioned(
    contents: bytes | bytearray, pos: int, /
) -> tuple[Dimensioned, int]:
    try:
        name, pos = _parse_token(contents, pos)
    except ParseError:
        name = None
    else:
        pos = _skip(contents, pos)
    dimensions, multiplier, pos = _parse_dimensions_and_multiplier(contents, pos)
    pos = _skip(contents, pos)
    value, pos = _parse_tensor(contents, pos)

    if abs(multiplier - 1.0) > _SMALL_EXPONENT:
        # dimensioned<Type>::initialise: the value is given in the units read
        value = value * multiplier

    return Dimensioned(value, dimensions, name), pos


def _parse_switch(contents: bytes | bytearray, pos: int, /) -> tuple[bool, int]:
    token, pos = _parse_token(contents, pos)
    match token:
        case "yes" | "true" | "on":
            return True, pos
        case "no" | "false" | "off":
            return False, pos
        case _:
            raise ParseError(contents, pos, expected="switch value")


def _parse_keyword_entry(
    contents: bytes | bytearray, pos: int, /
) -> tuple[KeywordEntry, int]:
    keyword, pos = _parse_data_entry(contents, pos)
    pos = _skip(contents, pos)
    try:
        value, pos = _parse_dictionary(contents, pos)
    except ParseError:
        value, pos = _parse_entry_data(
            contents, pos, keyword=keyword if isinstance(keyword, str) else None
        )
        pos = _skip(contents, pos)
        pos = _expect(contents, pos, b";")

    return (keyword, value), pos


def _parse_dictionary(contents: bytes | bytearray, pos: int, /) -> tuple[Dict, int]:
    pos = _expect(contents, pos, b"{")

    ret: Dict = {}
    while True:
        pos = _skip(contents, pos)
        if contents[pos : pos + 1] == b"}":
            pos += 1
            break
        if contents[pos : pos + 1] == b";":
            pos = _skip(contents, pos + 1)
            continue

        keyword, pos = _parse_token(contents, pos)

        if keyword.startswith("#"):
            raise FoamFileDecodeError(
                contents,
                pos,
                expected=f"keyword not starting with # (got {keyword!r})",
            )

        if keyword in ret:
            warn(
                f"Duplicate dictionary entry for keyword: {keyword!r} at position {pos}. Only the last entry will be retained.",
                stacklevel=2,
            )
            del ret[keyword]

        pos = _skip(contents, pos)

        try:
            value, pos = _parse_dictionary(contents, pos)
        except ParseError:
            value, pos = _parse_entry_data(contents, pos, keyword=keyword)
            pos = _skip(contents, pos)
            pos = _expect(contents, pos, b";")

        ret[keyword] = value

    return ret, pos


def _parse_data_entry(
    contents: bytes | bytearray, pos: int, /, *, after_number: bool = False
) -> tuple[DataEntry, int]:
    # Only try the parsers that can accept an entry starting with this byte
    # (in the same order as trying them all)
    first = contents[pos : pos + 1]

    if first == b"(":
        with contextlib.suppress(ParseError):
            return _parse_list(contents, pos)

    elif first and first in b"0123456789+-":
        with contextlib.suppress(ParseError):
            number, end = _parse_number(contents, pos)
            if isinstance(number, int) and number >= 0:
                # May be the count of a list. An integer right after a number
                # is data, such as the end vertex in "arc 1 3 (0 0 1)", but
                # "N{...}" is always a uniform list.
                after = _skip(contents, end)
                if contents[after : after + 1] == b"{" or (
                    not after_number and contents[after : after + 1] == b"("
                ):
                    with contextlib.suppress(ParseError):
                        return _parse_list(contents, pos)
            return number, end

    elif first == b"[":
        with contextlib.suppress(ParseError):
            return _parse_dimensioned(contents, pos)
        with contextlib.suppress(ParseError):
            return _parse_dimensions(contents, pos)

    elif first:
        if contents.startswith((b"uniform", b"nonuniform"), pos):
            with contextlib.suppress(ParseError):
                return _parse_field(contents, pos)
        elif contents.startswith(b"List<", pos):
            with contextlib.suppress(ParseError):
                return _parse_typed_list(contents, pos)

        try:
            token, end = _parse_token(contents, pos)
        except ParseError:
            token = None
        else:
            after = _skip(contents, end)
            if contents[after : after + 1] == b"[":
                with contextlib.suppress(ParseError):
                    return _parse_dimensioned(contents, pos)

        if _IS_POSSIBLE_FLOAT[first[0]]:
            with contextlib.suppress(ParseError):
                return _parse_number(contents, pos)

        match token:
            case "yes" | "true" | "on":
                return True, end
            case "no" | "false" | "off":
                return False, end
            case str():
                return token, end

    return _parse_token(contents, pos)


def _parse_data(
    contents: bytes | bytearray,
    pos: int,
    /,
    *,
    keyword: str | None = None,
    after_number: bool = False,
) -> tuple[DataEntry | tuple[DataEntry, DataEntry, *tuple[DataEntry, ...]], int]:
    if keyword in _PRIMITIVE_LIST_KEYWORDS:
        with contextlib.suppress(ParseError):
            return _parse_primitive_list(
                contents, pos, dtype=bool if keyword == "flipMap" else int
            )

    entry, pos = _parse_data_entry(contents, pos, after_number=after_number)
    entries: list[DataEntry] = [entry]

    while True:
        pos = _skip(contents, pos)
        try:
            entry, pos = _parse_data_entry(
                contents, pos, after_number=_is_number(entries[-1])
            )
        except ParseError:
            break
        entries.append(entry)

    if len(entries) == 1:
        return entries[0], pos

    return tuple(entries), pos  # ty: ignore[invalid-explicit-return]


def _parse_entry_data(
    contents: bytes | bytearray, pos: int, /, *, keyword: str | None = None
) -> tuple[Data, int]:
    """Parse the value of an entry, which can end with a dictionary."""
    value, pos = _parse_data(contents, pos, keyword=keyword)

    if contents[pos : pos + 1] == b"{":
        # e.g. "#codeStream { ... };" (primitiveEntry::read reads up to the ";")
        with contextlib.suppress(ParseError):
            dictionary, pos = _parse_dictionary(contents, pos)
            return (value, dictionary), _skip(contents, pos)

    return value, pos


def _parse_subdictionary(
    contents: bytes | bytearray, pos: int, /
) -> tuple[SubDict, int]:
    pos = _expect(contents, pos, b"{")

    ret: SubDict = {}
    while True:
        pos = _skip(contents, pos)
        if contents[pos : pos + 1] == b"}":
            pos += 1
            break
        if contents[pos : pos + 1] == b";":
            pos = _skip(contents, pos + 1)
            continue

        keyword, pos = _parse_token(contents, pos)

        pos = _skip(contents, pos)

        if keyword.startswith("#"):
            value, pos = _parse_data_entry(contents, pos)
            value, pos = _parse_directive_value(contents, keyword, value, pos)
        else:
            try:
                value, pos = _parse_subdictionary(contents, pos)
            except ParseError:
                if keyword.startswith("$"):
                    # A '$' entry is replaced by the entry it refers to and takes no value
                    # (what follows is the next entry, as in OpenFOAM's entry::New)
                    value = None
                    if contents[pos : pos + 1] == b";":
                        pos += 1
                else:
                    try:
                        value, pos = _parse_entry_data(contents, pos, keyword=keyword)
                    except ParseError:
                        value = None
                    pos = _expect(contents, pos, b";")

        if keyword in ret and not keyword.startswith("#"):
            warn(
                f"Duplicate non-directive dictionary entry for keyword: {keyword!r} at position {pos}. Only the last entry will be retained.",
                stacklevel=2,
            )
            del ret[keyword]
            ret[keyword] = value
        else:
            ret = add_to_mapping(ret, keyword, value)

    return ret, pos


def _parse_directive_value(
    contents: bytes | bytearray,
    keyword: str,
    value: Data,
    pos: int,
    /,
) -> tuple[Data, int]:
    """Parse a directive value, allowing ``#includeFunc`` arguments on the next line."""
    if keyword == "#includeFunc" and isinstance(value, str) and "(" not in value:
        # Optional arguments may start on the next line
        # (functionEntry::readFuncNameArgs)
        peek = _skip(contents, pos, newline_ok=True)
        if contents[peek : peek + 1] == b"(":
            args, pos = _read_delimited(contents, peek, begin=ord("("), end=ord(")"))
            value = value + " ".join(args.split())
            return value, pos
    pos = _skip(contents, pos, newline_ok=False)
    if contents[pos : pos + 1] == b";":
        # '#include "file";' is accepted by OpenFOAM: the stray ';' is skipped
        pos = _skip(contents, pos + 1, newline_ok=False)
    if pos < len(contents):
        pos = _expect(contents, pos, b"\n")
    return value, pos


def _parse_standalone_data_entry(
    contents: bytes | bytearray, pos: int, /
) -> tuple[StandaloneDataEntry, int]:
    with contextlib.suppress(ParseError):
        return _parse_ascii_integer_list(contents, pos)
    with contextlib.suppress(ParseError):
        return _parse_ascii_float_list(contents, pos)
    with contextlib.suppress(ParseError):
        return _parse_ascii_vector_list(contents, pos)
    with contextlib.suppress(ParseError):
        return _parse_ascii_faces_like_list(contents, pos)

    try:
        entry1, pos1 = _parse_data_entry(contents, pos)
    except (ParseError, FoamFileDecodeError, UnicodeDecodeError):
        pos1 = None

    pos2: int | None = None
    for binary_dtype, binary_elshape in (
        (np.int32, ()),
        (np.float64, ()),
        (np.float64, (3,)),
    ):
        with contextlib.suppress(ParseError):
            entry_candidate, pos_candidate = _parse_binary_numeric_list(
                contents,
                pos,
                dtype=binary_dtype,
                elshape=binary_elshape,
            )
            # Always keep the result that advances the furthest: binary float64 data
            # consumes count*8 bytes while int32 would only consume count*4 bytes for
            # the same count, so float64 will always win when the data is truly float64.
            # The int32 parser can accidentally succeed if the ) byte (0x29) happens to
            # appear at position count*4 within the float64 binary data.
            if pos2 is None or pos_candidate > pos2:
                entry2 = entry_candidate
                pos2 = pos_candidate

    match pos1, pos2:
        case None, None:
            raise ParseError(contents, pos, expected="standalone data entry")
        case _, None:
            assert pos1 is not None
            return entry1, pos1
        case None, _:
            assert pos2 is not None
            return entry2, pos2  # ty: ignore[invalid-explicit-return]
        case _ if pos1 >= pos2:  # ty: ignore[unsupported-operator]
            assert pos1 is not None
            assert pos2 is not None
            return entry1, pos1
        case _:
            assert pos1 is not None
            assert pos2 is not None
            return entry2, pos2  # ty: ignore[invalid-explicit-return]


def _parse_standalone_data(
    contents: bytes | bytearray, pos: int, /
) -> tuple[StandaloneData, int]:
    entry, pos = _parse_standalone_data_entry(contents, pos)
    entries: list[StandaloneDataEntry] = [entry]

    while True:
        pos = _skip(contents, pos)
        try:
            entry, pos = _parse_standalone_data_entry(contents, pos)
        except ParseError:
            break
        entries.append(entry)

    if len(entries) == 1:
        return entries[0], pos

    return tuple(entries), pos  # ty: ignore[invalid-explicit-return]


def _parse_file(contents: bytes | bytearray, pos: int = 0, /) -> tuple[FileDict, int]:
    ret: FileDict = {}

    while True:
        pos = _skip(contents, pos)
        if pos >= len(contents):
            break
        if contents[pos : pos + 1] == b";":
            # Discard spurious statement terminators (entry::getKeyword)
            pos += 1
            continue
        if contents[pos : pos + 1] == b"}":
            # A stray top-level block close ends the read (dictionary::read)
            return ret, len(contents)

        try:
            keyword, new_pos = _parse_token(contents, pos)

            new_pos = _skip(contents, new_pos)

            if keyword.startswith("#"):
                value, new_pos = _parse_data_entry(contents, new_pos)
                value, new_pos = _parse_directive_value(
                    contents, keyword, value, new_pos
                )
            else:
                try:
                    value, new_pos = _parse_subdictionary(contents, new_pos)
                except ParseError:
                    if keyword.startswith("$"):
                        # A '$' entry is replaced by the entry it refers to and takes no value
                        # (what follows is the next entry, as in OpenFOAM's entry::New)
                        value = None
                        if contents[new_pos : new_pos + 1] == b";":
                            new_pos += 1
                    else:
                        try:
                            value, new_pos = _parse_entry_data(
                                contents, new_pos, keyword=keyword
                            )
                        except ParseError:
                            value = None
                        new_pos = _expect(contents, new_pos, b";")

            if keyword in ret and not keyword.startswith("#"):
                warn(
                    f"Duplicate non-directive file entry for keyword: {keyword!r} at position {pos}. Only the last entry will be retained.",
                    stacklevel=2,
                )
                del ret[keyword]

            ret = add_to_mapping(ret, keyword, value)

            pos = new_pos
        except ParseError:
            try:
                standalone_data, pos = _parse_standalone_data(contents, pos)
            except ParseError:
                raise ParseError(
                    contents, pos, expected="keyword or standalone data"
                ) from None
            else:
                if None in ret:
                    raise FoamFileDecodeError(
                        contents,
                        pos,
                        expected="only one standalone data block",
                    )
                ret[None] = standalone_data

    return ret, pos


def parse[T: (FileDict, DataEntry, StandaloneDataEntry, str)](
    contents: bytes | bytearray | str, /, *, target: TypeForm[T]
) -> T:
    if isinstance(contents, str):
        contents = contents.encode()

    try:
        pos = _skip(contents, 0)

        if target == FileDict:
            ret, pos = _parse_file(contents, pos)
        elif target == DataEntry:
            ret, pos = _parse_data_entry(contents, pos)
        elif target == StandaloneDataEntry:
            ret, pos = _parse_standalone_data_entry(contents, pos)
        elif target == str:
            ret, pos = _parse_token(contents, pos)
        else:
            assert_never(target)  # ty: ignore[type-assertion-failure]

        pos = _skip(contents, pos)

    except ParseError as e:
        raise e.make_fatal() from None

    if pos != len(contents):
        raise FoamFileDecodeError(
            contents,
            pos,
            expected="end of file",
        )

    return ret  # ty: ignore[invalid-explicit-return]


@dataclasses.dataclass
class ParsedEntry:
    """Represents a parsed entry with data and location information."""

    data: Data | StandaloneData | EllipsisType | None
    start: int
    end: int


def _remove_entry_and_children(
    ret: MultiDict[tuple[str, ...], ParsedEntry],
    keywords: tuple[str, ...],
    /,
) -> None:
    if ret[keywords].data is ...:
        n = len(keywords)
        for k in list(ret):
            if k[:n] == keywords:
                del ret[k]
    else:
        del ret[keywords]


def _parse_file_located(
    contents: bytes | bytearray,
    pos: int,
    /,
    _keywords: tuple[str, ...] = (),
) -> tuple[MultiDict[tuple[str, ...], ParsedEntry], int]:
    ret: MultiDict[tuple[str, ...], ParsedEntry] = MultiDict()

    while True:
        pos = _skip(contents, pos)
        if pos >= len(contents):
            break
        # Check if we've hit a closing brace (end of subdictionary)
        if _keywords and contents[pos : pos + 1] == b"}":
            return ret, pos
        if contents[pos : pos + 1] == b";":
            # Discard spurious statement terminators (entry::getKeyword)
            pos = _skip(contents, pos + 1)
            continue
        if contents[pos : pos + 1] == b"}":
            # A stray top-level block close ends the read (dictionary::read)
            return ret, len(contents)

        entry_start = pos
        try:
            keyword, new_pos = _parse_token(contents, pos)
            new_pos = _skip(contents, new_pos)

            if keyword.startswith("#"):
                value, new_pos = _parse_data_entry(contents, new_pos)
                value, new_pos = _parse_directive_value(
                    contents, keyword, value, new_pos
                )
                ret.add((*_keywords, keyword), ParsedEntry(value, entry_start, new_pos))
            # Check if this is a subdictionary
            elif contents[new_pos : new_pos + 1] == b"{":
                if (*_keywords, keyword) in ret:
                    warn(
                        f"Duplicate non-directive file entry for keyword: {keyword!r} at position {entry_start} (previous entry at position {ret[(*_keywords, keyword)].start}). Only the last entry will be retained.",
                        stacklevel=2,
                    )
                    _remove_entry_and_children(ret, (*_keywords, keyword))

                # Skip opening brace
                new_pos += 1

                # Recursively parse subdictionary content
                # The recursive call will parse until it hits the closing brace
                subdict_result, new_pos = _parse_file_located(
                    contents,
                    new_pos,
                    (*_keywords, keyword),
                )

                # Expect closing brace
                new_pos = _skip(contents, new_pos)
                new_pos = _expect(contents, new_pos, b"}")

                # Add entry with ... marker for subdictionary
                ret[(*_keywords, keyword)] = ParsedEntry(..., entry_start, new_pos)
                ret.extend(subdict_result)
            else:
                if keyword.startswith("$"):
                    # A '$' entry is replaced by the entry it refers to and takes no value
                    # (what follows is the next entry, as in OpenFOAM's entry::New)
                    value = None
                    if contents[new_pos : new_pos + 1] == b";":
                        new_pos += 1
                else:
                    try:
                        value, new_pos = _parse_entry_data(
                            contents, new_pos, keyword=keyword
                        )
                    except ParseError:
                        value = None
                    new_pos = _expect(contents, new_pos, b";")

                if not keyword.startswith("#"):
                    if (*_keywords, keyword) in ret:
                        warn(
                            f"Duplicate non-directive file entry for keyword: {keyword!r} at position {entry_start} (previous entry at position {ret[(*_keywords, keyword)].start}). Only the last entry will be retained.",
                            stacklevel=2,
                        )
                        _remove_entry_and_children(ret, (*_keywords, keyword))
                    ret[(*_keywords, keyword)] = ParsedEntry(
                        value, entry_start, new_pos
                    )
                else:
                    ret.add(
                        (*_keywords, keyword), ParsedEntry(value, entry_start, new_pos)
                    )

            pos = new_pos
        except ParseError:
            # If keyword parsing fails, try parsing as standalone data
            # This pattern is necessary because OpenFOAM files can contain
            # standalone data (numeric arrays, etc.) without keywords
            if _keywords:
                # Inside subdictionary - can't parse keyword, likely at closing brace or invalid syntax
                # Let it fail rather than silently skipping content
                break

            try:
                standalone_data, new_pos = _parse_standalone_data(contents, pos)
            except ParseError:
                raise ParseError(
                    contents, pos, expected="keyword or standalone data"
                ) from None
            else:
                if () in ret:
                    raise FoamFileDecodeError(
                        contents,
                        pos,
                        expected="only one standalone data block",
                    )
                ret[()] = ParsedEntry(standalone_data, entry_start, new_pos)
                pos = new_pos

    return ret, pos


def parse_located(
    contents: bytes | bytearray, /
) -> MultiDict[tuple[str, ...], ParsedEntry]:
    try:
        pos = _skip(contents, 0)
        ret, pos = _parse_file_located(contents, pos)
        pos = _skip(contents, pos)
    except ParseError as e:
        raise e.make_fatal() from None
    if pos != len(contents):
        raise FoamFileDecodeError(
            contents,
            pos,
            expected="end of file",
        )
    return ret
