import os
import re
import shutil
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from operator import index
from pathlib import Path
from typing import assert_never, overload, override

from .._files import DecomposedFoamFieldFile, FoamFieldFile, FoamFile


class _FoamCaseLike(Sequence["FoamCaseBase.TimeDirectory"], os.PathLike[str]):
    """A directory with time directories: an OpenFOAM case, or a subdomain of one."""

    def __init__(self, path: os.PathLike[str] | str = Path()) -> None:
        self.path = Path(path).absolute()

    class TimeDirectory(AbstractSet[FoamFieldFile], os.PathLike[str]):
        """
        A time directory in an OpenFOAM case or subdomain.

        Use to access field files in the directory (e.g. ``time["U"]``). These will be
        returned as :class:`FoamFieldFile` objects.

        It also behaves as a set of :class:`FoamFieldFile` objects (e.g. it can be
        iterated over with ``for field in time: ...``).
        """

        # documented and found as FoamCaseBase.TimeDirectory
        __qualname__ = "FoamCaseBase.TimeDirectory"

        def __init__(self, path: os.PathLike[str] | str) -> None:
            self.path = Path(path).absolute()

        @property
        def _case(self) -> "FoamCaseBase":
            return FoamCaseBase(self.path.parent)

        @property
        def time(self) -> float:
            """The time that corresponds to this directory, as a float."""
            return float(self.path.name)

        @property
        def name(self) -> str:
            """The name of this time directory (the time as a string)."""
            return self.path.name

        def __getitem__(self, key: str, /) -> FoamFieldFile:
            """Return the field file with the given name in this time directory."""
            if (self.path / f"{key}.gz").is_file() and not (self.path / key).is_file():
                return FoamFieldFile(self.path / f"{key}.gz")
            return FoamFieldFile(self.path / key)

        @override
        def __contains__(self, obj: object, /) -> bool:
            """Return ``True`` if the given field file or name exists in this time directory."""
            match obj:
                case FoamFieldFile():
                    return obj.path.parent == self.path and obj.path.is_file()
                case str():
                    return (self.path / obj).is_file() or (
                        self.path / f"{obj}.gz"
                    ).is_file()
                case _:
                    return False

        @override
        def __iter__(self) -> Iterator[FoamFieldFile]:
            """Return an iterator over the field files in this time directory."""
            for p in self.path.iterdir():
                if p.is_file() and (
                    p.suffix != ".gz" or not p.with_suffix("").is_file()
                ):
                    yield FoamFieldFile(p)

        @override
        def __len__(self) -> int:
            """Return the number of field files in this time directory."""
            return sum(1 for _ in iter(self))

        def __delitem__(self, name: str, /) -> None:
            """Delete the field file with the given name in this time directory."""
            if (self.path / f"{name}.gz").is_file() and not (
                self.path / name
            ).is_file():
                (self.path / f"{name}.gz").unlink()
            else:
                (self.path / name).unlink()

        @override
        def __fspath__(self) -> str:
            return str(self.path)

        @override
        def __repr__(self) -> str:
            return f"{type(self).__qualname__}('{self.path}')"

        @override
        def __str__(self) -> str:
            return str(self.path)

    @property
    def _times(self) -> Sequence["FoamCaseBase.TimeDirectory"]:
        times = []
        for p in self.path.iterdir():
            if p.is_dir():
                try:
                    float(p.name)
                except ValueError:
                    pass
                else:
                    times.append(FoamCaseBase.TimeDirectory(p))

        times.sort(key=lambda t: t.time)

        return times

    @overload
    def __getitem__(
        self,
        key: float | str,
        /,
    ) -> "FoamCaseBase.TimeDirectory": ...

    @overload
    def __getitem__(
        self,
        key: slice,
        /,
    ) -> Sequence["FoamCaseBase.TimeDirectory"]: ...

    @override
    def __getitem__(
        self,
        key: "int | slice[int | None] | float | str",
        /,
    ) -> "FoamCaseBase.TimeDirectory | Sequence[FoamCaseBase.TimeDirectory]":
        """Return the time directory at the given index (``int``), indices (``slice``), name (``str``), or time (``float``)."""
        match key:
            case int() | slice():
                return self._times[key]
            case str():
                return FoamCaseBase.TimeDirectory(self.path / key)
            case float():
                for time in self._times:
                    if time.time == key:
                        return time
                msg = f"Time {key} not found"
                raise IndexError(msg)
            case _:
                assert_never()

    @override
    def __iter__(self) -> Iterator["FoamCaseBase.TimeDirectory"]:
        """Return an iterator over the time directories."""
        return iter(self._times)

    @override
    def __contains__(self, obj: object, /) -> bool:
        """Return ``True`` if the given time directory, name, or time exists."""
        match obj:
            case FoamCaseBase.TimeDirectory():
                return obj in self._times
            case str():
                return any(time.name == obj for time in self._times)
            case float():
                return any(time.time == obj for time in self._times)
            case _:
                return False

    @override
    def __len__(self) -> int:
        """Return the number of time directories."""
        return len(self._times)

    def __delitem__(self, key: int | float | str, /) -> None:  # noqa: PYI041
        """Delete the time directory at the given index (``int``), name (``str``), or time (``float``)."""
        shutil.rmtree(self[key].path)

    @property
    def name(self) -> str:
        """The name of the case or subdomain (the name of its directory)."""
        return self.path.name

    def file(self, path: os.PathLike[str] | str) -> FoamFile:
        """Return a :class:`FoamFile` object for the given path in the case or subdomain."""
        ret = FoamFile(self.path / path)
        if not ret.path.is_relative_to(self.path):
            msg = f"Path {ret.path} is outside case path {self.path}\nUse FoamFile({path}) to open a file outside the case."
            raise ValueError(msg)
        return ret

    @override
    def __fspath__(self) -> str:
        return str(self.path)

    @override
    def __repr__(self) -> str:
        return f"{type(self).__qualname__}('{self.path}')"

    @override
    def __str__(self) -> str:
        return str(self.path)


class FoamCaseBase(_FoamCaseLike):
    """
    Base class for OpenFOAM cases.

    Provides methods for accessing files and time directories in the case, but does not
    provide methods for running the case or any commands. Users are encouraged to use
    :class:`FoamCase` or :class:`AsyncFoamCase` instead of this class.

    Access the time directories of the case as a sequence, e.g. ``case[0]`` or ``case[-1]``.
    These will return :class:`FoamCaseBase.TimeDirectory` objects.

    :param path: The path to the case directory. Defaults to the current working
        directory.
    """

    class Subdomain(_FoamCaseLike):
        """
        A subdomain of a decomposed OpenFOAM case (a ``processorN`` directory).

        Returned by :attr:`FoamCaseBase.subdomains`. Access its time directories as a
        sequence, e.g. ``subdomain[-1]["U"]``.
        """

        def __init__(self, _case: "FoamCaseBase", _rank: int, /) -> None:
            super().__init__(_case.path / f"processor{_rank}")

    class _Subdomains(Sequence["FoamCaseBase.Subdomain"]):
        _DIRECTORY_NAME = re.compile(r"processor(0|[1-9][0-9]*)")

        def __init__(self, case: "FoamCaseBase", /) -> None:
            self._case = case

        @overload
        def __getitem__(self, key: int, /) -> "FoamCaseBase.Subdomain": ...

        @overload
        def __getitem__(
            self, key: "slice[int | None]", /
        ) -> Sequence["FoamCaseBase.Subdomain"]: ...

        @override
        def __getitem__(
            self,
            key: "int | slice[int | None]",
            /,
        ) -> "FoamCaseBase.Subdomain | Sequence[FoamCaseBase.Subdomain]":
            match key:
                case int():
                    rank = range(len(self))[key] if key < 0 else index(key)
                    ret = self._case._subdomain(rank)
                    if not ret.path.is_dir():
                        msg = f"Subdomain directory {ret.path} does not exist"
                        raise IndexError(msg)
                    return ret
                case slice():
                    step = 1 if key.step is None else index(key.step)
                    if step == 0:
                        msg = "slice step cannot be zero"
                        raise ValueError(msg)
                    start = None if key.start is None else index(key.start)
                    stop = None if key.stop is None else index(key.stop)
                    if (
                        step > 0
                        and (start is None or start >= 0)
                        and stop is not None
                        and stop >= 0
                    ):
                        return self._bounded_slice(range(start or 0, stop, step))
                    ranks = range(len(self))[slice(start, stop, step)]
                    return [self._case._subdomain(i) for i in ranks]
                case _:
                    assert_never(key)

        def _bounded_slice(self, ranks: range) -> list["FoamCaseBase.Subdomain"]:
            result = []
            for rank in ranks:
                subdomain = self._case._subdomain(rank)
                if not subdomain.path.is_dir():
                    if any(other > rank for other in self._ranks()):
                        msg = f"Missing subdomain directory in {self._case.path}: processor{rank}"
                        raise ValueError(msg)
                    break
                result.append(subdomain)
            return result

        def _ranks(self) -> Iterator[int]:
            for path in self._case.path.iterdir():
                match = self._DIRECTORY_NAME.fullmatch(path.name)
                if match and path.is_dir():
                    yield int(match[1])

        @override
        def __iter__(self) -> Iterator["FoamCaseBase.Subdomain"]:
            for i in range(len(self)):
                yield self._case._subdomain(i)

        @override
        def __len__(self) -> int:
            ranks = set(self._ranks())
            if missing := [
                i for i in range(max(ranks, default=-1) + 1) if i not in ranks
            ]:
                msg = (
                    f"Missing subdomain directories in {self._case.path}: "
                    + ", ".join(f"processor{i}" for i in missing)
                )
                raise ValueError(msg)

            return len(ranks)

    @property
    def subdomains(self) -> _Subdomains:
        """
        The subdomains of a decomposed case (its ``processorN`` directories), sorted by number.

        Each subdomain has its own time directories, e.g. ``case.subdomains[0][-1]["U"]``
        is the field ``U`` at the latest time of the first subdomain (``processor0``).
        Empty if the case has not been decomposed (or was decomposed in the collated
        format).
        """
        return self._Subdomains(self)

    def _subdomain(self, rank: int, /) -> "FoamCaseBase.Subdomain":
        return self.Subdomain(self, rank)

    class _Decomposed:
        def __init__(self, case: "FoamCaseBase", /) -> None:
            self._case = case

        def __getitem__(self, key: float | str, /) -> "FoamCaseBase._DecomposedTime":
            if not isinstance(key, str):
                key = self._case.subdomains[0][key].name
            return FoamCaseBase._DecomposedTime(self._case, key)

    class _DecomposedTime:
        def __init__(self, case: "FoamCaseBase", time: str, /) -> None:
            self._case = case
            self._time = time

        def __getitem__(self, key: str, /) -> DecomposedFoamFieldFile:
            return DecomposedFoamFieldFile(self._case, self._time, key)

    @property
    def decomposed(self) -> _Decomposed:
        """
        The fields of a decomposed case, each read as one field of the whole mesh.

        Index by time like the case itself, then by field name: e.g.
        ``case.decomposed[-1]["U"]`` is the field ``U`` at the latest time, as a
        :class:`DecomposedFoamFieldFile`. Times given as an index (``int``) or a time
        (``float``) are looked up in the first subdomain (``processor0``).
        """
        return self._Decomposed(self)

    @property
    def _cmd(self) -> str:
        with self.control_dict as control_dict:
            match control_dict:
                case {"application": str() as app}:
                    return app
                case {"application": _}:
                    msg = f"application in {control_dict} is not a string: {control_dict['application']!r}"
                    raise TypeError(msg)
                case {"solver": _}:
                    return "foamRun"
                case {"regionSolvers": _}:
                    return "foamMultiRun"
                case _:
                    msg = "controlDict does not specify application, solver, or regionSolvers"
                    raise ValueError(msg)

    @property
    def application(self) -> str:
        """The application name as set in the controlDict file."""
        return self.control_dict["application"]  # ty: ignore[invalid-explicit-return]

    @property
    def control_dict(self) -> FoamFile:
        """The controlDict file."""
        return self.file("system/controlDict")

    @property
    def fv_schemes(self) -> FoamFile:
        """The fvSchemes file."""
        return self.file("system/fvSchemes")

    @property
    def fv_solution(self) -> FoamFile:
        """The fvSolution file."""
        return self.file("system/fvSolution")

    @property
    def decompose_par_dict(self) -> FoamFile:
        """The decomposeParDict file."""
        return self.file("system/decomposeParDict")

    @property
    def block_mesh_dict(self) -> FoamFile:
        """The blockMeshDict file."""
        return self.file("system/blockMeshDict")

    @property
    def transport_properties(self) -> FoamFile:
        """The transportProperties file."""
        return self.file("constant/transportProperties")

    @property
    def turbulence_properties(self) -> FoamFile:
        """The turbulenceProperties file."""
        return self.file("constant/turbulenceProperties")
