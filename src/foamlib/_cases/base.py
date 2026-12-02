import os
import re
import shutil
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import assert_never, overload, override

from .._files import FoamFieldFile, FoamFile

_SUBDOMAIN_NAME = re.compile(r"processor(0|[1-9][0-9]*)")


class _FoamDirectory(Sequence["FoamCaseBase.TimeDirectory"], os.PathLike[str]):
    """A directory with time directories: an OpenFOAM case, or a subdomain of one."""

    def __init__(self, path: os.PathLike[str] | str = Path()) -> None:
        self.path = Path(path).absolute()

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
        """Return an iterator over the time directories in the case."""
        return iter(self._times)

    @override
    def __contains__(self, obj: object, /) -> bool:
        """Return ``True`` if the given time directory, name, or time exists in the case."""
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
        """Return the number of time directories in the case."""
        return len(self._times)

    def __delitem__(self, key: int | float | str, /) -> None:  # noqa: PYI041
        """Delete the time directory at the given index (``int``), name (``str``), or time (``float``)."""
        shutil.rmtree(self[key].path)

    @property
    def name(self) -> str:
        """The name of the case."""
        return self.path.name

    def file(self, path: os.PathLike[str] | str) -> FoamFile:
        """Return a :class:`FoamFile` object for the given path in the case."""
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


class FoamCaseBase(_FoamDirectory):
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

    class TimeDirectory(AbstractSet[FoamFieldFile], os.PathLike[str]):
        """
        A time directory in an OpenFOAM case.

        Use to access field files in the directory (e.g. ``time["U"]``). These will be
        returned as :class:`FoamFieldFile` objects.

        It also behaves as a set of :class:`FoamFieldFile` objects (e.g. it can be
        iterated over with ``for field in time: ...``).
        """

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

    class Subdomain(_FoamDirectory):
        """
        A subdomain of a decomposed OpenFOAM case (a ``processorN`` directory).

        Returned by :attr:`FoamCaseBase.subdomains`. Access its time directories as a
        sequence, e.g. ``subdomain[-1]["U"]``.
        """

        @property
        def number(self) -> int:
            """The number of this subdomain (``N`` in ``processorN``)."""
            match = _SUBDOMAIN_NAME.fullmatch(self.path.name)
            if match is None:
                msg = f"{self.path.name!r} is not a subdomain directory name"
                raise ValueError(msg)
            return int(match[1])

    @property
    def subdomains(self) -> Sequence["FoamCaseBase.Subdomain"]:
        """
        The subdomains of a decomposed case (its ``processorN`` directories), sorted by number.

        Each subdomain has its own time directories, e.g. ``case.subdomains[0][-1]["U"]``
        is the field ``U`` at the latest time of the first subdomain, and a ``number``
        (``N`` in ``processorN``). Empty if the case has not been decomposed (or was
        decomposed in the collated format).

        :raises ValueError: If the subdomains are not numbered consecutively from zero
            (i.e. some ``processorN`` directories are missing).
        """
        subdomains = [
            FoamCaseBase.Subdomain(p)
            for p in self.path.iterdir()
            if _SUBDOMAIN_NAME.fullmatch(p.name) and p.is_dir()
        ]
        subdomains.sort(key=lambda s: s.number)
        numbers = [s.number for s in subdomains]
        if numbers != list(range(len(numbers))):
            missing = sorted(set(range(numbers[-1])) - set(numbers))
            msg = f"Missing subdomain directories in {self.path}: " + ", ".join(
                f"processor{n}" for n in missing
            )
            raise ValueError(msg)
        return subdomains

    @property
    def _nsubdomains(self) -> int | None:
        try:
            ret = self.decompose_par_dict["numberOfSubdomains"]
        except FileNotFoundError:
            return None
        except KeyError:
            msg = "numberOfSubdomains not specified in decomposeParDict"
            raise ValueError(msg)

        if not isinstance(ret, int) or isinstance(ret, bool):
            msg = f"Invalid type for numberOfSubdomains: {ret!r}"
            raise TypeError(msg)

    @property
    def _nprocessors(self) -> int:
        return len(list(self.path.glob("processor*")))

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
