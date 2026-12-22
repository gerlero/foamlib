from contextlib import AbstractContextManager, ExitStack, suppress
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self, override

import numpy as np

from ..typing import Field
from ._common import VOL_FIELD_SHAPES
from .files import FoamFieldFile, FoamFile
from .types import DimensionSet

if TYPE_CHECKING:
    from .._cases.base import FoamCaseBase


class DecomposedFoamFieldFile(AbstractContextManager["DecomposedFoamFieldFile"]):
    """
    A field of a decomposed case, read as one field of the whole mesh.

    Get one with :attr:`FoamCaseBase.decomposed` (e.g. ``case.decomposed[-1]["U"]``).
    :attr:`internal_field` returns the field of the whole mesh, as ``reconstructPar``
    would write it. The cells of each subdomain are mapped to cells of the whole mesh
    using the ``cellProcAddressing`` file of the subdomain.

    The subdomains are looked up every time the field is read, so the object follows
    the current decomposition of the case.

    Only volume fields (``vol*Field``) are supported. Reading the boundary field and
    writing are not supported yet.

    Use as a context manager to read every file only once until the context is exited
    (as with :class:`FoamFile`).

    Example usage: ::

        from foamlib import FoamCase

        case = FoamCase("path/to/case")

        print(case.decomposed[-1]["U"].internal_field)  # The latest U of the whole mesh
    """

    def __init__(self, _case: "FoamCaseBase", _time: str, _name: str, /) -> None:
        self._case = _case
        self._time = _time
        self._name = _name
        self._fields: dict[Path, FoamFieldFile] = {}
        self._cell_addressings: dict[Path, FoamFile] = {}
        self._stacks: list[ExitStack] = []

    def _subdomain_fields(self) -> list[FoamFieldFile]:
        ret = []
        for subdomain in self._case.subdomains:
            path = subdomain[self._time][self._name].path
            if path not in self._fields:
                self._fields[path] = FoamFieldFile(path)
            ret.append(self._fields[path])
        if not ret:
            msg = f"Case {self._case.path} has no subdomains"
            raise ValueError(msg)
        return ret

    def _cell_addressing(self, field: FoamFieldFile, /) -> FoamFile:
        time = field.path.parent
        for mesh in (time / "polyMesh", time.parent / "constant" / "polyMesh"):
            for name in ("cellProcAddressing", "cellProcAddressing.gz"):
                path = mesh / name
                if path.is_file():
                    if path not in self._cell_addressings:
                        self._cell_addressings[path] = FoamFile(path)
                    return self._cell_addressings[path]
        msg = f"No cellProcAddressing found for {field.path}"
        raise FileNotFoundError(msg)

    @property
    def dimensions(self) -> DimensionSet:
        """The dimensions of the field. They must be the same in every subdomain."""
        fields = self._subdomain_fields()
        ret = fields[0].dimensions
        for field in fields[1:]:
            if field.dimensions != ret:
                msg = (
                    f"{field.path} has dimensions {field.dimensions}, "
                    f"but {fields[0].path} has {ret}"
                )
                raise ValueError(msg)
        return ret

    @property
    def internal_field(self) -> Field:
        """
        The internal field of the whole mesh.

        If the internal field is uniform with the same value in every subdomain, this is
        that value. Otherwise, it is an array with one value per cell of the whole mesh.
        """
        fields = self._subdomain_fields()
        field_class = fields[0].class_
        try:
            shape = VOL_FIELD_SHAPES[field_class]
        except KeyError:
            msg = f"Reading decomposed {field_class} fields is not supported"
            raise NotImplementedError(msg) from None

        values = [f.internal_field for f in fields]
        if all(np.shape(v) == shape for v in values) and all(
            np.array_equal(v, values[0]) for v in values[1:]
        ):
            return values[0]

        addressings = [
            np.asarray(self._cell_addressing(f)[None], dtype=np.int64) for f in fields
        ]
        ncells = sum(len(a) for a in addressings)
        counts = np.bincount(np.concatenate(addressings), minlength=ncells)
        if len(counts) != ncells or not (counts == 1).all():
            msg = f"The cellProcAddressing of the subdomains do not map one to one onto the {ncells} cells of the mesh"
            raise ValueError(msg)

        ret = np.empty((ncells, *shape))
        for field, value, addressing in zip(fields, values, addressings, strict=True):
            if np.shape(value) != shape and np.shape(value) != (
                len(addressing),
                *shape,
            ):
                msg = f"{field.path} has {len(np.atleast_1d(value))} values for {len(addressing)} cells"
                raise ValueError(msg)
            ret[addressing] = value
        return ret  # ty: ignore[invalid-explicit-return]

    @property
    def boundary_field(self) -> None:
        """Not supported yet."""
        msg = "Reading the boundary field of a decomposed field is not supported yet"
        raise NotImplementedError(msg)

    @override
    def __enter__(self) -> Self:
        """Enter the context of the files of all the current subdomains."""
        with ExitStack() as stack:
            for field in self._subdomain_fields():
                stack.enter_context(field)
                with suppress(FileNotFoundError):
                    stack.enter_context(self._cell_addressing(field))
            self._stacks.append(stack.pop_all())
        return self

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
        /,
    ) -> None:
        """Exit the context of the files."""
        self._stacks.pop().close()

    @override
    def __repr__(self) -> str:
        return f"{type(self).__qualname__}('{self._case.path}', {self._time!r}, {self._name!r})"
