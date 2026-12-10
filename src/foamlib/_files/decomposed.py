import os
from collections.abc import Iterable

import numpy as np

from ..typing import Field
from .files import FoamFieldFile, FoamFile
from .types import DimensionSet

_VALUE_SHAPES = {
    "volScalarField": (),
    "volVectorField": (3,),
    "volSymmTensorField": (6,),
    "volTensorField": (9,),
    "volSphericalTensorField": (),
}


class DecomposedFieldFile:
    """
    A field of a decomposed case, read as one field of the whole mesh.

    Wraps the field files of all the subdomains of a decomposed case (i.e. the same
    field in the same time directory of every ``processorN`` directory), so that
    :attr:`internal_field` returns the field of the whole mesh, as ``reconstructPar``
    would write it. The cells of each subdomain are mapped to cells of the whole mesh
    using the ``cellProcAddressing`` file of the subdomain.

    Only volume fields (``vol*Field``) are supported. Reading the boundary field and
    writing are not supported yet.

    :param subdomain_fields: The field files of all the subdomains, in any order.

    Example usage: ::

        from foamlib import DecomposedFieldFile, FoamCase

        case = FoamCase("path/to/case")

        U = DecomposedFieldFile([subdomain[-1]["U"] for subdomain in case.subdomains])
        print(U.internal_field)  # The latest U field of the whole mesh
    """

    def __init__(
        self,
        subdomain_fields: Iterable[FoamFieldFile | os.PathLike[str] | str],
        /,
    ) -> None:
        self.subdomain_fields = tuple(
            f if isinstance(f, FoamFieldFile) else FoamFieldFile(f)
            for f in subdomain_fields
        )
        if not self.subdomain_fields:
            msg = "No subdomain field files given"
            raise ValueError(msg)

    @property
    def dimensions(self) -> DimensionSet:
        """The dimensions of the field."""
        return self.subdomain_fields[0].dimensions

    @property
    def internal_field(self) -> Field:
        """
        The internal field of the whole mesh.

        If the internal field is uniform with the same value in every subdomain, this is
        that value. Otherwise, it is an array with one value per cell of the whole mesh.
        """
        field_class = self.subdomain_fields[0].class_
        try:
            shape = _VALUE_SHAPES[field_class]
        except KeyError:
            msg = f"Reading decomposed {field_class} fields is not supported"
            raise NotImplementedError(msg) from None

        values = [f.internal_field for f in self.subdomain_fields]
        if all(np.shape(v) == shape for v in values) and all(
            np.array_equal(v, values[0]) for v in values[1:]
        ):
            return values[0]

        addressings = [_cell_addressing(f) for f in self.subdomain_fields]
        ncells = sum(len(a) for a in addressings)
        cells = np.concatenate(addressings)
        counts = np.bincount(cells, minlength=ncells)
        if len(counts) != ncells or not (counts == 1).all():
            msg = f"The cellProcAddressing of the subdomains do not map one to one onto the {ncells} cells of the mesh"
            raise ValueError(msg)

        ret = np.empty((ncells, *shape))
        for field, value, addressing in zip(
            self.subdomain_fields, values, addressings, strict=True
        ):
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

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}({[str(f.path) for f in self.subdomain_fields]!r})"


def _cell_addressing(
    field: FoamFieldFile, /
) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    time = field.path.parent
    for mesh in (time / "polyMesh", time.parent / "constant" / "polyMesh"):
        for name in ("cellProcAddressing", "cellProcAddressing.gz"):
            if (mesh / name).is_file():
                return np.asarray(FoamFile(mesh / name)[None], dtype=np.int64)
    msg = f"No cellProcAddressing found for {field.path}"
    raise FileNotFoundError(msg)
