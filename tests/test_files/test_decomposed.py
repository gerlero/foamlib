from pathlib import Path

import numpy as np
import pytest

from foamlib import DecomposedFieldFile, FoamFieldFile, FoamFile

# cells of the whole mesh in each subdomain (processor0 has 3 cells, so that a
# nonuniform scalar field there has the shape of a uniform vector)
ADDRESSING = [[4, 0, 6], [2, 5], [1, 3]]


def make_case(path: Path, field_class: str = "volVectorField") -> list[FoamFieldFile]:
    fields = []
    for n, cells in enumerate(ADDRESSING):
        (path / f"processor{n}/constant/polyMesh").mkdir(parents=True)
        (path / f"processor{n}/0.5").mkdir()
        addressing = FoamFile(
            path / f"processor{n}/constant/polyMesh/cellProcAddressing"
        )
        addressing[None] = np.array(cells)
        field = FoamFieldFile(path / f"processor{n}/0.5/U")
        field.class_ = field_class
        field.dimensions = [0, 1, -1, 0, 0, 0, 0]
        fields.append(field)
    return fields


def test_vector(tmp_path: Path) -> None:
    fields = make_case(tmp_path)
    fields[0].internal_field = [[4, 0, 0], [0, 0, 0], [6, 0, 0]]
    fields[1].internal_field = [7, 7, 7]  # uniform
    fields[2].internal_field = [[1, 0, 0], [3, 0, 0]]

    U = DecomposedFieldFile(reversed(fields))  # any order
    np.testing.assert_array_equal(
        U.internal_field,
        [[0, 0, 0], [1, 0, 0], [7, 7, 7], [3, 0, 0], [4, 0, 0], [7, 7, 7], [6, 0, 0]],
    )
    assert U.dimensions == fields[0].dimensions


def test_scalar(tmp_path: Path) -> None:
    fields = make_case(tmp_path, "volScalarField")
    fields[0].internal_field = np.array([4.0, 0.0, 6.0])  # nonuniform, 3 cells
    fields[1].internal_field = 2.5
    fields[2].internal_field = np.array([1.0, 3.0])

    p = DecomposedFieldFile(f.path for f in fields)  # paths work too
    np.testing.assert_array_equal(p.internal_field, [0, 1, 2.5, 3, 4, 2.5, 6])


def test_uniform(tmp_path: Path) -> None:
    fields = make_case(tmp_path)
    for f in fields:
        f.internal_field = [1, 2, 3]
    np.testing.assert_array_equal(DecomposedFieldFile(fields).internal_field, [1, 2, 3])

    fields[2].internal_field = [1, 2, 4]
    assert np.shape(DecomposedFieldFile(fields).internal_field) == (7, 3)


def test_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No subdomain"):
        DecomposedFieldFile([])

    fields = make_case(tmp_path)
    for n, f in enumerate(fields):
        f.internal_field = [n, 0, 0]

    # a subdomain is missing
    with pytest.raises(ValueError, match="one to one"):
        _ = DecomposedFieldFile(fields[:2]).internal_field

    # wrong number of values
    fields[1].internal_field = [[1, 0, 0]] * 3
    with pytest.raises(ValueError, match="has 3 values for 2 cells"):
        _ = DecomposedFieldFile(fields).internal_field

    # no cellProcAddressing
    (tmp_path / "processor1/constant/polyMesh/cellProcAddressing").unlink()
    with pytest.raises(FileNotFoundError, match="cellProcAddressing"):
        _ = DecomposedFieldFile(fields).internal_field

    for f in fields:
        f.class_ = "surfaceScalarField"
    with pytest.raises(NotImplementedError, match="surfaceScalarField"):
        _ = DecomposedFieldFile(fields).internal_field

    with pytest.raises(NotImplementedError):
        _ = DecomposedFieldFile(fields).boundary_field
