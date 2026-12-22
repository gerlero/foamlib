import shutil
from pathlib import Path

import numpy as np
import pytest

from foamlib import DecomposedFoamFieldFile, FoamCaseBase, FoamFieldFile, FoamFile

# cells of the whole mesh in each subdomain (processor0 has 3 cells, so that a
# nonuniform scalar field there has the shape of a uniform vector)
ADDRESSING = [[4, 0, 6], [2, 5], [1, 3]]


def add_subdomain(
    path: Path, rank: int, cells: list[int], field_class: str, name: str
) -> FoamFieldFile:
    (path / f"processor{rank}/constant/polyMesh").mkdir(parents=True)
    (path / f"processor{rank}/0.5").mkdir()
    addressing = FoamFile(
        path / f"processor{rank}/constant/polyMesh/cellProcAddressing"
    )
    addressing[None] = np.array(cells)
    field = FoamFieldFile(path / f"processor{rank}/0.5/{name}")
    field.class_ = field_class
    field.dimensions = [0, 1, -1, 0, 0, 0, 0]
    return field


def make_case(
    path: Path, field_class: str = "volVectorField", name: str = "U"
) -> list[FoamFieldFile]:
    return [
        add_subdomain(path, rank, cells, field_class, name)
        for rank, cells in enumerate(ADDRESSING)
    ]


def test_vector(tmp_path: Path) -> None:
    fields = make_case(tmp_path)
    fields[0].internal_field = [[4, 0, 0], [0, 0, 0], [6, 0, 0]]
    fields[1].internal_field = [7, 7, 7]  # uniform
    fields[2].internal_field = [[1, 0, 0], [3, 0, 0]]

    U = FoamCaseBase(tmp_path).decomposed[-1]["U"]
    assert isinstance(U, DecomposedFoamFieldFile)
    np.testing.assert_array_equal(
        U.internal_field,
        [[0, 0, 0], [1, 0, 0], [7, 7, 7], [3, 0, 0], [4, 0, 0], [7, 7, 7], [6, 0, 0]],
    )
    assert U.dimensions == fields[0].dimensions


def test_scalar(tmp_path: Path) -> None:
    fields = make_case(tmp_path, "volScalarField", "p")
    fields[0].internal_field = np.array([4.0, 0.0, 6.0])  # nonuniform, 3 cells
    fields[1].internal_field = 2.5
    fields[2].internal_field = np.array([1.0, 3.0])

    case = FoamCaseBase(tmp_path)
    for time in (0, 0.5, "0.5"):
        np.testing.assert_array_equal(
            case.decomposed[time]["p"].internal_field, [0, 1, 2.5, 3, 4, 2.5, 6]
        )


def test_uniform(tmp_path: Path) -> None:
    fields = make_case(tmp_path)
    for f in fields:
        f.internal_field = [1, 2, 3]
    U = FoamCaseBase(tmp_path).decomposed[-1]["U"]
    np.testing.assert_array_equal(U.internal_field, [1, 2, 3])

    fields[2].internal_field = [1, 2, 4]
    assert np.shape(U.internal_field) == (7, 3)


def test_lazy(tmp_path: Path) -> None:
    U = FoamCaseBase(tmp_path).decomposed["0.5"]["U"]  # before decomposing
    with pytest.raises(ValueError, match="no subdomains"):
        _ = U.internal_field

    for f in make_case(tmp_path):
        f.internal_field = [1, 0, 0]
    np.testing.assert_array_equal(U.internal_field, [1, 0, 0])

    # a new subdomain appears
    add_subdomain(tmp_path, 3, [7], "volVectorField", "U").internal_field = [2, 0, 0]
    np.testing.assert_array_equal(U.internal_field, [[1, 0, 0]] * 7 + [[2, 0, 0]])


def test_context(tmp_path: Path) -> None:
    for f in make_case(tmp_path):
        f.internal_field = [1, 0, 0]
    U = FoamCaseBase(tmp_path).decomposed[-1]["U"]

    with U:
        np.testing.assert_array_equal(U.internal_field, [1, 0, 0])
        # changed on disk by someone else: not seen until the context is exited
        FoamFieldFile(tmp_path / "processor1/0.5/U").internal_field = [2, 0, 0]
        np.testing.assert_array_equal(U.internal_field, [1, 0, 0])

    assert np.shape(U.internal_field) == (7, 3)


def test_errors(tmp_path: Path) -> None:
    fields = make_case(tmp_path)
    for n, f in enumerate(fields):
        f.internal_field = [n, 0, 0]
    U = FoamCaseBase(tmp_path).decomposed[-1]["U"]

    # different dimensions
    assert U.dimensions == FoamFieldFile.DimensionSet(length=1, time=-1)
    fields[2].dimensions = [0, 1, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="processor2"):
        _ = U.dimensions
    fields[2].dimensions = [0, 1, -1, 0, 0, 0, 0]

    # wrong cellProcAddressing
    addressing = FoamFile(tmp_path / "processor1/constant/polyMesh/cellProcAddressing")
    addressing[None] = np.array([2, 2])
    with pytest.raises(ValueError, match="one to one"):
        _ = U.internal_field
    addressing[None] = np.array(ADDRESSING[1])

    # wrong number of values
    fields[1].internal_field = [[1, 0, 0]] * 3
    with pytest.raises(ValueError, match="has 3 values for 2 cells"):
        _ = U.internal_field

    # no cellProcAddressing
    addressing.path.unlink()
    with pytest.raises(FileNotFoundError, match="cellProcAddressing"):
        _ = U.internal_field

    for f in fields:
        f.class_ = "surfaceScalarField"
    with pytest.raises(NotImplementedError, match="surfaceScalarField"):
        _ = U.internal_field

    with pytest.raises(NotImplementedError):
        _ = U.boundary_field

    # a subdomain is missing
    shutil.rmtree(tmp_path / "processor1")
    with pytest.raises(ValueError, match="processor1"):
        _ = U.internal_field
