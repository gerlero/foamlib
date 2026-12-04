from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from foamlib import FoamCaseBase, FoamFieldFile


def test_basic(tmp_path: Path) -> None:
    case = FoamCaseBase(tmp_path)
    assert not case.subdomains

    (tmp_path / "0").mkdir()
    for n in range(12):
        subdomain_path = tmp_path / f"processor{n}"
        for time in ("0", "0.5"):
            (subdomain_path / time).mkdir(parents=True)
        FoamFieldFile(subdomain_path / "0.5" / "U").internal_field = [n, 0, 0]
    # not subdomains: collated format, a file, other names
    (tmp_path / "processors4").mkdir()
    (tmp_path / "processors4_0-1").mkdir()
    (tmp_path / "processor99").touch()
    (tmp_path / "processor01").mkdir()
    (tmp_path / "processor").mkdir()

    subdomains = case.subdomains
    assert [s.name for s in subdomains] == [f"processor{n}" for n in range(12)]
    assert all(isinstance(s, FoamCaseBase.Subdomain) for s in subdomains)
    assert not any(isinstance(s, FoamCaseBase) for s in subdomains)
    assert repr(subdomains[0][-1]) == (
        f"FoamCaseBase.TimeDirectory('{tmp_path / 'processor0' / '0.5'}')"
    )

    # the time directories of the subdomains are not those of the case
    assert [t.name for t in case] == ["0"]
    for n, subdomain in enumerate(subdomains):
        assert [t.name for t in subdomain] == ["0", "0.5"]
        np.testing.assert_array_equal(subdomain[-1]["U"].internal_field, [n, 0, 0])


def test_missing(tmp_path: Path) -> None:
    case = FoamCaseBase(tmp_path)
    for n in (0, 2, 3, 5):
        (tmp_path / f"processor{n}").mkdir()
    with pytest.raises(ValueError, match=r"processor1, processor4$"):
        len(case.subdomains)

    for n in (0, 2, 3, 5):
        (tmp_path / f"processor{n}").rmdir()
    (tmp_path / "processor1").mkdir()
    with pytest.raises(ValueError, match=r"processor0$"):
        len(case.subdomains)


def test_direct_access(tmp_path: Path) -> None:
    for rank in (0, 7, 9):
        (tmp_path / f"processor{rank}").mkdir()
    (tmp_path / "processor8").touch()
    with patch.object(Path, "iterdir", side_effect=AssertionError("directory scan")):
        subdomains = FoamCaseBase(tmp_path).subdomains
        assert subdomains[7].name == "processor7"
        assert [s.name for s in subdomains[:1]] == ["processor0"]
        assert [s.name for s in subdomains[7:10:2]] == ["processor7", "processor9"]
        assert subdomains[4:2] == []
        with pytest.raises(IndexError):
            _ = subdomains[8]
        with pytest.raises(ValueError, match="slice step cannot be zero"):
            _ = subdomains[::0]

    with pytest.raises(ValueError, match=r"processor8$"):
        _ = subdomains[7:10]
    assert [s.name for s in subdomains[9:20]] == ["processor9"]

    for key in (slice(None), slice(7, None), slice(-1, None), slice(None, None, -1)):
        with pytest.raises(ValueError, match="Missing subdomain"):
            _ = subdomains[key]
    with pytest.raises(ValueError, match="Missing subdomain"):
        next(iter(subdomains))
    with pytest.raises(ValueError, match="Missing subdomain"):
        _ = subdomains[-1]


def test_slicing(tmp_path: Path) -> None:
    subdomains = FoamCaseBase(tmp_path).subdomains
    names = [f"processor{rank}" for rank in range(4)]
    for name in names:
        (tmp_path / name).mkdir()
    for key in (
        slice(None),
        slice(1, None),
        slice(None, 8),
        slice(8, 10),
        slice(-2, None),
        slice(None, -1),
        slice(None, None, -1),
        slice(9, 0, -2),
    ):
        assert [s.name for s in subdomains[key]] == names[key]
