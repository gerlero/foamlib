from pathlib import Path

import numpy as np
import pytest

from foamlib import FoamCaseBase, FoamFieldFile


def test_subdomains(tmp_path: Path) -> None:
    case = FoamCaseBase(tmp_path)
    assert case.subdomains == []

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
    assert [s.number for s in subdomains] == list(range(12))
    assert [s.name for s in subdomains] == [f"processor{n}" for n in range(12)]
    assert all(isinstance(s, FoamCaseBase.Subdomain) for s in subdomains)
    assert not any(isinstance(s, FoamCaseBase) for s in subdomains)

    # the time directories of the subdomains are not those of the case
    assert [t.name for t in case] == ["0"]
    for n, subdomain in enumerate(subdomains):
        assert [t.name for t in subdomain] == ["0", "0.5"]
        np.testing.assert_array_equal(subdomain[-1]["U"].internal_field, [n, 0, 0])


def test_subdomains_missing(tmp_path: Path) -> None:
    case = FoamCaseBase(tmp_path)
    for n in (0, 2, 3, 5):
        (tmp_path / f"processor{n}").mkdir()
    with pytest.raises(ValueError, match=r"processor1, processor4$"):
        _ = case.subdomains

    for n in (0, 2, 3, 5):
        (tmp_path / f"processor{n}").rmdir()
    (tmp_path / "processor1").mkdir()
    with pytest.raises(ValueError, match=r"processor0$"):
        _ = case.subdomains


def test_subdomain_number_invalid(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a subdomain"):
        _ = FoamCaseBase.Subdomain(tmp_path / "constant").number
