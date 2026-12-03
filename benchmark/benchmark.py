#!/usr/bin/env python3

"""Benchmark OpenFOAM field read performance with different packages."""

import gzip
import shutil
from functools import partial
from pathlib import Path
from timeit import repeat

from fluidfoam import readvector
from matplotlib.figure import Figure
from Ofpp import parse_field_all
from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile

from foamlib import FoamFieldFile


def read_foamlib(path: Path) -> None:
    with FoamFieldFile(path) as f:
        _ = f.internal_field
        _ = f.boundary_field


def read_fluidfoam(path: Path) -> None:
    filename = str(path)
    _ = readvector(filename)
    _ = readvector(filename, boundary="movingWall")


def read_ofpp(path: Path) -> None:
    _ = parse_field_all(path)


def read_pyfoam(path: Path) -> None:
    f = ParsedParameterFile(path)
    _ = f["internalField"]
    _ = f["boundaryField"]


READERS = [
    ("foamlib", read_foamlib),
    ("fluidfoam", read_fluidfoam),
    ("Ofpp", read_ofpp),
    ("PyFoam", read_pyfoam),
]
try:
    from fluidsimfoam.foam_input_files import read_field_file
except ImportError:
    pass
else:

    def read_fluidsimfoam(path: Path) -> None:
        _ = read_field_file(path, skip_boundary_field=False)

    READERS.insert(-1, ("fluidsimfoam", read_fluidsimfoam))

FORMATS = {
    "binary": ("#62cf7d", "lightgray"),
    "ASCII": ("#07c1ff", "dimgray"),
}

benchmark_dir = Path(__file__).resolve().parent
fixtures_dir = benchmark_dir / "fixtures"
times: dict[str, list[float]] = {file_format: [] for file_format in FORMATS}
paths: dict[str, Path] = {}
for file_format in FORMATS:
    path = fixtures_dir / file_format.lower()
    with gzip.open(path.with_suffix(".gz"), "r") as f_in, open(path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    paths[file_format] = path

for pkg, fn in READERS:
    for file_format, path in paths.items():
        elapsed = min(repeat(partial(fn, path), number=1, repeat=5))
        times[file_format].append(elapsed)
        print(f"{pkg} ({file_format}): {elapsed:.6f} s")

packages = [pkg for pkg, _ in READERS]
positions = range(len(packages))
bar_height = 0.35
figure = Figure(figsize=(8, 5))
ax = figure.subplots()

for index, (file_format, (foamlib_color, other_color)) in enumerate(FORMATS.items()):
    values = times[file_format]
    offset = (index - 0.5) * bar_height
    bars = ax.barh(
        [position + offset for position in positions],
        values,
        height=bar_height,
        color=[foamlib_color if pkg == "foamlib" else other_color for pkg in packages],
    )
    ax.bar_label(
        bars,
        labels=[f"{value:.3f}\u2009s  ({file_format})" for value in values],
        padding=3,
    )

ax.set_yticks(
    positions,
    [r"$\bf{foamlib}$" if pkg == "foamlib" else pkg for pkg in packages],
)
ax.invert_yaxis()
ax.xaxis.set_major_formatter("{x:g} s")
ax.set_xlim(0, 1.25 * max(max(values) for values in times.values()))
figure.tight_layout()
figure.savefig(benchmark_dir / "benchmark.png", dpi=600, bbox_inches="tight")
