"""A Python interface for interacting with OpenFOAM."""

from importlib.metadata import version

from ._cases import (
    AsyncFoamCase,
    AsyncSlurmFoamCase,
    CalledProcessError,
    FoamCase,
    FoamCaseBase,
)
from ._files import (
    DecomposedFieldFile,
    Dimensioned,
    DimensionSet,
    FoamFieldFile,
    FoamFile,
    FoamFileDecodeError,
    dump,
    dumps,
    load,
    loads,
)

__version__ = version("foamlib")

__all__ = [
    "AsyncFoamCase",
    "AsyncSlurmFoamCase",
    "CalledProcessError",
    "DecomposedFieldFile",
    "DimensionSet",
    "Dimensioned",
    "FoamCase",
    "FoamCaseBase",
    "FoamFieldFile",
    "FoamFile",
    "FoamFileDecodeError",
    "dump",
    "dumps",
    "load",
    "loads",
]
