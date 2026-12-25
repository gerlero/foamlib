from pathlib import Path

import pandas as pd

from foamlib.postprocessing.load_tables import (
    datafile,
    functionobject,
    list_function_objects,
    load_tables,
    of_cases,
)
from foamlib.postprocessing.table_reader import read_catch2_benchmark


def max_height_filter(
    table: pd.DataFrame, parameters: list[dict[str, str]]
) -> pd.DataFrame:
    d = {
        "x": [table["x"].max()],
        "y": [table["y"].max()],
        "z": [table["z"].max()],
    }
    for parameter in parameters:
        category = parameter["category"]
        name = parameter["name"]
        d[category] = [name]
    return pd.DataFrame(d)


def test_is_of_case() -> None:
    """Test if a directory is an OpenFOAM case."""

    cases = of_cases("tests/test_postprocessing/Cases")
    assert len(cases) == 3


def test_load_tables_forces() -> None:
    """Test if the load_tables function works correctly."""

    file = functionobject(file_name="force.dat", folder="forces")

    table = load_tables(source=file, dir_name="tests/test_postprocessing/Cases")

    assert table is not None
    assert sorted(table.columns.tolist()[-2:]) == sorted(["grid", "initHeight"])
    assert sorted(table["grid"].unique()) == sorted(["res1", "res2", "res3"])
    assert sorted(table["initHeight"].unique()) == sorted(["height_02", "height_03"])
    assert table.shape == (1095, 12)


def test_load_tables_surface() -> None:
    """Test if the load_tables function works correctly."""

    file = functionobject(file_name="U_freeSurface.raw", folder="freeSurface")

    table = load_tables(
        source=file,
        dir_name="tests/test_postprocessing/Cases",
        filter_table=max_height_filter,
    )

    assert table is not None
    assert sorted(table.columns.tolist()) == sorted(
        ["x", "y", "z", "grid", "initHeight", "timeValue"]
    )
    assert sorted(table["timeValue"].unique()) == ["0.1", "0.2", "0.4"]
    assert sorted(table["grid"].unique()) == sorted(["res1", "res2", "res3"])
    assert sorted(table["initHeight"].unique()) == sorted(["height_02", "height_03"])
    assert table.shape == (9, 6)


def test_output_files() -> None:
    """Test if the output_files function works correctly."""

    output_files = list_function_objects("tests/test_postprocessing/Cases")
    # output_files is a dictionary with keys as file names and values as OutputFile objects

    folders = [key.split("--")[0] for key in output_files]
    assert sorted(folders) == sorted(
        [
            "freeSurface",
            "freeSurface",
            "probes",
            "probes",
            "probes",
            "forces",
            "forces",
            "sample1",
            "sample2",
        ]
    )
    files = [output_files[key].file_name for key in output_files]
    assert sorted(files) == sorted(
        [
            "U_freeSurface.raw",
            "p_freeSurface.raw",
            "U",
            "p",
            "T",
            "force.dat",
            "moment.dat",
            "centreLine_T.xy",
            "centreLine_U.csv",
        ]
    )

    folders = [str(output_files[key].folder) for key in output_files]

    assert sorted(folders) == sorted(
        [
            "freeSurface",
            "freeSurface",
            "probes",
            "probes",
            "probes",
            "forces",
            "forces",
            "sample1",
            "sample2",
        ]
    )


def test_load_catch2_benchmarks() -> None:
    """Test if the load_tables function works correctly for catch2 benchmarks."""

    file = datafile(file_name="explicitOperators.xml", folder=".")
    table = load_tables(
        source=file,
        dir_name="tests/test_postprocessing/Cases",
        reader_fn=read_catch2_benchmark,
    )

    assert table is not None
    assert sorted(table.columns.tolist()) == sorted(
        [
            "test_case",
            "benchmark_name",
            "avg_runtime",
            "section1",
            "section2",
            "grid",
            "initHeight",
        ]
    )
    assert sorted(table["grid"].unique()) == sorted(["res1", "res2", "res3"])
    assert sorted(table["initHeight"].unique()) == sorted(["height_02", "height_03"])
    assert table.shape == (105, 7)


def test_load_tables_discovers_times_in_every_case(tmp_path: Path) -> None:
    """Time directories that exist only in some cases are not dropped."""

    def write_force(case: str, time: str, rows: str) -> None:
        (tmp_path / case / "constant").mkdir(parents=True, exist_ok=True)
        (tmp_path / case / "system").mkdir(parents=True, exist_ok=True)
        folder = tmp_path / case / "postProcessing" / "forces" / time
        folder.mkdir(parents=True)
        (folder / "force.dat").write_text(f"# Time Fx\n{rows}")

    # Each case has a time directory the other lacks, so whichever case is
    # scanned first, the other one has data in a time it has not seen.
    # Also include a case without the target postProcessing folder.
    write_force("a", "0", "0 1.0\n1 2.0\n")
    write_force("b", "0.5", "0.5 3.0\n1 4.0\n")
    (tmp_path / "c" / "constant").mkdir(parents=True)
    (tmp_path / "c" / "system").mkdir(parents=True)

    table = load_tables(
        source=functionobject(file_name="force.dat", folder="forces"),
        dir_name=tmp_path,
    )

    assert table is not None
    assert sorted(table["Fx"].tolist()) == [1.0, 2.0, 3.0, 4.0]
    assert sorted(table["timeValue"].unique()) == ["0", "0.5"]


def test_load_tables_ignores_time_dirs_without_requested_file(tmp_path: Path) -> None:
    """Time directories that lack the requested file do not count as extra times."""
    for case in ("a", "b", "c"):
        (tmp_path / case / "constant").mkdir(parents=True)
        (tmp_path / case / "system").mkdir(parents=True)

    folder_a = tmp_path / "a" / "postProcessing" / "forces" / "0"
    folder_a.mkdir(parents=True)
    (folder_a / "force.dat").write_text("# Time Fx\n0 1.0\n")

    # Case b has another time directory, but only for a different file.
    folder_b = tmp_path / "b" / "postProcessing" / "forces" / "0.5"
    folder_b.mkdir(parents=True)
    (folder_b / "moment.dat").write_text("# Time Mx\n0.5 9.0\n")

    source = functionobject(file_name="force.dat", folder="forces")
    table = load_tables(source=source, dir_name=tmp_path)

    assert table is not None
    assert source.times == ["0"]
    assert "timeValue" not in table.columns
    assert table["Fx"].tolist() == [1.0]

    # Explicitly supplied times are still honored (and missing folders skipped).
    explicit = functionobject(file_name="force.dat", folder="forces")
    explicit.add_time("0")
    explicit.add_time("0.5")
    explicit_table = load_tables(source=explicit, dir_name=tmp_path)

    assert explicit_table is not None
    assert explicit_table["Fx"].tolist() == [1.0]
    assert explicit_table["timeValue"].tolist() == ["0"]


def test_load_tables_sorts_times_by_value(tmp_path: Path) -> None:
    """Tables are concatenated in order of time, not of the directory names."""
    (tmp_path / "constant").mkdir()
    (tmp_path / "system").mkdir()

    times = ["0", "1e-05", "0.5", "50", "100", "1000"]
    for time in times:
        folder = tmp_path / "postProcessing" / "forces" / time
        folder.mkdir(parents=True)
        (folder / "force.dat").write_text(f"# Time Fx\n{time} 1.0\n")

    listed = list_function_objects(tmp_path)["forces--force.dat"]
    assert listed.times == times

    # The times are discovered by load_tables, or already set in the source
    for source in (functionobject(file_name="force.dat", folder="forces"), listed):
        table = load_tables(source=source, dir_name=tmp_path)

        assert table is not None
        assert table["timeValue"].tolist() == times
        assert table["Time"].tolist() == [float(time) for time in times]


def test_times_with_other_names() -> None:
    """Names that aren't numbers can still be added, and go after the times."""
    source = functionobject(file_name="force.dat", folder="forces")
    for time in ("latest", "10", "2", "average"):
        source.add_time(time)

    assert source.times == ["2", "10", "average", "latest"]
