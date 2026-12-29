"""``partition_one``: exact partition of the lattice by the TIGER state-ID raster."""

import json
import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")

from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from irrmapper.postproc.zenodo import (  # noqa: E402
    NODATA,
    _description,
    _product_of,
    file_stats,
    package,
    package_year,
    partition,
    partition_one,
    state_id_raster,
)

# two 'states' side by side on a 30 m lattice (edges at 15 mod 30): A owns
# x in [15, 315), B owns x in [315, 615); both span y in [15, 315)
STATES = ["AA", "BB"]
NEIGHBOURS = [("AA", "BB")]
POLY = {"AA": box(15, 15, 315, 315), "BB": box(315, 15, 615, 315)}


def _write(path, arr, x0, y1):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=arr.shape[1],
        height=arr.shape[0],
        count=1,
        dtype="uint8",
        crs="EPSG:5070",
        transform=from_origin(x0, y1, 30, 30),
        nodata=NODATA,
    ) as ds:
        ds.write(arr, 1)


@pytest.fixture
def raw(tmp_path):
    """Raw per-state warps with a 1 px margin that spill across the line.

    AA's raw covers x [-15, 375): its own 10 columns, one margin column left,
    and two columns past the line (the generalised outline spilled). BB's raw
    covers x [255, 645): two columns short of the line on its west side, i.e.
    BB's export did not cover BB's own columns x [315, 375) in row 0; there
    the neighbour's (AA's) spill holds the value.
    """
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    bdir = tmp_path / "bounds"
    raw_dir.mkdir()
    bdir.mkdir()
    for st, g in POLY.items():
        gpd.GeoDataFrame({"STUSPS": [st], "geometry": [g]}, crs="EPSG:5070").to_file(
            bdir / f"{st}.fgb", driver="FlatGeobuf", engine="fiona"
        )
    # AA raw: 11 rows x 13 cols, origin x=-15, y1=315; rows 0-9 have their
    # centres inside the polygons, row 10 (centre y=0) is the margin
    a = np.zeros((11, 13), dtype="uint8")
    a[:, 0] = NODATA  # margin column outside the state
    a[-1, :] = NODATA  # bottom margin row
    a[:, 11:13] = 1  # AA's spill over BB's first two columns: irrigated
    a[3, 5] = 1  # one irrigated pixel inside AA
    _write(raw_dir / "IrrMapper_v1_2_AA_2021.tif", a, -15, 315)
    # BB raw: 11 rows x 13 cols, origin x=255; cols 0-1 are AA's territory
    # (BB spilled west), cols 2-3 (x 315-375) nodata: BB's export fell short
    b = np.zeros((11, 13), dtype="uint8")
    b[:, 0:2] = 0  # BB's spill into AA, not irrigated
    b[:, 2:4] = NODATA  # hole inside BB
    b[-1, :] = NODATA
    b[5, 7] = 1
    _write(raw_dir / "IrrMapper_v1_2_BB_2021.tif", b, 255, 315)
    (raw_dir / "grids.json").write_text(json.dumps({"AA": {}, "BB": {}}))
    return raw_dir, out_dir, bdir


def test_state_id_raster_partitions_shared_edge():
    ids = state_id_raster(POLY, from_origin(-15, 315, 30, 30), (11, 22), STATES)
    assert set(np.unique(ids)) == {0, 1, 2}
    # column 0 (x -15..15) and row 10 (centre y=0) are outside both
    assert (ids[:10, 0] == 0).all()
    assert (ids[10, :] == 0).all()
    assert (ids[:10, 1:11] == 1).all()
    assert (ids[:10, 11:21] == 2).all()
    assert (ids[:10, 21] == 0).all()
    # a centre on the shared edge is claimed exactly once
    assert ((ids == 1).sum() + (ids == 2).sum()) == (ids > 0).sum()


def test_partition_one_fills_from_neighbour_and_cuts_spill(raw):
    raw_dir, out_dir, bdir = raw
    out_dir.mkdir()
    desc, n_in, n_hole, filled, left = partition_one(
        "IrrMapper_v1_2_BB_2021",
        str(raw_dir),
        str(out_dir),
        str(bdir),
        NEIGHBOURS,
        STATES,
    )
    assert desc == "IrrMapper_v1_2_BB_2021"
    assert n_in == 100  # 10 x 10 pixels of BB inside the raw window
    assert n_hole == 20  # cols x 315-375 over BB's 10 rows
    assert filled == 20  # all of them covered by AA's spill
    assert left == 0
    with rasterio.open(out_dir / "IrrMapper_v1_2_BB_2021.tif") as ds:
        out = ds.read(1)
        assert ds.nodata == NODATA
        assert ds.driver == "GTiff"
    assert (out[:, 0:2] == NODATA).all()  # BB's spill into AA removed
    assert (out[:10, 2:4] == 1).all()  # hole filled with AA's irrigated spill
    assert out[5, 7] == 1
    assert (out[10, :] == NODATA).all()
    assert (out[:, 12] == NODATA).all()


def test_partition_is_exact(raw):
    raw_dir, out_dir, bdir = raw
    report = partition(
        str(raw_dir),
        str(out_dir),
        str(bdir),
        jobs=1,
        neighbours=NEIGHBOURS,
        all_states=STATES,
    )
    assert set(report) == {"IrrMapper_v1_2_AA_2021", "IrrMapper_v1_2_BB_2021"}
    assert os.path.exists(out_dir / "grids.json")
    with rasterio.open(out_dir / "IrrMapper_v1_2_AA_2021.tif") as da:
        a = da.read(1)
    with rasterio.open(out_dir / "IrrMapper_v1_2_BB_2021.tif") as db:
        b = db.read(1)
    # the shared window is AA's cols 9-12 / BB's cols 0-3 (x 255-375)
    va = a[:, 9:13] != NODATA
    vb = b[:, 0:4] != NODATA
    assert not (va & vb).any(), "a pixel carries data in both states"
    assert (va | vb)[:10].all(), "a pixel inside the union is nodata"
    assert (a[:10, 11:13] == NODATA).all()  # AA's spill cut away
    assert int((a == 1).sum()) == 1  # only AA's own irrigated pixel remains


# --------------------------------------------------------------------------- #
# 4-class product
# --------------------------------------------------------------------------- #
def test_4class_names_keep_state_and_year_positions():
    """The _4class suffix leaves state and year at split('_') indices 3 and 4,
    which every stage parses."""
    d = _description("MT", 2025, "4class")
    assert d == "IrrMapper_v1_2_MT_2025_4class"
    assert d.split("_")[3:5] == ["MT", "2025"]
    assert _product_of(d) == "4class"
    assert _product_of(_description("MT", 2025)) == "binary"


def test_partition_one_4class_fills_from_4class_neighbour(raw):
    """A 4-class file is filled from the neighbour's 4-class file, never from
    the binary file of the same state-year sitting in the same directory."""
    raw_dir, out_dir, bdir = raw
    out_dir.mkdir()
    a = np.full((11, 13), 2, dtype="uint8")  # uncultivated
    a[:, 0] = NODATA
    a[-1, :] = NODATA
    a[:, 11:13] = 3  # AA's 4-class spill over BB: wetland
    _write(raw_dir / "IrrMapper_v1_2_AA_2021_4class.tif", a, -15, 315)
    b = np.full((11, 13), 1, dtype="uint8")  # rainfed
    b[:, 2:4] = NODATA
    b[-1, :] = NODATA
    _write(raw_dir / "IrrMapper_v1_2_BB_2021_4class.tif", b, 255, 315)
    desc, n_in, n_hole, filled, left = partition_one(
        "IrrMapper_v1_2_BB_2021_4class",
        str(raw_dir),
        str(out_dir),
        str(bdir),
        NEIGHBOURS,
        STATES,
    )
    assert (n_in, n_hole, filled, left) == (100, 20, 20, 0)
    with rasterio.open(out_dir / "IrrMapper_v1_2_BB_2021_4class.tif") as ds:
        out = ds.read(1)
    assert (out[:10, 2:4] == 3).all()  # from AA's 4-class spill, not binary 1
    assert (out[:, 0:2] == NODATA).all()


def test_file_stats_4class_counts_classes(tmp_path):
    arr = np.array([[0, 1, 2, 3], [3, 3, NODATA, NODATA]], dtype="uint8")
    path = tmp_path / "IrrMapper_v1_2_AA_2021_4class.tif"
    _write(path, arr, 15, 75)
    rec = file_stats(str(path))
    assert rec["product"] == "4class"
    assert (
        rec["n_irrigated"],
        rec["n_rainfed"],
        rec["n_uncultivated"],
        rec["n_wetland"],
    ) == (1, 1, 1, 3)
    assert rec["n_nodata"] == 2 and rec["n_other_values"] == 0
    assert rec["irrigated_frac"] == pytest.approx(1 / 6)


def test_file_stats_binary_flags_class_values(tmp_path):
    """A 2 or 3 in a binary file is an invalid value."""
    arr = np.array([[0, 1, 2, 3]], dtype="uint8")
    path = tmp_path / "IrrMapper_v1_2_AA_2021.tif"
    _write(path, arr, 15, 45)
    rec = file_stats(str(path))
    assert rec["n_other_values"] == 2


@pytest.fixture
def albers(tmp_path):
    """Partitioned binary and 4-class files for two states, 2025 and 2026."""
    bdir = tmp_path / "bounds"
    bdir.mkdir()
    for st in STATES:
        (bdir / f"{st}.fgb").write_bytes(b"fgb")
    dirs = {"binary": tmp_path / "bin", "4class": tmp_path / "four"}
    for product, d in dirs.items():
        d.mkdir()
        (d / "grids.json").write_text("{}")
        for st in STATES:
            for yr in (2025, 2026):
                _write(
                    d / (_description(st, yr, product) + ".tif"),
                    np.zeros((2, 2), dtype="uint8"),
                    15,
                    75,
                )
    out = tmp_path / "deposit"
    out.mkdir()
    (out / "README.md").write_text("readme")
    return dirs, bdir, out


def test_package_4class_state_zip_and_merged_sums(albers):
    """4-class state zips hold only 4-class files for the requested years, and
    the checksum lists keep the binary entries written before."""
    import zipfile

    dirs, bdir, out = albers
    package(str(dirs["binary"]), str(out), str(bdir), STATES, years=[2025])
    package(
        str(dirs["4class"]), str(out), str(bdir), STATES, product="4class", years=[2025]
    )
    with zipfile.ZipFile(out / "IrrMapper_v1_2_AA_4class.zip") as z:
        tifs = [n for n in z.namelist() if n.endswith(".tif")]
    assert tifs == ["IrrMapper_v1_2_AA_2025_4class.tif"]
    sums = (out / "SHA256SUMS_zip.txt").read_text()
    for name in ("IrrMapper_v1_2_AA.zip", "IrrMapper_v1_2_AA_4class.zip"):
        assert name in sums
    assert "2026" not in (out / "SHA256SUMS_tif.txt").read_text()


def test_package_year_holds_both_products_for_every_state(albers):
    import zipfile

    dirs, bdir, out = albers
    package_year(
        2026, {k: str(v) for k, v in dirs.items()}, str(out), str(bdir), states=STATES
    )
    with zipfile.ZipFile(out / "IrrMapper_v1_2_2026.zip") as z:
        names = set(z.namelist())
    assert {"README.md", "grids.json", "boundary_AA.fgb", "boundary_BB.fgb"} <= names
    tifs = sorted(n for n in names if n.endswith(".tif"))
    assert tifs == [
        "IrrMapper_v1_2_AA_2026.tif",
        "IrrMapper_v1_2_AA_2026_4class.tif",
        "IrrMapper_v1_2_BB_2026.tif",
        "IrrMapper_v1_2_BB_2026_4class.tif",
    ]
    assert "IrrMapper_v1_2_2026.zip" in (out / "SHA256SUMS_zip.txt").read_text()


def test_package_year_requires_every_state(albers):
    dirs, bdir, out = albers
    os.remove(dirs["4class"] / "IrrMapper_v1_2_BB_2026_4class.tif")
    with pytest.raises(FileNotFoundError, match="BB"):
        package_year(
            2026,
            {k: str(v) for k, v in dirs.items()},
            str(out),
            str(bdir),
            states=STATES,
        )
