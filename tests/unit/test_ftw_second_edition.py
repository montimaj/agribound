"""Offline second-edition queries against a miniature Source Cooperative tree."""

from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import pyarrow.fs as fs
import pytest
from click.testing import CliRunner
from shapely.geometry import box

from agribound import ftw_arrow, query_ftw
from agribound.cli import main

AOI = (-0.5, 1.0, 0.5, 2.0)


@pytest.fixture
def ftw_store(tmp_path, monkeypatch):
    """Keep actual index and Arrow reads, replacing only the S3 filesystem."""
    root = tmp_path / "us-west-2.opendata.source.coop" / "ftw" / "global-data-2e"
    (root / "index").mkdir(parents=True)
    rows = []

    def partition(year, zone, bounds, polygons, scores):
        name = f"vector/{year}/zone={zone:02}/utm{zone:02}.parquet"
        rows.append(
            {
                "href": f"https://data.source.coop/ftw/global-data-2e/{name}",
                "year": year,
                "zone": zone,
                "xmin": bounds[0],
                "ymin": bounds[1],
                "xmax": bounds[2],
                "ymax": bounds[3],
            }
        )
        if not polygons:
            return  # Missing file outside the AOI must never be opened.
        gdf = gpd.GeoDataFrame(
            {
                "id": [f"{zone}-{i}" for i in range(len(polygons))],
                "collection": f"ftw-s2-{year}",
                "determination:datetime": pd.Timestamp(f"{year}-01-01", tz="UTC"),
                "determination:method": "auto-imagery",
                "metrics:area": 1.0,
                "metrics:perimeter": 2.0,
                "score": pd.array(scores, dtype="UInt8"),
            },
            geometry=polygons,
            crs="EPSG:4326",
        )
        (root / name).parent.mkdir(parents=True)
        gdf.to_parquet(root / name, index=False, write_covering_bbox=True)

    west = box(-0.6, 1.1, -0.1, 1.3)
    edge = box(-0.1, 1.4, 0.1, 1.5)
    east = box(0.2, 1.6, 0.4, 1.9)
    partition(2017, 30, (-6, 0, 0.1, 3), [west], [14])
    partition(2025, 30, (-6, 0, 0.1, 3), [west, edge, box(-5, 1, -4, 2)], [14, 50, 95])
    partition(2025, 31, (-0.1, 0, 6, 3), [edge, east], [50, 80])
    partition(2025, 32, (6, 0, 12, 3), [], [])
    pd.DataFrame(rows).to_parquet(root / "index" / "vector.parquet", index=False)
    local = fs.SubTreeFileSystem(tmp_path.as_posix(), fs.LocalFileSystem())
    monkeypatch.setattr(ftw_arrow, "_s3_filesystem", lambda bucket: local)
    return root


def test_index_selects_year_and_intersecting_zones(ftw_store, caplog):
    result = query_ftw(AOI, edition=2, year="2025")
    assert sorted(result.score) == [14, 50, 80]
    assert set(result.collection) == {"ftw-s2-2025"}
    assert "confidence" not in result
    assert result["agribound:clipped"].sum() == 1
    assert result.loc[result.score == 14, "metrics:area"].item() > 1.0
    info = result.attrs["ftw_query"]
    assert info["n_files_listed"] == 4 and info["n_files_opened"] == 2
    assert info["n_duplicates_dropped"] == 1
    assert info["edition"] == 2 and info["layout"] == "by-zone"
    assert info["source"].endswith("/global-data-2e/index/vector.parquet")
    assert [path.split("/")[-1] for path in info["partitions"]] == [
        "utm30.parquet",
        "utm31.parquet",
    ]
    early = query_ftw(AOI, edition=2, year=2017)
    assert early.attrs["ftw_query"]["n_files_opened"] == 1
    assert "2024, 2025" not in caplog.text


def test_all_years_keep_repeated_geometries_and_whole_edge_fields(ftw_store):
    result = query_ftw(AOI, edition=2, clip=False)
    assert result["determination:datetime"].dt.year.tolist() == [2017, 2025, 2025, 2025]
    assert "agribound:clipped" not in result
    assert result.total_bounds[0] == -0.6
    # Even an AOI wholly east of the zone edge needs the western partition.
    small = query_ftw((0.01, 1.41, 0.05, 1.44), edition=2, year=2025, clip=False)
    assert small.id.tolist() == ["30-1"]
    assert small.attrs["ftw_query"]["n_duplicates_dropped"] == 1
    hole = box(*AOI).difference(box(-0.15, 1.35, 0.15, 1.55))
    assert sorted(query_ftw(hole, edition=2, year=2025, clip=False).score) == [14, 80]


def test_score_filter_precedes_preview_and_projection(ftw_store):
    result = query_ftw(AOI, edition=2, year=2025, min_score=50, columns=["id"], max_features=1)
    assert list(result.columns) == ["id", "geometry"]
    assert result.id.tolist() == ["30-1"]
    assert query_ftw(AOI, edition=2, min_score=50.5).score.tolist() == [80]
    assert query_ftw(AOI, edition=2, min_score=100).empty


def test_empty_index_selection_preserves_schema(ftw_store):
    result = query_ftw((40, 1, 41, 2), edition=2, year=2017)
    assert result.empty and result.crs.to_epsg() == 4326
    assert {"collection", "score", "determination:datetime"} <= set(result)
    assert "confidence" not in result
    assert result.attrs["ftw_query"]["n_files_opened"] == 0


def test_explicit_file_and_tile_dir_bypass_index(ftw_store, monkeypatch):
    monkeypatch.setattr(ftw_arrow, "_s3_filesystem", lambda _: pytest.fail("unexpected network"))
    tile = ftw_store / "vector" / "2025" / "zone=30" / "utm30.parquet"
    for options in (
        {"source_url": str(tile)},
        {"source_url": str(tile.parent)},
        {"tile_dir": tile.parent},
    ):
        result = query_ftw(AOI, edition=2, min_score=30, columns=["id"], **options)
        assert result.id.tolist() == ["30-1"]
        assert list(result.columns) == ["id", "geometry"]


def test_score_filter_requires_score_in_local_data(tmp_path):
    tile = tmp_path / "without_score.parquet"
    gpd.GeoDataFrame({"id": ["a"]}, geometry=[box(*AOI)], crs=4326).to_parquet(
        tile, index=False, write_covering_bbox=True
    )
    for options in ({"source_url": str(tile)}, {"tile_dir": tmp_path}):
        with pytest.raises(ValueError, match="no 'score' column"):
            query_ftw(AOI, edition=2, min_score=20, **options)


def test_unexpected_index_source_fails_without_fallback(ftw_store):
    index = ftw_store / "index" / "vector.parquet"
    rows = pd.read_parquet(index)
    rows.loc[0, "href"] = "https://example.org/unrelated.parquet"
    rows.to_parquet(index, index=False)
    with pytest.raises(ValueError, match="Unexpected FTW"):
        query_ftw(AOI, edition=2, year=2017)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"edition": 3}, "edition must be"),
        ({"edition": 2, "year": 2016}, "2017-2025"),
        ({"edition": 2, "year": 2026}, "2017-2025"),
        ({"edition": 2, "year": 2020.5}, "2017-2025"),
        ({"edition": 2, "layout": "raw"}, "raw layout"),
        ({"edition": 2, "min_confidence": 69}, "no confidence"),
        ({"edition": 2, "keep_null_confidence": False}, "no confidence"),
        ({"edition": 2, "min_score": -1}, "0-100"),
        ({"edition": 2, "min_score": 101}, "0-100"),
        ({"edition": 2, "min_score": float("nan")}, "0-100"),
        ({"min_score": 50}, "requires FTW edition=2"),
    ],
)
def test_bad_options_fail_before_network(options, message, monkeypatch):
    monkeypatch.setattr(ftw_arrow, "_s3_filesystem", lambda _: pytest.fail("unexpected network"))
    with pytest.raises(ValueError, match=message):
        query_ftw(AOI, **options)


def test_cli_second_edition_export_and_provenance(ftw_store, tmp_path):
    path = tmp_path / "out.parquet"
    args = ["query-ftw", "--study-area", "bbox:-0.5,1,0.5,2", "--edition", "2", "--year", "2025"]
    result = CliRunner().invoke(main, [*args, "--min-score", "50", "-o", str(path)])
    assert result.exit_code == 0, result.output
    assert sorted(gpd.read_parquet(path).score) == [50, 80]
    record = json.loads(path.with_suffix(".parquet.provenance.json").read_text(encoding="utf-8"))
    assert record["parameters"]["edition"] == 2 and record["parameters"]["layout"] is None
    assert record["query"]["min_score"] == 50 and record["query"]["n_returned"] == 2
    assert len(record["query"]["partitions"]) == 2
    bad = CliRunner().invoke(main, [*args, "--min-confidence", "69"])
    assert bad.exit_code != 0 and "no confidence" in bad.output


def test_cli_reports_export_on_windows_code_page(ftw_store, tmp_path):
    path = tmp_path / "fields.gpkg"
    result = CliRunner(charset="cp1252").invoke(
        main,
        ["query-ftw", "--study-area", "bbox:-0.5,1,0.5,2", "--edition", "2", "-o", str(path)],
    )
    assert result.exit_code == 0, result.exception
    assert "Provenance" in result.output and len(gpd.read_file(path)) == 4


@pytest.mark.network
def test_live_second_edition_belen():
    result = query_ftw((-106.80, 34.60, -106.75, 34.65), year=2020, edition=2, min_score=20)
    assert not result.empty and result.score.between(20, 100).all()
    assert set(result.collection) == {"ftw-s2-2020"}
    info = result.attrs["ftw_query"]
    assert 0 < info["n_files_opened"] < info["n_files_listed"]
