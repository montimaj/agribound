"""Offline checks for the disagreement analysis in Example 21."""

from __future__ import annotations

import json
from importlib import import_module

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

audit = import_module("examples.21_published_ftw_audit")


def fields(*shapes):
    return gpd.GeoDataFrame(geometry=list(shapes), crs=4326)


def test_split_edge_contact_and_whole_unmatched_fields():
    # The left field is split. The right field meets both maps only at edges.
    first = fields(box(0, 0, 2, 1), box(2, 0, 3, 2), box(4, 0, 5, 1))
    first.index = [3, 5, 8]
    second = fields(box(0, 0, 1, 1), box(1, 0, 2, 1), box(3, 0, 4, 1))
    summary, parts, unmatched = audit.compare_footprints(first, second, (0, 0, 4, 1))
    assert summary["first_in_box"] == 2
    assert summary["first_multiple_overlaps"] == 1
    assert summary["first_no_overlap"] == summary["second_no_overlap"] == 1
    assert summary["second_one_overlap"] == 2
    assert summary["footprint_iou"] == pytest.approx(0.5)
    assert parts.area.tolist() == pytest.approx([parts.area.iloc[0] * n for n in (1, 2, 1)])
    assert unmatched.index.tolist() == [5]
    assert unmatched.geometry.iloc[0].bounds == (2, 0, 3, 2)
    json.dumps(summary, allow_nan=False)


def test_empty_editions_and_overlapping_fields():
    empty = fields()
    summary, _, unmatched = audit.compare_footprints(empty, empty, (0, 0, 2, 1))
    assert summary["footprint_iou"] is None
    assert audit.explain_disagreement(unmatched, 2025)["sampled"] == 0
    overlapping = fields(box(0, 0, 1.5, 1), box(1, 0, 2, 1))
    summary, parts, unmatched = audit.compare_footprints(overlapping, empty, (0, 0, 2, 1))
    assert len(unmatched) == summary["first_no_overlap"] == 2
    assert summary["first_only_ha"] == pytest.approx(parts.iloc[0].area / 10_000)
    assert summary["first_ha"] < overlapping.to_crs(6933).area.sum() / 10_000
    assert summary["footprint_iou"] == 0


def test_probability_means_use_interior_band_and_exclude_unsampled(tmp_path, monkeypatch):
    path = tmp_path / "tile.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        crs=4326,
        transform=from_origin(0, 1, 1, 1),
        width=3,
        height=1,
        count=2,
        dtype="uint8",
    ) as tile:
        tile.write(np.array([[[0, 50, 255]], [[255, 255, 255]]], dtype="uint8"))
    unmatched = fields(box(0, 0, 2, 1), box(2, 0, 3, 1), box(-1, 0, 1, 1), box(0, 0, 0.1, 0.1))
    means = audit.field_probabilities(unmatched, [path])
    assert means[:2] == pytest.approx([25 / 255, 1.0])
    assert np.isnan(means[2:]).all()
    monkeypatch.setattr(audit, "probability_tiles", lambda fields, year: [path])
    assert audit.explain_disagreement(unmatched, 2024) == {
        "threshold": 0.1,
        "below_threshold": 1,
        "sampled": 2,
        "unsampled": 2,
    }


def test_audit_uses_same_reference_for_both_editions(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUTPUT_DIR", tmp_path)
    reference = fields(box(-106.79, 34.61, -106.78, 34.62), box(-106.77, 34.61, -106.76, 34.62))
    layers = {"First edition": reference, "Second edition": reference.iloc[:1]}
    audit.audit_reference(layers, reference, (-106.8, 34.6, -106.75, 34.65), 0, "test")
    results = json.loads((tmp_path / "metrics_editions_test.json").read_text(encoding="utf-8"))
    assert results["First edition"]["recall"] == 1.0
    assert results["Second edition"]["recall"] == 0.5
