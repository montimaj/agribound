"""
21 — Compare and Audit Published FTW Polygons (small AOI)

Downloads the published Fields of The World (FTW) global prediction polygons
for a small study area with ``agribound.query_ftw`` and compares the two
editions for 2024 and 2025. Set ``YEAR`` or pass ``--year`` for one year.

    1. Query both editions without filtering. First-edition ``confidence``
       measures reliability in a 500 m cell. Second-edition ``score`` is
       mean field probability inside the original polygon (0-100).
    2. Count fields with zero, one or several overlaps in the other edition
       and map the shared and exclusive hectares. Only positive area inside
       the box counts. A small overlap can result from a boundary shift.
    3. Sample second-edition field probabilities over whole first-edition
       fields with no overlap. FTW applies its 10 % threshold to new
       candidates, along with size and cropland filters. Sampling the old
       boundaries cannot establish which candidates were rejected or which
       edition is more accurate. Set ``CHECK_PROBABILITIES = False`` or pass
       ``--no-probabilities`` to skip the raster reads.
    4. If available, use the NMOSE WUCB polygons or another reference layer
       with ``agribound.evaluate`` (one-to-one IoU matching, size classes,
       bootstrap intervals, 10 m boundary tolerance). Compare both editions
       with all layers restricted to the box by the same rule
       (representative point inside the box).

Default AOI: 106.80-106.75 W, 34.60-34.65 N near Belen (Valencia County, New
Mexico), in the Middle Rio Grande Conservancy District. Vintage mismatch:
the FTW polygons are predictions for 2024 and 2025, while
the registry is older: most filled ``Source`` values cite 2011-2016 NAIP
and/or CDL imagery (387 of the 15,075 filled values over the whole registry
cite only an OSE shapefile or "CW", without an imagery year); it is empty
for every polygon of the default AOI (the script prints it). Fields that
changed in between count as errors, so the scores measure agreement with an
older registry, not only FTW's error. NMOSE may not include every field in
the box (``count_fp_unassigned`` = FTW polygons overlapping no reference
polygon).

Other regions: ``--bbox=minx,miny,maxx,maxy --reference PATH``. Without a
reference layer the script skips the reference audit.

Set ``SHOW_HISTORY = True`` or pass ``--history`` for a second-edition time
series. Each year's IDs are independent. Imagery gaps and processing changes
affect comparisons.

Prerequisites:
    pip install -e . matplotlib
    Network access to Source Cooperative (no model weights or Earth Engine)
    Optional NMOSE shapefile at "examples/NMOSE Field Boundaries/WUCB ag polys.shp"
    Run from the repository root: python examples/21_published_ftw_audit.py

Fields of The World and Taylor Geospatial (CC BY 4.0)
https://source.coop/ftw/global-data and https://source.coop/ftw/global-data-2e
https://source.coop/ftw/global-data-2e/vector
https://source.coop/ftw/global-data-2e/raster
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import box

import agribound
from agribound.evaluate import evaluate
from agribound.ftw_arrow import RECOMMENDED_MIN_CONFIDENCE
from agribound.visualize import show_comparison

# Paths below are relative to the repository root. The notebook version of this
# script runs from examples/notebooks/, so it changes to the repository root first.
if Path.cwd().name == "notebooks" and Path.cwd().parent.name == "examples":
    os.chdir(Path.cwd().parents[1])

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("urllib3").setLevel(logging.CRITICAL)
logging.getLogger("httpx").setLevel(logging.WARNING)

# --- Configuration ---
NMOSE_SHAPEFILE = "examples/NMOSE Field Boundaries/WUCB ag polys.shp"
OUTPUT_DIR = Path("outputs/published_ftw_audit")
DEFAULT_BBOX = "-106.80,34.60,-106.75,34.65"  # near Belen, NM
YEAR = None  # None for both years, or 2024 or 2025
CHECK_PROBABILITIES = True
MIN_FIELD_PROBABILITY = 0.10
FTW_ROOT = "us-west-2.opendata.source.coop/ftw/global-data-2e"
SHOW_HISTORY = False
HISTORY_YEARS = (2018, 2020, 2025)
BOUNDARY_TOLERANCE_M = 10.0


def inside_bbox(gdf, bbox):
    """Rows whose representative point lies inside the EPSG:4326 *bbox*."""
    points = gdf.geometry.to_crs(epsg=4326).representative_point()
    return gdf[points.within(box(*bbox)).to_numpy()].copy()


def fmt(value, digits=3):
    """Format a metric (NaN-safe)."""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def parse_args(argv=None):
    """Parse command-line arguments (none are read inside Jupyter)."""
    parser = argparse.ArgumentParser(description="Audit published FTW polygons.")
    parser.add_argument("--bbox", default=DEFAULT_BBOX, help="minx,miny,maxx,maxy (EPSG:4326).")
    parser.add_argument("--year", type=int, default=YEAR, choices=[2024, 2025])
    parser.add_argument(
        "--no-probabilities",
        dest="probabilities",
        action="store_false",
        default=CHECK_PROBABILITIES,
        help="Skip sampling the second-edition probability rasters.",
    )
    parser.add_argument(
        "--history",
        action="store_true",
        default=SHOW_HISTORY,
        help="Also plot a second-edition time series for the same box.",
    )
    parser.add_argument("--reference", default=NMOSE_SHAPEFILE, help="Reference polygons.")
    parser.add_argument("--bootstrap", type=int, default=200, help="Bootstrap resamples.")
    if argv is None and "ipykernel" in sys.modules:
        argv = []  # Jupyter passes its own kernel arguments in sys.argv
    return parser.parse_args(argv)


def show_in_notebook(web_map):
    """Display *web_map* inline when this file runs as a Jupyter notebook."""
    if "ipykernel" in sys.modules:
        from IPython.display import display

        display(web_map)


def query_layer(edition, year, bbox, tag):
    """Save whole fields and the query record for one edition and year."""
    return agribound.query_ftw(
        study_area=bbox,
        edition=edition,
        year=year,
        clip=False,
        output_path=OUTPUT_DIR / f"ftw_edition{edition}_{year}_{tag}.parquet",
    )


def compare_footprints(first, second, bbox):
    """Count positive-area overlaps per field and map the shared and exclusive hectares."""
    clipped = [
        fields.geometry.to_crs(4326).make_valid().intersection(box(*bbox)).to_crs(6933)
        for fields in (first, second)
    ]
    left, right = (fields.to_numpy() for fields in clipped)
    i, j = shapely.STRtree(right).query(left, predicate="intersects")
    shared = shapely.area(shapely.intersection(left[i], right[j])) > 0
    a, b = (fields.union_all() for fields in clipped)
    common = a.intersection(b)
    total = a.area + b.area - common.area
    summary = {
        "first_ha": a.area / 10_000,
        "second_ha": b.area / 10_000,
        "both_ha": common.area / 10_000,
        "first_only_ha": (a.area - common.area) / 10_000,
        "second_only_ha": (b.area - common.area) / 10_000,
        "footprint_iou": common.area / total if total else None,
    }
    for label, fields, indices in (("first", left, i), ("second", right, j)):
        counts = np.bincount(indices[shared], minlength=len(fields))
        inside = shapely.area(fields) > 0
        summary[f"{label}_polygons"] = len(fields)
        summary[f"{label}_in_box"] = int(inside.sum())
        summary[f"{label}_no_overlap"] = int((inside & (counts == 0)).sum())
        summary[f"{label}_one_overlap"] = int((counts == 1).sum())
        summary[f"{label}_multiple_overlaps"] = int((counts > 1).sum())
        if label == "first":
            unmatched = first.loc[inside & (counts == 0)]
    parts = gpd.GeoSeries([a.difference(b), common, b.difference(a)], crs=6933)
    return summary, parts, unmatched


def probability_tiles(fields, year):
    """Find second-edition tiles intersecting the whole fields using the compact index."""
    import pyarrow.fs as fs
    import pyarrow.parquet as pq

    xmin, ymin, xmax, ymax = fields.to_crs(4326).total_bounds
    index = pq.read_table(
        f"{FTW_ROOT}/index/raster-lite.parquet",
        filesystem=fs.S3FileSystem(anonymous=True, region="us-west-2"),
        columns=["tile_key"],
        filters=[
            ("year", "=", year),
            ("xmax", ">=", xmin),
            ("ymax", ">=", ymin),
            ("xmin", "<=", xmax),
            ("ymin", "<=", ymax),
        ],
    )
    for key in sorted(index["tile_key"].to_pylist()):
        folder = f"zone={key[:2]}/gzd={key[:3]}/{key}"
        yield f"s3://{FTW_ROOT}/raster/{year}/{folder}/{key}.tif"


def field_probabilities(fields, tiles):
    """Sample band 1 at pixel centres, skipping fields without complete single-tile coverage."""
    import rasterio
    from rasterio.mask import mask

    means = np.full(len(fields), np.nan)
    with rasterio.Env(
        AWS_NO_SIGN_REQUEST="YES", AWS_REGION="us-west-2", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"
    ):
        for path in tiles:
            with rasterio.open(path) as src:
                shapes = fields.geometry.to_crs(src.crs).make_valid()
                # Tiles overlap at their edges. Sample each whole field just once.
                covered = shapes.covered_by(box(*src.bounds)) & np.isnan(means)
                for i in np.flatnonzero(covered):
                    pixels, _ = mask(src, [shapes.iloc[i]], indexes=1, crop=True, filled=False)
                    if pixels.count():
                        means[i] = pixels.mean() / 255
            if np.isfinite(means).all():
                break
    return means


def explain_disagreement(unmatched, year):
    """Compare old field outlines with the probability threshold used for new candidates."""
    tiles = probability_tiles(unmatched, year) if len(unmatched) else []
    means = field_probabilities(unmatched, tiles)
    measured = int(np.isfinite(means).sum())
    below = int((means < MIN_FIELD_PROBABILITY).sum())
    skipped = len(unmatched) - measured
    print(f"First-edition fields with no overlap in {year} and a complete sample: {measured}.")
    if measured:
        print(
            f"{below} of {measured} ({below / measured:.1%}) averaged below "
            f"{MIN_FIELD_PROBABILITY:.0%} field probability in the second edition."
        )
        print("FTW applies this threshold to new candidates. These samples use old boundaries.")
    if skipped:
        print(f"Skipped {skipped} fields without a complete tile or a pixel centre inside.")
    return {
        "threshold": MIN_FIELD_PROBABILITY,
        "sampled": measured,
        "below_threshold": below,
        "unsampled": skipped,
    }


def plot_fields(layers, bbox, title, path, *, disagreement=None, by_score=False):
    """Draw the same extent in every panel, with one colour scale for the time series."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch

    aoi = gpd.GeoSeries([box(*bbox)], crs=4326)
    crs = aoi.estimate_utm_crs()
    xmin, ymin, xmax, ymax = aoi.to_crs(crs).total_bounds
    panels = len(layers) + int(disagreement is not None)
    fig, axes = plt.subplots(
        1, panels, figsize=(4.6 * panels, 6.7), layout="constrained", squeeze=False
    )
    axes = axes[0]
    scale = ScalarMappable(norm=Normalize(0, 100), cmap="viridis")
    for i, (label, fields) in enumerate(layers.items()):
        ax = axes[i]
        if not fields.empty:
            style = (
                {"column": "score", "cmap": scale.cmap, "norm": scale.norm}
                if by_score
                else {"color": ("#efac62", "#76addb")[i]}
            )
            clipped = fields.geometry.make_valid().intersection(box(*bbox))
            fields.set_geometry(clipped).to_crs(crs).plot(
                ax=ax, linewidth=0.45, edgecolor="#203446", **style
            )
        ax.set_title(f"{label}   ·   {len(fields)} polygons", loc="left", fontsize=11)
    if disagreement is not None:
        ax = axes[-1]
        ax.set_title("Where the maps disagree", loc="left", fontsize=11)
        legend = []
        for geom, name, color in zip(
            disagreement,
            ("First only", "Both", "Second only"),
            ("#ce702f", "#117271", "#8261aa"),
            strict=True,
        ):
            if geom.area:
                gpd.GeoSeries([geom], crs=disagreement.crs).to_crs(crs).plot(ax=ax, color=color)
            legend.append(Patch(color=color, label=f"{name}\n{geom.area / 10_000:.1f} ha"))
        ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, fontsize=8)
    for ax in axes:
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xlabel="", ylabel="")
        ax.set_facecolor("#f0f3f4")
        ax.set_xticks([])
        ax.set_yticks([])
        if xmax - xmin > 4_000:
            x, y = xmin + 0.035 * (xmax - xmin), ymin + 0.04 * (ymax - ymin)
            ax.plot([x, x + 500], [y, y], color="#203446", linewidth=2)
            ax.text(x + 250, y + 0.01 * (ymax - ymin), "500 m", ha="center", fontsize=8)
    fig.suptitle(title, fontsize=15)
    if by_score:
        fig.colorbar(scale, ax=axes.tolist(), shrink=0.8, label="FTW field score (0–100)")
    fig.supxlabel("Fields of The World   ·   Taylor Geospatial   ·   CC BY 4.0", fontsize=9)
    fig.savefig(path, dpi=180)
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)


def audit_reference(layers, reference, bbox, bootstrap, tag):
    """Evaluate both sets of whole fields against the same reference selection."""
    if "Source" in reference:
        print("Reference sources", reference["Source"].fillna("(empty)").value_counts().to_dict())
    results = {}
    for edition, fields in layers.items():
        sample = inside_bbox(fields, bbox)
        print(
            f"{edition} audit includes {len(sample)} predictions and {len(reference)} references."
        )
        results[edition] = evaluate(
            sample,
            reference,
            size_bins="auto",
            bootstrap=bootstrap,
            boundary_tolerance_m=BOUNDARY_TOLERANCE_M,
        )

    print(f"\n{'IoU >= 0.5':<24} {'First edition':>24} {'Second edition':>24}")
    for key in ("precision", "recall", "f1", "area_weighted_recall", "boundary_f1"):
        cells = []
        for metrics in results.values():
            limits = (metrics.get("bootstrap") or {}).get("ci", {}).get(key)
            interval = f" [{fmt(limits[0])}, {fmt(limits[1])}]" if limits else ""
            cells.append(f"{fmt(metrics[key])}{interval}")
        print(f"{key:<24} {cells[0]:>24} {cells[1]:>24}")
    for key in ("count_tp", "count_fp", "count_fn", "count_fp_unassigned"):
        print(f"{key:<24}", " ".join(f"{m[key]:>24}" for m in results.values()))
    first, second = results.values()
    print(f"Median reference field size is {fmt(first['median_area_ha'], 2)} ha")
    print(f"\n{'Size class (ha)':<18} {'n':>5} {'First recall':>15} {'Second recall':>15}")
    for name, group in first["per_size_class"].items():
        other = second["per_size_class"][name]
        print(f"{name:<18} {group['n']:>5} {fmt(group['recall']):>15} {fmt(other['recall']):>15}")
    (OUTPUT_DIR / f"metrics_editions_{tag}.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )


def compare_year(year, bbox, area_tag, reference, args):
    """Explain the count difference and, if possible, audit both releases for one year."""
    print(f"\nFTW comparison for {year}")
    tag = f"{year}_{area_tag}"
    # 1. Published FTW polygons ----------------------------------------------------------
    first = query_layer(1, year, bbox, area_tag)
    second = query_layer(2, year, bbox, area_tag)
    layers = {"First edition": first, "Second edition": second}

    confidence = first["confidence"]
    print(f"First-edition confidence covers {confidence.notna().sum()} of {len(first)} fields.")
    print(
        f"Requiring known confidence >= {RECOMMENDED_MIN_CONFIDENCE:g} would keep "
        f"{confidence.ge(RECOMMENDED_MIN_CONFIDENCE).sum()}."
    )
    print(f"Second edition median field score is {fmt(second['score'].median(), 1)} out of 100.")
    print("Both maps include all predictions without thresholding.")

    # 2. Footprint overlap ------------------------------------------------------------------
    summary, parts, unmatched = compare_footprints(first, second, bbox)
    print("\nFields with area in the box, grouped by how many fields they overlap in the other map")
    print(
        f"{'Edition':<10} {'In box':>8} {'None':>8} {'One':>8} {'Multiple':>10} {'Area (ha)':>12}"
    )
    for label in ("first", "second"):
        print(
            f"{label.title():<10} {summary[label + '_in_box']:>8} "
            f"{summary[label + '_no_overlap']:>8} {summary[label + '_one_overlap']:>8} "
            f"{summary[label + '_multiple_overlaps']:>10} {summary[label + '_ha']:>12.1f}"
        )
    print(
        f"Shared footprint covers {summary['both_ha']:.1f} ha. "
        f"Intersection over union is {fmt(summary['footprint_iou'])}."
    )

    # 3. Field probabilities ----------------------------------------------------------------
    if args.probabilities:
        summary["first_unmatched_probability"] = explain_disagreement(unmatched, year)
    (OUTPUT_DIR / f"footprints_{tag}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    location = " near Belen, New Mexico" if args.bbox == DEFAULT_BBOX else ""
    plot_fields(
        layers,
        bbox,
        f"FTW predictions{location} in {year}",
        OUTPUT_DIR / f"editions_{tag}.png",
        disagreement=parts,
    )

    # 4. Evaluation against the reference ----------------------------------------------------
    if reference is not None and not reference.empty:
        audit_reference(layers, reference, bbox, args.bootstrap, tag)
        # Use the audit selection for all three layers of the interactive reference map.
        layers = {label: inside_bbox(fields, bbox) for label, fields in layers.items()}
        layers["Reference"] = reference

    path = OUTPUT_DIR / f"map_editions_{tag}.html"
    web_map = show_comparison(list(layers.values()), labels=list(layers), output_html=str(path))
    show_in_notebook(web_map)
    print(f"\nToggle the layers in {path}")
    return second


def main():
    args = parse_args()
    if "ipykernel" not in sys.modules:
        # The script saves PNGs and needs no desktop display or Tk installation.
        os.environ.setdefault("MPLBACKEND", "Agg")
    bbox = tuple(float(v) for v in args.bbox.split(","))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    area_tag = "_".join(f"{v:g}" for v in bbox)
    reference = None
    if Path(args.reference).exists():
        reference = inside_bbox(gpd.read_file(args.reference), bbox)
    if reference is None or reference.empty:
        print(f"Skipping the reference audit. No reference fields available from {args.reference}.")

    years = (args.year,) if args.year else (2024, 2025)
    second = {year: compare_year(year, bbox, area_tag, reference, args) for year in years}
    if args.history:
        history = {
            year: second[year] if year in second else query_layer(2, year, bbox, area_tag)
            for year in HISTORY_YEARS
        }
        location = " near Belen, New Mexico" if args.bbox == DEFAULT_BBOX else ""
        plot_fields(
            history,
            bbox,
            f"Second-edition predictions{location} over time",
            OUTPUT_DIR / f"history_{area_tag}.png",
            by_score=True,
        )


if __name__ == "__main__":
    main()
