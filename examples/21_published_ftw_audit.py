"""
21 — Compare and audit two editions of published FTW polygons

Compare the same year and study area in both Fields of The World (FTW)
editions. Choose 2024 or 2025, the two years they share. The default box
covers part of the Rio Grande valley near Belen, New Mexico. Both queries
keep all predictions. First-edition confidence measures reliability in
a 500 m cell. Second-edition score measures mean field probability inside
a polygon. A threshold on one cannot be transferred to the other.

The maps and area summary use the part of each field inside the box.
Footprint overlap measures agreement in mapped area. It cannot tell you
whether one edition drew better boundaries or split fields correctly.
For a second-edition time series set SHOW_HISTORY = True or use --history.
Each year's IDs are independent. Imagery gaps, particularly in the early
years, and changes in processing can affect the comparison.

If a reference layer is available, evaluate both editions with the same
one-to-one matching, size classes, bootstrap intervals and 10 m boundary
tolerance. The audit keeps whole polygons whose representative points lie
inside the box. The default NMOSE registry is older than the predictions.
Many populated Source values cite 2011–2016 imagery and the default area
has missing dates. Land-use changes and incomplete reference coverage can
affect all metrics. The comparison runs without the shapefile.

Run from the repository root with python examples/21_published_ftw_audit.py
after installing this checkout and matplotlib. Use --bbox=minx,miny,maxx,maxy
and --reference PATH for another region. Network access to Source Cooperative
is required. No model weights or Earth Engine credentials are needed.
Fields of The World and Taylor Geospatial (CC BY 4.0)
https://source.coop/ftw/global-data and https://source.coop/ftw/global-data-2e
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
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
YEAR = 2024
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
    """Measure mapped area inside the box, counting overlapping polygons only once."""
    footprints = []
    for fields in (first, second):
        clipped = fields.geometry.make_valid().intersection(box(*bbox))
        footprints.append(clipped.to_crs(6933).union_all())
    a, b = footprints
    common = a.intersection(b).area
    total = a.union(b).area
    return {
        "first_polygons": len(first),
        "second_polygons": len(second),
        "first_ha": a.area / 10_000,
        "second_ha": b.area / 10_000,
        "both_ha": common / 10_000,
        "footprint_iou": common / total if total else None,
    }


def plot_fields(layers, bbox, title, path, *, by_score=False):
    """Draw the same extent in every panel, with one colour scale for the time series."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    aoi = gpd.GeoSeries([box(*bbox)], crs=4326)
    crs = aoi.estimate_utm_crs()
    xmin, ymin, xmax, ymax = aoi.to_crs(crs).total_bounds
    fig, axes = plt.subplots(
        1, len(layers), figsize=(4.6 * len(layers), 6), layout="constrained", squeeze=False
    )
    scale = ScalarMappable(norm=Normalize(0, 100), cmap="viridis")
    for i, (label, fields) in enumerate(layers.items()):
        ax = axes[0, i]
        if not fields.empty:
            style = (
                {"column": "score", "cmap": scale.cmap, "norm": scale.norm}
                if by_score
                else {"color": ("#efac62", "#76addb")[i]}
            )
            fields.to_crs(crs).plot(ax=ax, linewidth=0.45, edgecolor="#203446", **style)
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xlabel="", ylabel="")
        ax.set_title(f"{label}   ·   {len(fields)} polygons", loc="left", fontsize=11)
        ax.set_facecolor("#f0f3f4")
        ax.set_xticks([])
        ax.set_yticks([])
        if xmax - xmin > 4_000:
            x, y = xmin + 0.035 * (xmax - xmin), ymin + 0.04 * (ymax - ymin)
            ax.plot([x, x + 500], [y, y], color="#203446", linewidth=2)
            ax.text(x + 250, y + 0.01 * (ymax - ymin), "500 m", ha="center", fontsize=8)
    fig.suptitle(title, fontsize=15)
    if by_score:
        fig.colorbar(scale, ax=axes[0].tolist(), shrink=0.8, label="FTW field score (0–100)")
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


def main():
    """Compare the editions, then run the optional time series and reference audit."""
    args = parse_args()
    bbox = tuple(float(v) for v in args.bbox.split(","))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    area_tag = "_".join(f"{v:g}" for v in bbox)
    tag = f"{args.year}_{area_tag}"
    first = query_layer(1, args.year, bbox, area_tag)
    second = query_layer(2, args.year, bbox, area_tag)
    layers = {"First edition": first, "Second edition": second}

    confidence = first["confidence"]
    print(f"First-edition confidence covers {confidence.notna().sum()} of {len(first)} fields.")
    print(
        f"Requiring known confidence >= {RECOMMENDED_MIN_CONFIDENCE:g} would keep "
        f"{confidence.ge(RECOMMENDED_MIN_CONFIDENCE).sum()}."
    )
    print(f"Second edition median field score is {fmt(second['score'].median(), 1)} out of 100.")
    print("Both maps include all predictions without thresholding.")
    summary = compare_footprints(first, second, bbox)
    print(f"\n{'Edition':<18} {'Polygons':>9} {'Area in box (ha)':>18}")
    print(f"{'First':<18} {len(first):>9} {summary['first_ha']:>18.1f}")
    print(f"{'Second':<18} {len(second):>9} {summary['second_ha']:>18.1f}")
    print(
        f"Shared footprint covers {summary['both_ha']:.1f} ha. "
        f"Intersection over union is {fmt(summary['footprint_iou'])}."
    )
    (OUTPUT_DIR / f"footprints_{tag}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    location = " near Belen, New Mexico" if args.bbox == DEFAULT_BBOX else ""
    plot_fields(
        layers,
        bbox,
        f"FTW predictions{location} in {args.year}",
        OUTPUT_DIR / f"editions_{tag}.png",
    )

    if args.history:
        history = {
            year: second if year == args.year else query_layer(2, year, bbox, area_tag)
            for year in HISTORY_YEARS
        }
        plot_fields(
            history,
            bbox,
            f"Second-edition predictions{location} over time",
            OUTPUT_DIR / f"history_{area_tag}.png",
            by_score=True,
        )

    reference = None
    if Path(args.reference).exists():
        reference = inside_bbox(gpd.read_file(args.reference), bbox)
    if reference is None or reference.empty:
        print(
            f"\nSkipping the reference audit. No reference fields available from {args.reference}."
        )
    else:
        audit_reference(layers, reference, bbox, args.bootstrap, tag)
        # Use the audit selection for all three layers of the interactive reference map.
        layers = {label: inside_bbox(fields, bbox) for label, fields in layers.items()}
        layers["Reference"] = reference

    path = OUTPUT_DIR / f"map_editions_{tag}.html"
    web_map = show_comparison(list(layers.values()), labels=list(layers), output_html=str(path))
    show_in_notebook(web_map)
    print(f"\nToggle the layers in {path}")


if __name__ == "__main__":
    main()
