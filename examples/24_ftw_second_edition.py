"""
24 — Compare published FTW second-edition boundaries near Belen, New Mexico

Query the same area in three years and draw the predictions at a common
scale. Each year is an independent prediction. Compare the shapes spatially
because field IDs do not persist across years. Differences in coverage,
especially in the early Sentinel-2 mosaics, can change the polygon counts.

The score is the mean field probability inside the full published polygon.
It stays the same when a polygon is clipped to the study area.

This example needs network access to Source Cooperative, agribound from this
checkout and matplotlib. It runs on CPU without Earth Engine credentials.
Run from the repository root with python examples/24_ftw_second_edition.py.
The GeoParquet files, query records and figure go to outputs/ftw_second_edition.
Data from Fields of The World and Taylor Geospatial (CC BY 4.0)
https://source.coop/ftw/global-data-2e
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from shapely.geometry import box

import agribound as ab

if Path.cwd().name == "notebooks" and Path.cwd().parent.name == "examples":
    os.chdir(Path.cwd().parents[1])

BOUNDS = (-106.80, 34.60, -106.75, 34.65)
YEARS = (2018, 2020, 2025)
OUTPUT_DIR = Path("outputs/ftw_second_edition")


def main() -> None:
    """Save each year's clipped boundaries and plot them at the same scale."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    aoi = gpd.GeoSeries([box(*BOUNDS)], crs="EPSG:4326")
    crs = aoi.estimate_utm_crs()
    xmin, ymin, xmax, ymax = aoi.to_crs(crs).total_bounds
    fig, axes = plt.subplots(1, len(YEARS), figsize=(12, 5.8), layout="constrained", squeeze=False)
    scale = ScalarMappable(norm=Normalize(0, 100), cmap="viridis")
    for ax, year in zip(axes[0], YEARS, strict=True):
        fields = ab.query_ftw(
            study_area=BOUNDS,
            year=year,
            edition=2,
            output_path=OUTPUT_DIR / f"belen_{year}.parquet",
        )
        print(f"{year}   {len(fields)} predicted polygons")
        if not fields.empty:
            fields.to_crs(crs).plot(
                ax=ax,
                column="score",
                cmap=scale.cmap,
                norm=scale.norm,
                linewidth=0.35,
                edgecolor="#263547",
            )
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax), aspect="equal", xlabel="", ylabel="")
        ax.set_title(f"{year}   ·   {len(fields)} polygons", loc="left")
        ax.set_facecolor("#edf1f2")
        ax.set_xticks([])
        ax.set_yticks([])
        # Projected coordinates are in metres, so the bar is identical on every map.
        x, y = xmin + 200, ymin + 220
        ax.plot([x, x + 500], [y, y], color="#263547", linewidth=2)
        ax.text(x + 250, y + 65, "500 m", ha="center", fontsize=8)
    fig.suptitle("Predicted field boundaries near Belen, New Mexico", fontsize=16)
    fig.colorbar(scale, ax=axes[0].tolist(), shrink=0.8, label="FTW field score (0–100)")
    fig.supxlabel(
        "Fields of The World, second edition   ·   Taylor Geospatial   ·   CC BY 4.0", fontsize=9
    )
    fig.savefig(OUTPUT_DIR / "belen.png", dpi=180)
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
