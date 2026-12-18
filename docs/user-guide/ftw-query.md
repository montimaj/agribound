# Query Published FTW Polygons

`agribound.query_ftw` retrieves the published Fields of The World (FTW) Global
prediction polygons (by default, PRUE predictions on Source Cooperative,
`source.coop/ftw/global-data`, CC-BY-4.0) for an area of interest. It is a
data-access helper: it does **not** run FTW inference, host FTW data, or turn
FTW predictions into a ground-truth product. To run an FTW model yourself, use
the `ftw` engine.

| Edition | Published years | Filter |
|---|---|---|
| [First](https://source.coop/ftw/global-data) (default) | 2024–2025 in the default layout | `min_confidence` for 500 m cell reliability |
| [Second](https://source.coop/ftw/global-data-2e) | 2017–2025 | `min_score` for mean field probability inside each polygon |

```python
import agribound as ab

ftw = ab.query_ftw(
    study_area="bbox:-106.80,34.60,-106.75,34.65",  # also a vector file, WKT, bbox tuple, geometry
    year=2024,
    clip=True,
    output_path="ftw_nm_2024.parquet",
)
```

```bash
agribound query-ftw --study-area "bbox:-106.80,34.60,-106.75,34.65" --year 2024 \
    --clip -o ftw_nm_2024.parquet
```

That query returned 335 polygons from the `US_NM` partition in about 20-30 s
in tests on 2026-09-26/27 (network-dependent). Keep AOIs small unless you
expect a large result; `max_features` limits the rows for previews.

## Second edition

Pass `edition=2` and a prediction year to retrieve one year's boundaries.

```python
import agribound as ab

fields = ab.query_ftw(
    study_area="bbox:-106.80,34.60,-106.75,34.65",
    edition=2,
    year=2020,
    output_path="belen_2020.parquet",
)
print(fields[["id", "collection", "score", "metrics:area"]].head())
```

```bash
agribound query-ftw --study-area "bbox:-106.80,34.60,-106.75,34.65" \
    --edition 2 --year 2020 -o belen_2020.parquet
```

Agribound reads the [published vector index](https://source.coop/ftw/global-data-2e/vector)
and checks each zone file's actual bounds against the study area. This includes
fields extending into the area from neighbouring UTM zones. PyArrow then
filters the matching files by polygon bounding box. The coordinates are WGS 84
longitude and latitude. The query record lists the index and selected file paths.
An explicit `source_url` or a local tile store bypasses index discovery.

The `score` is the mean field probability inside the original polygon, scaled
to 0-100. It stays unchanged after clipping. A score of 80 does not imply an
80 % chance that a boundary is correct. By default all scores are kept.
For example, `min_score=20` (CLI `--min-score 20`) keeps scores of 20 and
above. First-edition confidence thresholds have a different meaning and do
not apply. Edition 2 rejects `min_confidence`, `keep_null_confidence=False`
and `layout="raw"`.

Omit `year` to retrieve all nine years. Each year's predictions are independent,
so the same geometry can appear in multiple years. Group by
`determination:datetime` or `collection` and compare by spatial overlap.
The `id` column identifies a polygon within its year only. Imagery gaps in
2017–2019 and differences in processing, especially in 2017, can affect
counts and coverage. An empty result alone cannot establish the absence
of fields.

## Compare editions

[Example 17](https://github.com/montimaj/agribound/blob/main/examples/notebooks/17_query_published_ftw_polygons.ipynb)
uses synthetic GeoParquet files to show how a field split changes the polygon
count without changing the mapped area. It also demonstrates each edition's
filter offline.

[Example 21](https://github.com/montimaj/agribound/blob/main/examples/notebooks/21_published_ftw_audit.ipynb)
compares unfiltered predictions for 2024 and 2025. Set `YEAR` or pass `--year`
to select one year. The third panel shows hectares shared by both maps and
hectares unique to each. The table counts fields overlapping zero, one or
multiple fields in the other edition inside the study box. Only positive
area counts. Small overlaps can come from shifts in the boundaries.

For first-edition fields with no overlap, the example samples the second
edition's [field probability raster](https://source.coop/ftw/global-data-2e/raster)
at pixel centres inside each whole field. It reports how many average below
the publisher's 10 % extraction threshold. FTW applies the threshold to new
candidates. Sampling old outlines cannot establish why a particular field was
excluded. Fields without a complete tile or a pixel centre are reported
separately. Set `CHECK_PROBABILITIES = False` or pass `--no-probabilities`
to skip these additional reads.

Footprint intersection over union measures spatial agreement. To check
accuracy, pass `--reference PATH` to audit both editions against the same
reference boundaries. Check the reference dates and coverage before
interpreting precision and recall.

Set `SHOW_HISTORY = True` in the notebook or pass `--history` to the script
to compare second-edition predictions for 2018, 2020 and 2025.

## Clipping

`clip=True` (the default; CLI `--clip/--no-clip`) cuts polygons that cross
the AOI boundary to the AOI. Polygons inside the AOI are returned unchanged.
The published `metrics:area` and `metrics:perimeter` describe the whole
published polygon, so on every clipped polygon they are recomputed from the
clipped geometry: area in EPSG:6933 (m²) and geodesic perimeter on the WGS 84
ellipsoid (m), as `delineate()` computes them. The boolean column
`agribound:clipped` is True on those rows and False on the others. If a clip
returns a geometry collection, only its polygonal part is kept, and polygons
left with no area are dropped. With `clip=False` you get the whole published
polygons that intersect the AOI, with their published metrics and no
`agribound:clipped` column. With `columns=[...]` only the listed columns are
returned, so add `agribound:clipped` to the list if you need it.

!!! note "Changed in 1.0.0"
    Earlier versions clipped the geometry but kept the published whole-polygon
    `metrics:area` and `metrics:perimeter` on clipped polygons (when the
    source had these columns; the 0.1.x default `raw` layout has none).
    Area sums from such outputs overstate the area inside the AOI. In a
    Namoi query for 2024 (2026-09-28; 23 polygons clipped), the published
    `metrics:area` values summed to 1869.6 ha, while the returned (clipped)
    geometries cover 1516.9 ha.

## Provenance

With `output_path` (CLI `-o/--output`), `query_ftw` also writes
`<output_path>.provenance.json` (`provenance=True` by default; the CLI writes
it whenever `-o` is given and prints its path). The record
(`kind: "query_ftw"`, built by `agribound.ftw_query.query_provenance_record`)
holds:

- the query parameters. A study area given as a path, a `bbox:` or WKT
  string, or a bbox tuple is recorded as given; a geometry by its type and
  bounds; a GeoSeries or GeoDataFrame by its number of features;
- the AOI bounds in EPSG:4326;
- the resolved backend and source, and the counts `n_returned`,
  `n_duplicates_dropped` (when deduplicating) and `n_clipped` (when
  clipping). The PyArrow backend adds the numbers of files listed and
  opened, and the manifest backend the numbers of candidate tiles and tiles
  read;
- the package versions, the platform and the creation time.

The same query information is in `gdf.attrs["ftw_query"]`, and the path of
the record in `gdf.attrs["provenance_path"]`.

## Layouts

The following layouts apply to the first edition (the default).

| `layout` | Prefix | Content |
|---|---|---|
| `"by-admin-conf"` (default) | `predictions/vectors/alpha/results-by-admin-conf/` | fiboa-style GeoParquet partitioned by country (large countries by subdivision), with `id`, `geometry`, `bbox`, `metrics:area`, `metrics:perimeter`, `determination:datetime`, `determination:method`, `admin:country_code`, `admin:subdivision_code`, `confidence`. Years **2024 and 2025** (other years log a WARNING and return no rows). |
| `"raw"` | `predictions/vectors/alpha/results/` | the older output with `geometry`, `time`, `label` (`field`, `non_field_background`, `field_boundaries`) and `bbox`, without confidence |

`label` (default `"field"`) is applied when the data has a `label` column (the
`by-admin-conf` layout holds fields only). `year` filters on
`determination:datetime`, else a `year` or `time` column.

Only files whose data bounding box intersects the AOI are opened. The box of a
file is read from the Parquet row-group statistics of its `bbox` columns: the
GeoParquet `geo` metadata bbox is wrong for 396 of the 598 published files
(checked 2026-09-27), so it is used only when the statistics are missing. For
remote sources the boxes are cached in a small JSON index under
`$XDG_CACHE_HOME/agribound/ftw` (or `~/.cache/agribound/ftw`).

## Confidence

`confidence` is on a 0-100 scale: the 500 m PRUE confidence raster sampled at
each field's point-on-surface and rescaled. The dataset README recommends
`confidence >= 69` as a reliability filter. It describes 500 m cell-level
model reliability, not the geometric accuracy of a polygon.

```python
ftw = ab.query_ftw(study_area=..., year=2024, min_confidence=69, keep_null_confidence=False)
```

A null confidence means the confidence raster has no data in that cell, not a
low score, so nulls are kept by default (`keep_null_confidence=True`,
CLI `--keep-null-confidence/--drop-null-confidence`).

!!! warning "Confidence is missing for whole regions"
    In the published files (footer statistics, 2026-09-27) `confidence` is
    null for all 3,157,190 rows of `US_NM` (New Mexico) and for 99.7 % of
    `AU_NSW` (New South Wales). A `min_confidence` filter therefore keeps every
    polygon there (with the default `keep_null_confidence=True`, and a WARNING)
    or removes every polygon (`keep_null_confidence=False`); it cannot be used
    to select reliable polygons in those regions.

## Local manifest and tile mode

For offline or prefiltered workflows, query a prepared tile inventory:

```python
ftw = ab.query_ftw(
    study_area="area.geojson",
    year=2025,
    source_backend="manifest",
    manifest_path="path/to/ftw_tile_manifest.parquet",
    tile_dir="path/to/ftw_tiles",
)
```

The manifest must contain a tile path column (`tile_path`, `out_path`, `path`,
`url`, `href`, `uri`, `file` or `filename`) and either tile geometries or bbox
columns (`minx`, `miny`, `maxx`, `maxy`). If it has a `status` column, rows
marked `ok`, `exists`, `complete`, `completed`, `written` or `cached` are
preferred. `tile_dir` alone builds a manifest from the tiles' metadata. HTTP(S)
tiles are downloaded to `cache_dir` first.

Other options: `source_url` (PyArrow backend: a GeoParquet file, directory,
S3 prefix or glob; a `https://data.source.coop/ftw/global-data/...` URL is
read from the same path under
`s3://us-west-2.opendata.source.coop/tge-labs/ftw-global-data/`), `columns`,
`deduplicate` (default True: drops repeated polygons with the same normalized
geometry and, when it can be read, the same prediction year; the published
`id` is not used because it is not unique per polygon), `dst_crs`,
`output_format`.

## Interpretation

FTW polygons are model predictions. They are useful as comparison layers and
candidate field extents, but they should not be treated as ground truth without
fit-for-purpose validation. The agent's `query_published_ftw` and
`estimate_resolvability` tools use this function.

## References

- Kerner, H., et al. (2025). Fields of The World. *AAAI* 39(27), 28151-28159.
  <https://doi.org/10.1609/aaai.v39i27.35034>
- Taylor Geospatial (2026). [Fields of The World 2nd Edition, 2017–2025](https://taylorgeospatial.org/news/ftw-2nd-edition-global-field-boundaries/).
  [Dataset and limitations](https://source.coop/ftw/global-data-2e), CC BY 4.0.
- Robinson, C., et al. (2026). The first global agricultural field boundary
  map at 10m resolution. arXiv:2605.11055 (preprint; dataset
  <https://source.coop/ftw/global-data>, CC-BY-4.0).
- Muhawenayo, G., et al. (2026). PRUE: A practical recipe for field boundary
  segmentation at scale. arXiv:2603.27101.
