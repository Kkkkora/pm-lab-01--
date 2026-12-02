"""Acquire or restore the fixed Ufa snapshot and profile the spatial layers."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon, box, mapping, shape
from shapely.ops import transform

OSM_URL = "https://download.geofabrik.de/russia/volga-fed-district-261117.osm.pbf"
BOUNDARY_URL = (
    "https://nominatim.openstreetmap.org/lookup?osm_ids=R1549169&format=geojson&polygon_geojson=1"
)
POPULATION_URL = (
    "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/RUS/v1/"
    "100m/constrained/rus_pop_2025_CN_100m_R2025A_v1.tif"
)
OSM_DATE = "2026-11-17"
STUDY_BOUNDS = (55.80, 54.65, 56.18, 54.86)  # west, south, east, north
TO_METRES = Transformer.from_crs(4326, 32640, always_xy=True)
SNAPSHOT_FILES = ("ufa_boundary.geojson", "osm_ufa_extract.geojson", "worldpop_ufa.csv", "provenance.json")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collection(features):
    return {"type": "FeatureCollection", "features": features}


def feature(geometry, **properties):
    return {"type": "Feature", "geometry": mapping(geometry), "properties": properties}


def overlaps_bounds(coordinates, bounds):
    west, south, east, north = bounds
    return (
        min(x for x, _ in coordinates) <= east
        and max(x for x, _ in coordinates) >= west
        and min(y for _, y in coordinates) <= north
        and max(y for _, y in coordinates) >= south
    )


def extract_osm(pbf_path, output):
    import osmium

    extent = box(*STUDY_BOUNDS)
    features = []

    def point_group(tags):
        if tags.get("amenity") == "cafe":
            return "cafe"
        if tags.get("highway") == "bus_stop":
            return "bus_stop"
        if tags.get("name") and (
            tags.get("shop") == "mall" or tags.get("amenity") == "marketplace"
            or tags.get("building") in {"retail", "commercial"}
        ):
            return "landmark"
        return None

    def append_point(geometry, obj, osm_type, group):
        if extent.covers(geometry):
            features.append(feature(
                geometry, group=group, osm_type=osm_type, osm_id=obj.id,
                name=obj.tags.get("name", ""), cuisine=obj.tags.get("cuisine", ""),
                level=obj.tags.get("level", ""), street=obj.tags.get("addr:street", ""),
                housenumber=obj.tags.get("addr:housenumber", ""),
            ))

    class Handler(osmium.SimpleHandler):
        def node(self, obj):
            group = point_group(obj.tags)
            if group and STUDY_BOUNDS[0] <= obj.lon <= STUDY_BOUNDS[2]:
                append_point(Point(obj.lon, obj.lat), obj, "node", group)

        def way(self, obj):
            group = point_group(obj.tags)
            if group is None:
                if obj.tags.get("waterway") == "river":
                    group = "river"
                elif obj.tags.get("highway") in {"trunk", "primary", "secondary"}:
                    group = "road"
                else:
                    return
            coordinates = [(node.lon, node.lat) for node in obj.nodes if node.location.valid()]
            if len(coordinates) < 2 or not overlaps_bounds(coordinates, STUDY_BOUNDS):
                return
            line = LineString(coordinates)
            if group in {"river", "road"}:
                geometry = line.intersection(extent)
                if not geometry.is_empty and geometry.geom_type in {"LineString", "MultiLineString"}:
                    features.append(feature(
                        geometry, group=group, osm_type="way", osm_id=obj.id, name=obj.tags.get("name", ""),
                    ))
                return
            geometry = Polygon(coordinates) if len(coordinates) >= 4 and line.is_ring else line
            append_point(geometry.representative_point(), obj, "way", group)

    # The location index sees all nodes; only relevant tags cross into Python.
    tags = osmium.filter.TagFilter(
        ("amenity", "cafe"), ("amenity", "marketplace"), ("highway", "bus_stop"),
        ("highway", "trunk"), ("highway", "primary"), ("highway", "secondary"),
        ("waterway", "river"), ("shop", "mall"), ("building", "retail"), ("building", "commercial"),
    )
    processor = osmium.FileProcessor(str(pbf_path), osmium.osm.NODE | osmium.osm.WAY)
    processor.with_locations().with_filter(tags)
    handler = Handler()
    for obj in processor:
        if obj.is_node():
            handler.node(obj)
        else:
            handler.way(obj)
    features.sort(key=lambda row: (
        row["properties"]["group"], row["properties"]["osm_type"], row["properties"]["osm_id"],
    ))
    write_json(output, collection(features))
    return features


def extract_worldpop(raster_path, output):
    import rasterio
    from rasterio.windows import Window, from_bounds

    with rasterio.open(raster_path) as source:
        if source.crs.to_epsg() != 4326:
            raise ValueError(f"Unexpected WorldPop CRS: {source.crs}")
        window = from_bounds(*STUDY_BOUNDS, transform=source.transform)
        col = int(np.floor(window.col_off))
        row = int(np.floor(window.row_off))
        width = int(np.ceil(window.col_off + window.width)) - col
        height = int(np.ceil(window.row_off + window.height)) - row
        window = Window(col, row, width, height)
        values = source.read(1, window=window, masked=True)
        grid = source.window_transform(window)
        mask = np.ma.getmaskarray(values)
        rows = []
        for row_idx, col_idx in np.ndindex(values.shape):
            x, y = grid * (col_idx + 0.5, row_idx + 0.5)
            count = "" if mask[row_idx, col_idx] else round(float(values[row_idx, col_idx]), 5)
            rows.append({"lon": round(x, 8), "lat": round(y, 8), "residents": count})
    write_csv(output, rows)
    return {"rows": height, "columns": width, "cell_degrees": abs(grid.a)}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url, path):
    if path.is_file():
        return
    temporary = path.with_suffix(path.suffix + ".part")
    request = Request(url, headers={"User-Agent": "UfaGeomarketingCoursework/1.0"})
    try:
        with urlopen(request, timeout=90) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
            expected = response.headers.get("Content-Length")
            if expected and stream.tell() != int(expected):
                raise IOError(f"Incomplete download: {url}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def collect(root: Path, *, from_sources=False, boundary_path=None, pbf_path=None, raster_path=None):
    raw = root / "data" / "raw"
    snapshot = root / "data" / "processed" / "snapshot"
    raw.mkdir(parents=True, exist_ok=True)
    if not from_sources:
        provenance = read_json(snapshot / "provenance.json")
        for name in SNAPSHOT_FILES:
            source = snapshot / name
            if name != "provenance.json" and checksum(source) != provenance["sha256"][name]:
                raise ValueError(f"Snapshot checksum mismatch: {name}")
            shutil.copyfile(source, raw / name)
        return provenance

    import osmium

    boundary_path = boundary_path or raw / "boundary_download.geojson"
    pbf_path = pbf_path or raw / "volga.osm.pbf"
    raster_path = raster_path or raw / "russia2025.tif"
    for url, path in ((BOUNDARY_URL, boundary_path), (OSM_URL, pbf_path), (POPULATION_URL, raster_path)):
        download(url, path)
    boundary_record, = read_json(boundary_path)["features"]
    boundary = shape(boundary_record["geometry"])
    if boundary_record["properties"]["osm_id"] != 1549169 or not boundary.is_valid:
        raise ValueError("Unexpected or invalid Ufa boundary")
    write_json(raw / "ufa_boundary.geojson", collection([
        feature(boundary, name="Уфа", osm_type="relation", osm_id=1549169),
    ]))
    extract_osm(pbf_path, raw / "osm_ufa_extract.geojson")
    grid = extract_worldpop(raster_path, raw / "worldpop_ufa.csv")
    reader = osmium.io.Reader(str(pbf_path))
    try:
        osm_timestamp = reader.header().get("osmosis_replication_timestamp")
    finally:
        reader.close()
    provenance = {
        "osm_state_utc": OSM_DATE,
        "pbf_replication_timestamp": osm_timestamp,
        "boundary_osm_id": 1549169,
        "population_year": 2025,
        "study_bbox_wgs84": STUDY_BOUNDS,
        "grid": grid,
        "urls": {"osm": OSM_URL, "boundary": BOUNDARY_URL, "population": POPULATION_URL},
        "sha256": {name: checksum(raw / name) for name in SNAPSHOT_FILES[:-1]},
    }
    write_json(raw / "provenance.json", provenance)
    return provenance


def read_candidates(path, boundary):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = set()
    result = []
    for row in rows:
        point = Point(float(row.pop("lon")), float(row.pop("lat")))
        candidate_id = row["candidate_id"]
        if candidate_id in keys or not boundary.covers(point):
            raise ValueError(f"Duplicate or out-of-city candidate: {candidate_id}")
        keys.add(candidate_id)
        result.append(feature(point, **row))
    return result


def deduplicate_cafes(features):
    """Remove duplicate IDs and matching node/way pairs within 25 m with the same name."""
    seen_ids = set()
    prior_nodes = {}
    unique = []
    duplicate_ids = 0
    duplicate_places = 0
    for item in sorted(features, key=lambda f: (f["properties"]["osm_type"], f["properties"]["osm_id"])):
        props = item["properties"]
        key = (props["osm_type"], props["osm_id"])
        if key in seen_ids:
            duplicate_ids += 1
            continue
        seen_ids.add(key)
        name = " ".join(props["name"].casefold().split())
        point = transform(TO_METRES.transform, shape(item["geometry"]))
        level = props["level"]
        if name and props["osm_type"] == "way" and any(
            (not level or not other_level or level == other_level) and point.distance(other) <= 25
            for other, other_level in prior_nodes.get(name, ())
        ):
            duplicate_places += 1
            continue
        if name and props["osm_type"] == "node":
            prior_nodes.setdefault(name, []).append((point, level))
        unique.append(item)
    return unique, duplicate_ids, duplicate_places


def profile(root):
    raw = root / "data" / "raw"
    processed = root / "data" / "processed"
    boundary = shape(read_json(raw / "ufa_boundary.geojson")["features"][0]["geometry"])
    osm = read_json(raw / "osm_ufa_extract.geojson")["features"]
    cafes = [item for item in osm if item["properties"]["group"] == "cafe"]
    stops = [item for item in osm if item["properties"]["group"] == "bus_stop"]
    base = [item for item in osm if item["properties"]["group"] in {"road", "river"}]
    clean_cafes, duplicate_ids, duplicate_places = deduplicate_cafes(cafes)
    candidates = read_candidates(root / "data" / "manual" / "candidates.csv", boundary)
    for name, layer in (
        ("cafes", clean_cafes), ("bus_stops", stops), ("basemap", base), ("candidates", candidates),
    ):
        write_json(processed / f"{name}.geojson", collection(layer))
    with (raw / "worldpop_ufa.csv").open(encoding="utf-8", newline="") as stream:
        grid = list(csv.DictReader(stream))
    numbers = np.array([float(row["residents"]) for row in grid if row["residents"]])
    quality = {
        "cafe_raw_count": len(cafes),
        "cafe_count": len(clean_cafes),
        "cafe_within_city": sum(boundary.covers(shape(item["geometry"])) for item in clean_cafes),
        "cafe_duplicate_ids_removed": duplicate_ids,
        "cafe_node_way_pairs_removed": duplicate_places,
        "cafe_missing_name": sum(not item["properties"]["name"] for item in clean_cafes),
        "cafe_missing_cuisine": sum(not item["properties"]["cuisine"] for item in clean_cafes),
        "stops_count": len(stops),
        "stops_within_city": sum(boundary.covers(shape(item["geometry"])) for item in stops),
        "stops_missing_name": sum(not item["properties"]["name"] for item in stops),
        "grid_cells": len(grid),
        "grid_nodata": len(grid) - len(numbers),
        "grid_zero": int((numbers == 0).sum()),
        "grid_negative": int((numbers < 0).sum()),
        "candidate_count": len(candidates),
        "invalid_osm_output_geometry": sum(
            not shape(item["geometry"]).is_valid or shape(item["geometry"]).is_empty for item in osm
        ),
    }
    write_json(processed / "quality.json", quality)
    return quality
