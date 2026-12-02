"""Compare the seven reference locations under three screening scenarios."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from shapely.geometry import box, shape
from shapely.ops import transform

from ufa_data import STUDY_BOUNDS, TO_METRES, read_json, write_csv

SCENARIOS = {
    "base": (500, (0.45, 0.25, 0.30)),
    "demand": (500, (0.60, 0.20, 0.20)),
    "wide": (800, (0.45, 0.25, 0.30)),
}


def projected_points(features):
    if not features:
        raise ValueError("The spatial layer has no points")
    xy = np.asarray([item["geometry"]["coordinates"] for item in features])
    return np.column_stack(TO_METRES.transform(xy[:, 0], xy[:, 1]))


def scale(values):
    span = np.ptp(values)
    return (values - values.min()) / span if span else np.full(len(values), 0.5)


def compare(root):
    raw = root / "data" / "raw"
    processed = root / "data" / "processed"
    layers = {
        name: read_json(processed / f"{name}.geojson")["features"]
        for name in ("cafes", "bus_stops", "candidates")
    }
    with (raw / "worldpop_ufa.csv").open(encoding="utf-8", newline="") as stream:
        grid = np.array([
            (float(row["lon"]), float(row["lat"]), float(row["residents"]) if row["residents"] else np.nan)
            for row in csv.DictReader(stream)
        ])
    grid_xy = np.column_stack(TO_METRES.transform(grid[:, 0], grid[:, 1]))
    candidate_xy = projected_points(layers["candidates"])
    cafe_xy = projected_points(layers["cafes"])
    stop_xy = projected_points(layers["bus_stops"])
    extent = transform(TO_METRES.transform, box(*STUDY_BOUNDS))
    max_radius = max(radius for radius, _ in SCENARIOS.values())
    for item in layers["candidates"]:
        point = transform(TO_METRES.transform, shape(item["geometry"]))
        if not extent.covers(point) or extent.boundary.distance(point) < max_radius:
            candidate_id = item["properties"]["candidate_id"]
            raise ValueError(f"Study extent does not cover all radii for {candidate_id}")
    rows = []
    for scenario, (radius, weights) in SCENARIOS.items():
        scores_input = []
        for item, center in zip(layers["candidates"], candidate_xy, strict=True):
            pdist = np.linalg.norm(grid_xy - center, axis=1)
            cdist = np.linalg.norm(cafe_xy - center, axis=1)
            tdist = np.linalg.norm(stop_xy - center, axis=1)
            cells = grid[pdist <= radius, 2]
            if len(cells) == 0 or np.isnan(cells).all():
                raise ValueError(f"WorldPop has no data for {item['properties']['candidate_id']}")
            scores_input.append({
                "scenario": scenario,
                "radius_m": radius,
                "candidate_id": item["properties"]["candidate_id"],
                "name": item["properties"]["name"],
                "residents_est": round(float(np.nansum(cells))),
                "grid_cells": len(cells),
                "nodata_cells": int(np.isnan(cells).sum()),
                "cafes": int((cdist <= radius).sum()),
                "bus_stops": int((tdist <= radius).sum()),
                "nearest_cafe_m": round(float(cdist.min())),
                "nearest_stop_m": round(float(tdist.min())),
            })
        residents = scale(np.array([row["residents_est"] for row in scores_input]))
        stops = scale(np.array([row["bus_stops"] for row in scores_input]))
        low_competition = scale(-np.array([row["cafes"] for row in scores_input]))
        scores = 100 * np.column_stack((residents, stops, low_competition)) @ np.array(weights)
        for row, score in zip(scores_input, scores, strict=True):
            row["score"] = round(float(score), 2)
        ordered = sorted(scores_input, key=lambda row: (-row["score"], row["candidate_id"]))
        for rank, row in enumerate(ordered, 1):
            row["rank"] = rank
        rows.extend(ordered)
    write_csv(processed / "ranking.csv", rows)
    return rows


def render_static(root, ranking):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    processed = root / "data" / "processed"
    basemap = read_json(processed / "basemap.geojson")["features"]
    cafes = read_json(processed / "cafes.geojson")["features"]
    stops = read_json(processed / "bus_stops.geojson")["features"]
    candidates = read_json(processed / "candidates.geojson")["features"]
    candidate_ids = [item["properties"]["candidate_id"] for item in candidates]
    points = dict(zip(candidate_ids, projected_points(candidates), strict=True))
    base_rows = [row for row in ranking if row["scenario"] == "base"]
    boundary = shape(read_json(root / "data" / "raw" / "ufa_boundary.geojson")["features"][0]["geometry"])
    metro_boundary = transform(TO_METRES.transform, boundary)
    west, south, east, north = STUDY_BOUNDS
    area_x, area_y = TO_METRES.transform([west, west, east, east], [south, north, south, north])
    fig = plt.figure(figsize=(13.2, 10), facecolor="#f2f0e9")
    colors = {"paper": "#f2f0e9", "ink": "#192e2c", "green": "#1a6551", "muted": "#52635f"}
    fig.text(0.055, 0.955, "Где открыть кофейню в Уфе", fontsize=30, weight="bold", color=colors["ink"])
    fig.text(
        0.057, 0.917,
        "7 зон сравнения  /  радиус 500 м  /  предварительная оценка",
        fontsize=13, color=colors["muted"],
    )
    ax = fig.add_axes((0.055, 0.115, 0.59, 0.76), facecolor="#e3e7de")
    panel = fig.add_axes((0.682, 0.13, 0.276, 0.735))
    panel.axis("off")
    ax.set_aspect("equal")
    for polygon in getattr(metro_boundary, "geoms", (metro_boundary,)):
        ax.fill(*polygon.exterior.xy, color="#fbf9f0", ec="#afbbb0", lw=0.85, zorder=1)
    for item in basemap:
        geometry = transform(TO_METRES.transform, shape(item["geometry"]))
        river = item["properties"]["group"] == "river"
        for part in getattr(geometry, "geoms", (geometry,)):
            ax.plot(*part.xy, color="#80b9c8" if river else "#d8d2c1", lw=1.8 if river else 0.65, zorder=2)
    ax.scatter(*projected_points(stops).T, s=3.0, c="#657eaa", alpha=0.52, lw=0, zorder=3)
    ax.scatter(*projected_points(cafes).T, s=8.2, c="#9c5425", alpha=0.65, lw=0, zorder=4)
    for row in base_rows:
        x, y = points[row["candidate_id"]]
        color = colors["green"] if row["rank"] <= 3 else "#465a57"
        ax.add_patch(Circle((x, y), 500, color=color, alpha=0.17, zorder=5))
        ax.scatter(x, y, s=275, c=color, ec="white", lw=1.4, zorder=6)
        ax.text(
            x, y, row["rank"], ha="center", va="center", fontsize=10, color="white", weight="bold", zorder=7,
        )
    x0, x1, y0, y1 = min(area_x), max(area_x), min(area_y), max(area_y)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color("#b5c2b6")
    ax.annotate(
        "С", xy=(0.945, 0.955), xytext=(0.945, 0.884), xycoords="axes fraction",
        ha="center", va="top", fontsize=11, color=colors["ink"],
        arrowprops={"arrowstyle": "-|>", "color": colors["ink"], "lw": 1.2}, zorder=10,
    )
    sx, sy = x0 + 650, y0 + 750
    ax.plot([sx, sx + 2000], [sy, sy], color=colors["ink"], lw=2.6)
    ax.text(sx + 1000, sy + 190, "2 км", ha="center", fontsize=9, color=colors["ink"])
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#9c5425", markeredgecolor="none",
               markersize=6, label="Кафе в OpenStreetMap"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#657eaa", markeredgecolor="none",
               markersize=6, label="Автобусные остановки"),
        Line2D([0], [0], color="#80b9c8", lw=2, label="Реки"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=8.7, facecolor="#fffdf6")
    panel.text(0, 0.988, "Рейтинг зон", fontsize=18, color=colors["ink"], weight="bold", va="top")
    panel.text(0, 0.922, "По базовому сценарию, из 100 баллов", fontsize=10, color=colors["muted"], va="top")
    for index, row in enumerate(base_rows):
        y = 0.845 - index * 0.105
        panel.plot([0, 1], [y - 0.063, y - 0.063], color="#d3d9cc", lw=0.8, transform=panel.transAxes)
        panel.text(0, y, f"{row['rank']:02d}", fontsize=11, weight="bold", va="center", color=colors["green"])
        panel.text(0.11, y, row["name"], fontsize=10.8, va="center", color=colors["ink"], weight="bold")
        panel.text(1, y, f"{row['score']:.1f}", fontsize=12, va="center", ha="right", color=colors["ink"])
        details = f"{row['residents_est']:,} жит.   ·   {row['bus_stops']} ост.   ·   {row['cafes']} кафе"
        panel.text(0.11, y - 0.035, details.replace(",", " "), fontsize=9, va="center", color=colors["muted"])
    panel.text(0, .094, "Жители — модельная оценка WorldPop.", fontsize=9.5, color=colors["muted"])
    panel.text(0, .062, "Доли пропусков указаны на HTML-карте.", fontsize=9.5, color=colors["muted"])
    panel.text(0, .030, "Круги показывают расстояния по прямой.", fontsize=9.5, color=colors["muted"])
    panel.set(xlim=(0, 1), ylim=(0, 1))
    fig.text(
        0.055, 0.055, "© участники OpenStreetMap · openstreetmap.org/copyright  |  WorldPop 2025 · CC BY 4.0",
        fontsize=9, color=colors["muted"],
    )
    fig.text(
        0.055, 0.029, "Срез OSM: 17.11.2026  ·  Проекция: WGS 84 / UTM 40N",
        fontsize=9, color=colors["muted"],
    )
    output = root / "docs" / "img" / "ufa-coffee-ranking.png"
    fig.savefig(output, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output


def render_interactive(root, ranking):
    processed = root / "data" / "processed"
    base_rows = [row for row in ranking if row["scenario"] == "base"]
    scenarios = {(row["candidate_id"], row["scenario"]): row["rank"] for row in ranking}
    candidates = {
        item["properties"]["candidate_id"]: item
        for item in read_json(processed / "candidates.geojson")["features"]
    }
    zones = []
    for row in base_rows:
        key = row["candidate_id"]
        item = candidates[key]
        zones.append({
            **row, "coordinates": item["geometry"]["coordinates"], "address": item["properties"]["address"],
            "demand_rank": scenarios[key, "demand"], "wide_rank": scenarios[key, "wide"],
        })
    payload = {
        "bounds": STUDY_BOUNDS,
        "boundary": read_json(root / "data" / "raw" / "ufa_boundary.geojson"),
        "basemap": read_json(processed / "basemap.geojson"),
        "cafes": read_json(processed / "cafes.geojson"),
        "stops": read_json(processed / "bus_stops.geojson"),
        "zones": zones,
    }
    source = Path(__file__).resolve().parent
    leaflet = source / "vendor" / "leaflet"
    template = (source / "ufa_map.html").read_text(encoding="utf-8")
    license_text = (leaflet / "LICENSE").read_text(encoding="utf-8")
    leaflet_script = (leaflet / "leaflet.js").read_text(encoding="utf-8").split("//# sourceMappingURL=")[0]
    # A literal less-than character in an external label could end the HTML script tag.
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (
        template.replace("@@LEAFLET_CSS@@", (leaflet / "leaflet.css").read_text(encoding="utf-8"))
        .replace("@@LEAFLET_JS@@", f"/* {license_text} */\n{leaflet_script}")
        .replace("@@MAP_DATA@@", data_json)
    )
    output = root / "docs" / "maps" / "ufa-coffee-ranking.html"
    output.write_text(html, encoding="utf-8")
    return output
