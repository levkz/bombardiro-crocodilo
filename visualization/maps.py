"""Folium map builders for Questions 1, 2, and 3 (Ярко).

Кожна функція повертає інтерактивну ``folium.Map`` з окремими шарами
(``FeatureGroup`` + ``LayerControl``), підказками (``Tooltip``/``Popup``)
та легендою. Використовуються лише ``folium``, ``geopandas``, ``networkx``
та ``pandas``.

Усі розрахунки у Q1–Q3 ведуться в ``EPSG:32636`` (метри), тому перед
передачею у ``Folium`` геометрії переводяться у ``EPSG:4326``.
"""

from collections.abc import Iterable
import html
import math
import numbers
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from folium.plugins import HeatMap, PolyLineTextPath
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

UKRAINE_CENTER = [48.5, 31.5]
METRIC_CRS = "EPSG:32636"
WGS84_CRS = "EPSG:4326"

YEAR_COLORS = {2025: "#2563eb", 2026: "#dc2626"}

COMMUNITY_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
]

DIFF_ZONE_STYLES = {
    "persistent_intersection": ("#7c3aed", "Стабільні зони (є у 2025 і 2026)"),
    "changed_symmetric_diff": ("#d97706", "Змінені зони (симетрична різниця 2025 △ 2026)"),
    "new_in_2026": ("#dc2626", "Нові зони у 2026"),
    "disappeared_in_2026": ("#6b7280", "Зниклі у 2026 (були у 2025)"),
    "only_2025": ("#6b7280", "Лише у 2025"),
    "lost_since_2025": ("#6b7280", "Зниклі з 2025"),
}

FRONT_ZONES = [
    ("< 50 km (прифронтова)", "#dc2626"),
    ("50–150 km (ближній тил)", "#f97316"),
    ("> 150 km (глибокий тил)", "#2563eb"),
]
UNKNOWN_COLOR = "#6b7280"


# ---------------------------------------------------------------------------
# Допоміжні функції
# ---------------------------------------------------------------------------


def _base_ukraine_map(zoom_start: int = 6) -> folium.Map:
    """Create a base Folium map centered on Ukraine with OpenStreetMap tiles.

    Args:
        zoom_start: Initial map zoom level.

    Returns:
        Configured ``folium.Map`` centered on ``UKRAINE_CENTER``.
    """
    return folium.Map(location=UKRAINE_CENTER, zoom_start=zoom_start, tiles="OpenStreetMap")


def _to_wgs84_geojson(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Ensure GeoDataFrame is projected to WGS84 (EPSG:4326) for Folium rendering.

    Args:
        gdf: Input ``gpd.GeoDataFrame`` in any valid CRS.

    Returns:
        Copy of ``gdf`` projected to ``EPSG:4326``.
    """
    if gdf.crs is None:
        return gdf.set_crs(WGS84_CRS)
    if gdf.crs.to_epsg() == 4326:
        return gdf
    return gdf.to_crs(WGS84_CRS)


def _normalize_geometry(geom: Any) -> Any:
    """Extract polygonal parts from a ``GeometryCollection`` for GeoJSON tooltip compatibility."""
    if geom is None or getattr(geom, "is_empty", True):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if isinstance(g, (Polygon, MultiPolygon)) and not g.is_empty]
        if polys:
            return unary_union(polys)
    return geom


def _prepare_gdf(gdf: gpd.GeoDataFrame | None, columns: Iterable[str]) -> gpd.GeoDataFrame | None:
    """Project to WGS84 and keep only existing, JSON-friendly attribute columns.

    Args:
        gdf: Input ``GeoDataFrame`` (may be ``None`` or empty).
        columns: Wanted attribute columns; missing ones are silently skipped.

    Returns:
        Cleaned ``GeoDataFrame`` in ``EPSG:4326`` or ``None`` if there is nothing to draw.
    """
    if gdf is None or gdf.empty:
        return None
    gdf = _to_wgs84_geojson(gdf)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        return None
    keep = [c for c in columns if c in gdf.columns and c != gdf.geometry.name]
    geom_col = gdf.geometry.name
    out = gdf[keep + [geom_col]].copy()
    out[geom_col] = out[geom_col].apply(_normalize_geometry)
    out = out[out[geom_col].notna() & ~out[geom_col].is_empty]
    if out.empty:
        return None
    for col in keep:
        if pd.api.types.is_float_dtype(out[col]):
            max_abs = out[col].abs().max(skipna=True)
            decimals = 5 if pd.notna(max_abs) and max_abs < 1 else 3
            out[col] = out[col].round(decimals)
        elif not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].where(out[col].notna(), "—").astype(str)
    return out


def _is_na(value: Any) -> bool:
    """Return True if a scalar value is None/NaN/pd.NA without failing on containers."""
    if value is None:
        return True
    try:
        res = pd.isna(value)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _community_color(community_id: Any) -> str:
    """Return a stable palette color for a community id."""
    try:
        idx = int(community_id)
    except (TypeError, ValueError):
        idx = abs(hash(str(community_id)))
    return COMMUNITY_PALETTE[idx % len(COMMUNITY_PALETTE)]


def _fmt(value: Any) -> str:
    """Pretty-format a scalar metric for popups."""
    if isinstance(value, (bool, np.bool_)):
        return "так" if value else "ні"
    if _is_na(value):
        return "—"
    if isinstance(value, numbers.Integral):
        return f"{int(value):,}".replace(",", " ")
    if isinstance(value, numbers.Real):
        val = float(value)
        if not math.isfinite(val):
            return "—"
        if val != 0 and abs(val) < 0.01:
            return f"{val:.5f}"
        return f"{val:,.2f}".replace(",", " ")
    return str(value)


def _popup_html(title: str, rows: dict[str, Any]) -> str:
    """Build a small HTML table for a ``folium.Popup``."""
    body = "".join(
        f"<tr><td style='padding:2px 8px 2px 0;color:#555'>{html.escape(str(k))}</td>"
        f"<td style='padding:2px 0'><b>{html.escape(_fmt(v))}</b></td></tr>"
        for k, v in rows.items()
        if v is not None
    )
    return (
        f"<div style='font-size:13px;min-width:200px'>"
        f"<h4 style='margin:0 0 6px'>{html.escape(str(title))}</h4><table>{body}</table></div>"
    )


def _add_legend(m: folium.Map, title: str, items: list[tuple[str, str, str]]) -> None:
    """Attach a fixed HTML legend to the bottom-left corner of the map.

    Args:
        m: Target map.
        title: Legend heading.
        items: ``(color, label, shape)`` tuples; ``shape`` is ``"circle"``,
            ``"square"``, ``"line"`` or ``"dash"``.
    """
    shapes = {
        "circle": "border-radius:50%;width:12px;height:12px;",
        "square": "width:14px;height:12px;opacity:0.7;",
        "line": "width:22px;height:4px;",
        "dash": "width:22px;height:0;border-top:3px dashed {c};background:none !important;",
    }
    rows = []
    for color, label, shape in items:
        style = shapes.get(shape, shapes["square"]).format(c=color)
        rows.append(
            f"<div style='display:flex;align-items:center;gap:8px;margin:3px 0'>"
            f"<span style='display:inline-block;background:{color};{style}'></span>{label}</div>"
        )
    html = (
        "<div style='position:fixed;bottom:24px;left:24px;z-index:9999;background:white;"
        "padding:10px 14px;border-radius:8px;box-shadow:0 1px 6px rgba(0,0,0,.3);"
        "font-size:13px;line-height:1.3;max-width:300px'>"
        f"<b>{title}</b>{''.join(rows)}</div>"
    )
    m.get_root().html.add_child(folium.Element(html))


def _fit_to(m: folium.Map, gdfs: Iterable[gpd.GeoDataFrame | None], points: Iterable[list[float]] = ()) -> None:
    """Zoom the map to cover all given layers/points (no-op if nothing given)."""
    lats: list[float] = []
    lons: list[float] = []
    for gdf in gdfs:
        if gdf is not None and not gdf.empty:
            minx, miny, maxx, maxy = gdf.total_bounds
            lons += [minx, maxx]
            lats += [miny, maxy]
    for lat, lon in points:
        lats.append(lat)
        lons.append(lon)
    lats = [v for v in lats if isinstance(v, numbers.Real) and math.isfinite(v)]
    lons = [v for v in lons if isinstance(v, numbers.Real) and math.isfinite(v)]
    if lats and lons:
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(20, 20))


def _point_latlon(geom: Any, crs: str = METRIC_CRS) -> list[float] | None:
    """Convert a shapely Point in ``crs`` to ``[lat, lon]`` (WGS84)."""
    if geom is None or getattr(geom, "is_empty", True):
        return None
    pt = gpd.GeoSeries([geom], crs=crs).to_crs(WGS84_CRS).iloc[0]
    if pt.geom_type != "Point":
        pt = pt.centroid
    return [pt.y, pt.x]


def _node_latlon(node: Any) -> list[float] | None:
    """Extract ``[lat, lon]`` from a node dict / Series / tuple.

    Prefers explicit ``latitude``/``longitude``; falls back to a projected
    ``geometry`` in ``EPSG:32636``.
    """
    if node is None:
        return None
    if isinstance(node, (list, tuple)) and len(node) == 2:
        return [float(node[0]), float(node[1])]
    if not hasattr(node, "get") and isinstance(node, (int, float, str, np.integer)):
        return None
    getter = node.get if hasattr(node, "get") else (lambda k, d=None: getattr(node, k, d))
    lat, lon = getter("latitude", None), getter("longitude", None)
    if lat is not None and lon is not None and pd.notna(lat) and pd.notna(lon):
        return [float(lat), float(lon)]
    return _point_latlon(getter("geometry", None))


def _node_name(node: Any) -> str:
    """Human readable node name."""
    if hasattr(node, "get"):
        for key in ("asciiname", "name", "geonameid", "node"):
            val = node.get(key)
            if not _is_na(val):
                return str(val)
    return str(node)


def _node_metrics(node: Any) -> dict[str, Any]:
    """Scalar attributes of a node dict suitable for a popup."""
    if not hasattr(node, "items"):
        return {}
    return {
        k: v for k, v in node.items()
        if k not in ("geometry", "latitude", "longitude")
        and isinstance(v, (bool, np.bool_, numbers.Integral, numbers.Real, str))
    }


def _as_list(value: Any) -> list[Any]:
    """Normalize ``None`` / single item / DataFrame / list to a list."""
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _front_zone(row: Any) -> tuple[str, str]:
    """Return ``(zone_label, color)`` for a node using distance or zone label."""
    dist = getattr(row, "distfront_ref_km", None)
    if dist is not None and pd.notna(dist):
        if dist < 50:
            return FRONT_ZONES[0]
        if dist <= 150:
            return FRONT_ZONES[1]
        return FRONT_ZONES[2]
    label = str(getattr(row, "frontline_zone", "") or "")
    for zone_label, color in FRONT_ZONES:
        if label == zone_label or label.startswith(zone_label.split(" km")[0]):
            return zone_label, color
    return (label or "невідомо"), UNKNOWN_COLOR


# ---------------------------------------------------------------------------
# Карта 1 — кластери та динаміка
# ---------------------------------------------------------------------------


def _heatmap_layer(nodes_df: pd.DataFrame | None, year: int) -> folium.FeatureGroup | None:
    """Build a HeatMap FeatureGroup weighted by ``attack_days``."""
    if nodes_df is None or nodes_df.empty or not {"latitude", "longitude"} <= set(nodes_df.columns):
        return None
    df = nodes_df.dropna(subset=["latitude", "longitude"]).copy()
    if "attack_days" in df.columns:
        df["w"] = pd.to_numeric(df["attack_days"], errors="coerce").fillna(0)
        max_w = df["w"].max()
        df["w"] = df["w"] / max_w if max_w > 0 else 1.0
    else:
        df["w"] = 1.0
    df = df[df["w"] > 0]
    if df.empty:
        return None
    fg = folium.FeatureGroup(name=f"Теплова карта атак {year} (attack_days)", show=False)
    HeatMap(
        df[["latitude", "longitude", "w"]].values.tolist(),
        radius=14,
        blur=18,
        min_opacity=0.25,
        max_zoom=9,
    ).add_to(fg)
    return fg


def _clusters_layer(clusters: gpd.GeoDataFrame, year: int) -> tuple[folium.FeatureGroup, gpd.GeoDataFrame | None]:
    """Cluster polygons colored by ``community_id``; outline color encodes the year."""
    fg = folium.FeatureGroup(name=f"Кластери {year}", show=True)
    wanted = [
        "community_id",
        "n_nodes",
        "total_attack_days",
        "attack_days",
        "main_regions",
        "hull_type",
        "area_km2",
        "convex_area_km2",
        "density",
    ]
    gdf = _prepare_gdf(clusters, wanted)
    if gdf is None:
        return fg, None
    gdf = gdf.copy()
    gdf["year"] = year
    ordered = (
        "year",
        "community_id",
        "n_nodes",
        "total_attack_days",
        "attack_days",
        "main_regions",
        "hull_type",
        "area_km2",
        "convex_area_km2",
        "density",
    )
    fields = [
        c for c in ordered
        if c in gdf.columns and not (c == "attack_days" and "total_attack_days" in gdf.columns)
    ]
    aliases = {
        "year": "Рік",
        "community_id": "Кластер (community_id)",
        "n_nodes": "К-сть вузлів",
        "total_attack_days": "Днів атак",
        "attack_days": "Днів атак",
        "main_regions": "Основні області",
        "hull_type": "Тип оболонки",
        "area_km2": "Площа (concave), км²",
        "convex_area_km2": "Опукла площа, км²",
        "density": "Щільність",
    }
    outline = YEAR_COLORS.get(year, "#111827")
    dash = None if year == 2025 else "6, 4"

    def style(feat: dict, outline: str = outline, dash: str | None = dash) -> dict:
        return {
            "color": outline,
            "weight": 2.5,
            "dashArray": dash,
            "fillColor": _community_color(feat["properties"].get("community_id")),
            "fillOpacity": 0.35,
        }

    folium.GeoJson(
        gdf,
        name=f"clusters_{year}",
        style_function=style,
        highlight_function=lambda _: {"weight": 4, "fillOpacity": 0.6},
        tooltip=folium.GeoJsonTooltip(fields=fields, aliases=[aliases[f] for f in fields], sticky=True),
        popup=folium.GeoJsonPopup(fields=fields, aliases=[aliases[f] for f in fields]),
    ).add_to(fg)
    return fg, gdf


def build_q1_clusters_map(
    clusters_2025: gpd.GeoDataFrame,
    clusters_2026: gpd.GeoDataFrame,
    diff_gdf: gpd.GeoDataFrame,
    nodes_2025_df: pd.DataFrame | None = None,
    nodes_2026_df: pd.DataFrame | None = None,
) -> folium.Map:
    """Build multi-layer Folium map comparing 2025 vs 2026 UAV attack clusters.

    Args:
        clusters_2025: ``gpd.GeoDataFrame`` of 2025 cluster polygons (from Q1).
        clusters_2026: ``gpd.GeoDataFrame`` of 2026 cluster polygons (from Q1).
        diff_gdf: ``gpd.GeoDataFrame`` of persistent/changed territories (from Q1),
            with a ``zone_type`` column (``persistent_intersection``, ``new_in_2026``, ...).
        nodes_2025_df: Optional 2025 node table with ``latitude``, ``longitude``,
            and ``attack_days`` for a HeatMap layer.
        nodes_2026_df: Optional 2026 node table with ``latitude``, ``longitude``,
            and ``attack_days`` for a HeatMap layer.

    Returns:
        Interactive ``folium.Map`` with toggleable ``FeatureGroup`` layers for
        2025/2026 clusters, territorial changes and attack heatmaps.
    """
    m = _base_ukraine_map()

    fg_25, gdf_25 = _clusters_layer(clusters_2025, 2025)
    fg_26, gdf_26 = _clusters_layer(clusters_2026, 2026)
    fg_25.add_to(m)
    fg_26.add_to(m)

    # --- просторові зміни ---------------------------------------------------
    fg_diff = folium.FeatureGroup(name="Зміна територій 2025 → 2026", show=False)
    gdf_diff = _prepare_gdf(diff_gdf, ["zone_type", "area_km2"])
    present_zones: list[str] = []
    if gdf_diff is not None and "zone_type" in gdf_diff.columns:
        present_zones = list(dict.fromkeys(gdf_diff["zone_type"].tolist()))
        gdf_diff = gdf_diff.copy()
        gdf_diff["zone_label"] = gdf_diff["zone_type"].map(
            lambda z: DIFF_ZONE_STYLES.get(z, ("#16a34a", str(z)))[1]
        )

        def diff_style(feat: dict) -> dict:
            color = DIFF_ZONE_STYLES.get(feat["properties"].get("zone_type"), ("#16a34a", ""))[0]
            return {"color": color, "weight": 2, "dashArray": "5, 5", "fillColor": color, "fillOpacity": 0.3}

        fields = [c for c in ("zone_label", "area_km2") if c in gdf_diff.columns]
        aliases = [{"zone_label": "Тип зони", "area_km2": "Площа, км²"}[f] for f in fields]
        folium.GeoJson(
            gdf_diff,
            style_function=diff_style,
            highlight_function=lambda _: {"weight": 4, "fillOpacity": 0.55},
            tooltip=folium.GeoJsonTooltip(fields=fields, aliases=aliases, sticky=True),
        ).add_to(fg_diff)
    fg_diff.add_to(m)

    # --- теплові карти -----------------------------------------------------
    for df, year in ((nodes_2025_df, 2025), (nodes_2026_df, 2026)):
        fg_heat = _heatmap_layer(df, year)
        if fg_heat is not None:
            fg_heat.add_to(m)

    # --- легенда ----------------------------------------------------------
    legend = [
        (YEAR_COLORS[2025], "Контур кластерів 2025", "line"),
        (YEAR_COLORS[2026], "Контур кластерів 2026", "dash"),
        ("#9ca3af", "Заливка — колір community_id", "square"),
    ]
    for zone in present_zones:
        color, label = DIFF_ZONE_STYLES.get(zone, ("#16a34a", zone))
        legend.append((color, label, "square"))
    _add_legend(m, "Q1 · Кластери атак БпЛА", legend)

    _fit_to(m, [gdf_25, gdf_26, gdf_diff])
    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ---------------------------------------------------------------------------
# Карта 2 — топологічний центр vs географічний центроїд
# ---------------------------------------------------------------------------


def _shortest_paths_latlon(info: dict[str, Any], source: Any) -> list[tuple[str, list[list[float]]]]:
    """Return ``(label, [[lat, lon], ...])`` paths from the barycenter to periphery nodes.

    Sources tried in order:
        1. ``info["shortest_paths"]`` — precomputed paths (lists of node dicts / ``(lat, lon)`` / node IDs).
        2. ``info["graph"]`` (``nx.Graph`` with ``latitude``/``longitude`` node
           attributes) + ``info["periphery_nodes"]`` → ``nx.shortest_path``.
        3. Fallback — direct straight segment barycenter → periphery node.
    """
    result: list[tuple[str, list[list[float]]]] = []
    graph = info.get("graph") or info.get("G")
    enriched_gdf = info.get("nodes_enriched_gdf")
    node_lookup: dict[Any, dict[str, Any]] = {}
    if isinstance(enriched_gdf, pd.DataFrame) and "geonameid" in enriched_gdf.columns:
        node_lookup = enriched_gdf.drop_duplicates("geonameid").set_index("geonameid").to_dict("index")

    def _resolve_node(item: Any) -> Any:
        if _node_latlon(item) is not None:
            return item
        if isinstance(graph, nx.Graph) and item in graph:
            return graph.nodes[item]
        if item in node_lookup:
            return node_lookup[item]
        return item

    pre = info.get("shortest_paths")
    if pre:
        items = pre.items() if isinstance(pre, dict) else enumerate(pre)
        for key, path in items:
            path_list = _as_list(path)
            resolved = [_resolve_node(p) for p in path_list]
            coords = [c for c in (_node_latlon(r) for r in resolved) if c]
            if len(coords) >= 2:
                label = _node_name(resolved[-1]) if resolved else str(key)
                result.append((label, coords))
        return result

    periphery = _as_list(info.get("periphery_nodes"))
    src_id = source.get("geonameid", source.get("node")) if hasattr(source, "get") else source

    if isinstance(graph, nx.Graph) and src_id in graph:
        for p in periphery:
            tgt_id = p.get("geonameid", p.get("node")) if hasattr(p, "get") else p
            if tgt_id not in graph:
                continue
            try:
                path_ids = nx.shortest_path(graph, src_id, tgt_id)
            except nx.NetworkXNoPath:
                continue
            coords = [c for c in (_node_latlon(_resolve_node(n)) for n in path_ids) if c]
            if len(coords) >= 2:
                result.append((f"{_node_name(_resolve_node(p))} ({len(path_ids) - 1} кроків)", coords))
        return result

    src_ll = _node_latlon(source)
    for p in periphery:
        p_ll = _node_latlon(_resolve_node(p))
        if src_ll and p_ll:
            result.append((_node_name(_resolve_node(p)), [src_ll, p_ll]))
    return result


def _shift_km(geom_a: Any, geom_b: Any) -> float | None:
    """Distance in km between two projected (EPSG:32636) geometries."""
    if geom_a is None or geom_b is None:
        return None
    if getattr(geom_a, "is_empty", False) or getattr(geom_b, "is_empty", False):
        return None
    return float(geom_a.distance(geom_b)) / 1000.0


def _add_shift_vector(fg: folium.FeatureGroup, a: list[float] | None, b: list[float] | None,
                      color: str, label: str) -> None:
    """Draw a 2025 → 2026 arrow between two points."""
    if not a or not b:
        return
    if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6:
        return
    line = folium.PolyLine([a, b], color=color, weight=4, opacity=0.85, tooltip=label)
    line.add_to(fg)
    PolyLineTextPath(line, "  ►  ", repeat=True, offset=6,
                     attributes={"fill": color, "font-size": "16", "font-weight": "bold"}).add_to(fg)


def build_q2_centers_map(
    center_2025: dict[str, Any],
    center_2026: dict[str, Any],
    buffers_gdf: gpd.GeoDataFrame,
) -> folium.Map:
    """Build Folium map comparing topological centers, centroids, and reach buffers.

    Args:
        center_2025: 2025 center dictionary returned by
            ``q2_topological_center.find_topological_and_geo_centers``. Used keys:
            ``barycenter_nodes``, ``center_nodes``, ``periphery_nodes``,
            ``geo_centroid`` and optionally ``graph`` / ``shortest_paths``.
        center_2026: 2026 center dictionary (same structure).
        buffers_gdf: ``gpd.GeoDataFrame`` of 100/250 km buffer polygons around
            topological barycenters (from Q2).

    Returns:
        Interactive ``folium.Map`` displaying center/barycenter markers,
        geographic centroids, shift vectors, buffer rings and shortest paths.
    """
    m = _base_ukraine_map()
    all_points: list[list[float]] = []

    # --- буферні зони ------------------------------------------------------
    fg_buffers = folium.FeatureGroup(name="Буферні зони (100 / 250 км)", show=True)
    gdf_buf = _prepare_gdf(
        buffers_gdf,
        ["year", "radius_km", "share_nodes", "share_attack_days", "n_nodes", "attack_days"],
    )
    if gdf_buf is not None:
        if "radius_km" in gdf_buf.columns:
            gdf_buf = gdf_buf.sort_values("radius_km", ascending=False)

        def buf_style(feat: dict) -> dict:
            props = feat["properties"]
            raw_r = props.get("radius_km")
            radius = float(raw_r) if raw_r is not None and pd.notna(raw_r) else 0.0
            raw_yr = props.get("year")
            try:
                yr_key = int(raw_yr) if raw_yr is not None else None
            except (TypeError, ValueError):
                yr_key = raw_yr
            return {
                "color": YEAR_COLORS.get(yr_key, "#111827"),
                "weight": 2,
                "dashArray": "8, 6" if radius >= 200 else None,
                "fillOpacity": 0.05 if radius >= 200 else 0.1,
            }

        fields = [
            c for c in ("year", "radius_km", "share_nodes", "share_attack_days", "n_nodes", "attack_days")
            if c in gdf_buf.columns
        ]
        aliases_map = {
            "year": "Рік",
            "radius_km": "Радіус, км",
            "share_nodes": "Частка вузлів",
            "share_attack_days": "Частка днів атак",
            "n_nodes": "Вузлів у зоні",
            "attack_days": "Днів атак у зоні",
        }
        folium.GeoJson(
            gdf_buf,
            style_function=buf_style,
            tooltip=folium.GeoJsonTooltip(fields=fields, aliases=[aliases_map[f] for f in fields], sticky=True),
        ).add_to(fg_buffers)
    fg_buffers.add_to(m)

    # --- центри / центроїди / периферія по роках --------------------------
    fg_paths = folium.FeatureGroup(name="Найкоротші шляхи до периферії", show=False)
    fg_shift = folium.FeatureGroup(name="Вектори зміщення 2025 → 2026", show=True)
    positions: dict[int, dict[str, Any]] = {}

    for year, info in ((2025, center_2025), (2026, center_2026)):
        if not info:
            continue
        color = YEAR_COLORS[year]
        icon_color = "blue" if year == 2025 else "red"
        fg_year = folium.FeatureGroup(name=f"Центри {year}", show=True)

        bary_nodes = _as_list(info.get("barycenter_nodes"))
        center_nodes = _as_list(info.get("center_nodes"))
        periphery = _as_list(info.get("periphery_nodes"))
        extra = {
            k: info.get(k)
            for k in ("lcc_size", "radius", "diameter", "n_nodes", "n_edges")
            if info.get(k) is not None
        }

        for node in center_nodes:
            ll = _node_latlon(node)
            if not ll:
                continue
            all_points.append(ll)
            folium.Marker(
                ll,
                tooltip=f"nx.center {year}: {_node_name(node)}",
                popup=folium.Popup(_popup_html(f"Центр графа (nx.center) {year}: {_node_name(node)}",
                                               {**_node_metrics(node), **extra}), max_width=320),
                icon=folium.Icon(color=icon_color, icon="crosshairs", prefix="fa"),
            ).add_to(fg_year)

        for node in bary_nodes:
            ll = _node_latlon(node)
            if not ll:
                continue
            all_points.append(ll)
            folium.Marker(
                ll,
                tooltip=f"Барицентр {year}: {_node_name(node)}",
                popup=folium.Popup(_popup_html(f"Барицентр (nx.barycenter) {year}: {_node_name(node)}",
                                               {**_node_metrics(node), **extra}), max_width=320),
                icon=folium.Icon(color=icon_color, icon="star", prefix="fa"),
            ).add_to(fg_year)

        geo = info.get("geo_centroid")
        geo_ll = _point_latlon(geo)
        if geo_ll:
            all_points.append(geo_ll)
            bary_geom = bary_nodes[0].get("geometry") if bary_nodes and hasattr(bary_nodes[0], "get") else None
            gap = _shift_km(geo, bary_geom)
            folium.CircleMarker(
                geo_ll, radius=9, color="black", weight=2, fill=True, fill_color=color, fill_opacity=0.9,
                tooltip=f"Географічний центроїд {year}",
                popup=folium.Popup(_popup_html(f"Географічний центроїд {year}", {
                    "Широта": round(geo_ll[0], 4), "Довгота": round(geo_ll[1], 4),
                    "Відстань до барицентра, км": round(gap, 1) if gap is not None else None,
                }), max_width=300),
            ).add_to(fg_year)

        for node in periphery:
            ll = _node_latlon(node)
            if ll:
                all_points.append(ll)
                folium.CircleMarker(
                    ll, radius=4, color=color, weight=1, fill=True, fill_opacity=0.6,
                    tooltip=f"Периферія {year}: {_node_name(node)}",
                    popup=folium.Popup(_popup_html(f"Периферія (nx.periphery) {year}: {_node_name(node)}",
                                                   _node_metrics(node)), max_width=300),
                ).add_to(fg_year)

        if bary_nodes:
            for label, coords in _shortest_paths_latlon(info, bary_nodes[0]):
                folium.PolyLine(coords, color=color, weight=2, opacity=0.6, dash_array="4, 6",
                                tooltip=f"{year}: шлях до {label}").add_to(fg_paths)

        fg_year.add_to(m)
        positions[year] = {
            "bary_ll": _node_latlon(bary_nodes[0]) if bary_nodes else None,
            "bary_geom": bary_nodes[0].get("geometry") if bary_nodes and hasattr(bary_nodes[0], "get") else None,
            "geo_ll": geo_ll,
            "geo_geom": geo,
        }

    # --- вектори зсуву ----------------------------------------------------
    if 2025 in positions and 2026 in positions:
        p25, p26 = positions[2025], positions[2026]
        d_geo = _shift_km(p25["geo_geom"], p26["geo_geom"])
        d_bary = _shift_km(p25["bary_geom"], p26["bary_geom"])
        _add_shift_vector(fg_shift, p25["geo_ll"], p26["geo_ll"], "#7c3aed",
                          f"Зсув географічного центроїда 2025→2026"
                          + (f": {d_geo:.1f} км" if d_geo is not None else ""))
        _add_shift_vector(fg_shift, p25["bary_ll"], p26["bary_ll"], "#059669",
                          f"Зсув барицентра 2025→2026"
                          + (f": {d_bary:.1f} км" if d_bary is not None else ""))
    fg_paths.add_to(m)
    fg_shift.add_to(m)

    _add_legend(m, "Q2 · Топологічний vs географічний центр", [
        (YEAR_COLORS[2025], "2025 (★ барицентр, ⌖ nx.center)", "circle"),
        (YEAR_COLORS[2026], "2026 (★ барицентр, ⌖ nx.center)", "circle"),
        ("#111827", "● з чорним контуром — географічний центроїд", "circle"),
        ("#7c3aed", "Зсув центроїда 2025 → 2026", "line"),
        ("#059669", "Зсув барицентра 2025 → 2026", "line"),
        ("#6b7280", "Буфер 100 км (суцільний) / 250 км (пунктир)", "dash"),
    ])

    _fit_to(m, [gdf_buf], all_points)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ---------------------------------------------------------------------------
# Карта 3 — хаби, мости та відстань до фронту
# ---------------------------------------------------------------------------


def build_q3_hubs_map(
    enriched_nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    core_tess_gdf: gpd.GeoDataFrame,
    min_edge_weight: int = 15,
) -> folium.Map:
    """Build Folium map of UAV hubs, bridges, k-core polygons, and strong links.

    Args:
        enriched_nodes_df: Node table enriched with ``pagerank``, ``betweenness``,
            ``in_max_k_core``, ``distfront_ref_km``, and ``frontline_zone`` (from Q3).
        edges_df: Co-occurrence edge table with ``source``, ``target``, and ``weight``.
        core_tess_gdf: ``gpd.GeoDataFrame`` of tessellated ``k-core`` polygons (from Q3).
        min_edge_weight: Minimum edge weight to render connecting ``PolyLine`` segments.

    Returns:
        Interactive ``folium.Map`` showing ``k-core`` settlement polygons, strong
        co-occurrence links, and ``CircleMarker`` nodes sized by PageRank and
        colored by frontline zone.
    """
    m = _base_ukraine_map()
    nodes = enriched_nodes_df.dropna(subset=["latitude", "longitude"]).copy()
    names = (nodes.set_index("geonameid")["asciiname"].to_dict()
             if {"geonameid", "asciiname"} <= set(nodes.columns) else {})

    # --- k-core полігони --------------------------------------------------
    fg_core = folium.FeatureGroup(name="Полігони k-core ядра", show=True)
    core = core_tess_gdf
    if core is not None and not core.empty and "geonameid" in core.columns and "geonameid" in nodes.columns:
        extra_cols = [c for c in ("asciiname", "pagerank", "attack_days") if c in nodes.columns and c not in core.columns]
        if extra_cols:
            core = core.merge(nodes[["geonameid"] + extra_cols].drop_duplicates("geonameid"), on="geonameid", how="left")
    gdf_core = _prepare_gdf(core, ["geonameid", "asciiname", "tess_area_km2", "attack_days", "pagerank"])
    if gdf_core is not None:
        fields = [c for c in ("asciiname", "geonameid", "tess_area_km2", "attack_days", "pagerank") if c in gdf_core.columns]
        aliases_map = {"asciiname": "Нас. пункт", "geonameid": "geonameid", "tess_area_km2": "Площа комірки, км²",
                       "attack_days": "Днів атак", "pagerank": "PageRank"}
        folium.GeoJson(
            gdf_core,
            style_function=lambda _: {"color": "#b45309", "weight": 1, "fillColor": "#f59e0b", "fillOpacity": 0.35},
            highlight_function=lambda _: {"weight": 3, "fillOpacity": 0.6},
            tooltip=folium.GeoJsonTooltip(fields=fields, aliases=[aliases_map[f] for f in fields], sticky=True),
        ).add_to(fg_core)
    fg_core.add_to(m)

    # --- найсильніші ребра ------------------------------------------------
    fg_edges = folium.FeatureGroup(name=f"Найсильніші зв’язки (weight ≥ {min_edge_weight})", show=False)
    coords = nodes.drop_duplicates("geonameid").set_index("geonameid")[["latitude", "longitude"]].to_dict("index") \
        if "geonameid" in nodes.columns else {}
    if edges_df is not None and not edges_df.empty and {"source", "target", "weight"} <= set(edges_df.columns):
        strong = edges_df[edges_df["weight"] >= min_edge_weight].sort_values("weight", ascending=False).head(400)
        if not strong.empty:
            g_strong = nx.from_pandas_edgelist(strong, "source", "target", edge_attr="weight")
            w_min, w_max = strong["weight"].min(), strong["weight"].max()
            # спочатку слабші, щоб сильніші лінії малювались зверху
            for u, v, data in sorted(g_strong.edges(data=True), key=lambda e: e[2]["weight"]):
                if u not in coords or v not in coords:
                    continue
                w = data["weight"]
                t = (w - w_min) / (w_max - w_min) if w_max > w_min else 1.0
                folium.PolyLine(
                    [[coords[u]["latitude"], coords[u]["longitude"]], [coords[v]["latitude"], coords[v]["longitude"]]],
                    color="#334155",
                    weight=1 + 7 * t,
                    opacity=0.35 + 0.5 * t,
                    tooltip=f"{names.get(u, u)} — {names.get(v, v)}: {w} спільних днів",
                ).add_to(fg_edges)
    fg_edges.add_to(m)

    # --- вузли: хаби (PageRank) + мости (betweenness) ----------------------
    fg_nodes = folium.FeatureGroup(name="Вузли (розмір = PageRank, колір = зона фронту)", show=True)
    fg_bridges = folium.FeatureGroup(name="Мости: топ-10 betweenness", show=True)

    pr_max = float(nodes["pagerank"].max()) if "pagerank" in nodes.columns and len(nodes) else 0.0
    if not math.isfinite(pr_max):
        pr_max = 0.0
    top_bridges = set(nodes.nlargest(10, "betweenness").index) if "betweenness" in nodes.columns and len(nodes) else set()
    top_hubs = set(nodes.nlargest(10, "pagerank").index) if "pagerank" in nodes.columns and len(nodes) else set()
    if "pagerank" in nodes.columns:
        nodes = nodes.sort_values("pagerank")  # великі кружки — зверху

    popup_fields = [
        ("ADM1_NAME", "Область"), ("attack_days", "Днів атак"), ("pagerank", "PageRank"),
        ("betweenness", "Betweenness"), ("degree", "Ступінь"), ("strength", "Сила (Σ ваг)"),
        ("core_number", "Core number"), ("in_max_k_core", "У max k-core"),
        ("distfront_ref_km", "Відстань до фронту, км"), ("frontline_zone", "Зона фронту"),
    ]

    for idx, row in zip(nodes.index, nodes.itertuples()):
        zone_label, color = _front_zone(row)
        raw_pr = getattr(row, "pagerank", 0)
        pr = float(raw_pr) if not _is_na(raw_pr) and math.isfinite(float(raw_pr)) else 0.0
        radius = 3 + 15 * math.sqrt(max(pr, 0.0) / pr_max) if pr_max > 0 else 5
        raw_core = getattr(row, "in_max_k_core", False)
        in_core = bool(raw_core) if not _is_na(raw_core) else False
        raw_name = getattr(row, "asciiname", None)
        if _is_na(raw_name):
            raw_name = getattr(row, "geonameid", "вузол")
        name = str(raw_name)
        tags = []
        if idx in top_hubs:
            tags.append("хаб (топ-10 PageRank)")
        if idx in top_bridges:
            tags.append("міст (топ-10 betweenness)")
        if in_core:
            tags.append("ядро k-core")
        metrics = {label: getattr(row, col) for col, label in popup_fields if hasattr(row, col)}
        if tags:
            metrics["Роль"] = ", ".join(tags)
        folium.CircleMarker(
            [row.latitude, row.longitude],
            radius=radius,
            color="#111827" if in_core else color,
            weight=2 if in_core else 1,
            fill=True,
            fill_color=color,
            fill_opacity=0.75,
            tooltip=f"{name} · PR {pr:.4f} · {zone_label}",
            popup=folium.Popup(_popup_html(name, metrics), max_width=340),
        ).add_to(fg_nodes)

        if idx in top_bridges:
            raw_bw = getattr(row, "betweenness", 0)
            bw = float(raw_bw) if not _is_na(raw_bw) and math.isfinite(float(raw_bw)) else 0.0
            folium.Marker(
                [row.latitude, row.longitude],
                tooltip=f"Міст: {name} (betweenness {bw:.4f})",
                popup=folium.Popup(_popup_html(f"Міст: {name}", metrics), max_width=340),
                icon=folium.Icon(color="black", icon="exchange", prefix="fa"),
            ).add_to(fg_bridges)

    fg_nodes.add_to(m)
    fg_bridges.add_to(m)

    _add_legend(m, "Q3 · Хаби, мости та фронт", [
        *[(c, label, "circle") for label, c in FRONT_ZONES],
        ("#ffffff", "Розмір кружка ∝ √PageRank; чорний контур — у k-core", "circle"),
        ("#111827", "Маркер ⇄ — міст (топ-10 betweenness)", "square"),
        ("#f59e0b", "Полігони k-core ядра", "square"),
        ("#334155", f"Зв’язки weight ≥ {min_edge_weight} (товщина ∝ weight)", "line"),
    ])

    _fit_to(m, [gdf_core], nodes[["latitude", "longitude"]].values.tolist())
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def save_map_html(m: folium.Map, output_path: Path) -> Path:
    """Save a Folium map to an HTML file on disk.

    Args:
        m: Rendered ``folium.Map`` object.
        output_path: Destination ``.html`` file path.

    Returns:
        Resolved ``Path`` to the saved HTML file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))
    return output_path.resolve()
