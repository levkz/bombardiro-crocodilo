"""Mock Folium map builders for Questions 1, 2, and 3 (Ярко).

Replace the mock styling/layers with full multi-layer Folium visualizations
(HeatMap, styled GeoJson per community, shortest-path PolyLines, rich Popups,
and custom legends) while keeping function signatures intact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import pandas as pd

UKRAINE_CENTER = [48.5, 31.5]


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
        return gdf.set_crs("EPSG:4326")
    return gdf.to_crs("EPSG:4326") if str(gdf.crs) != "EPSG:4326" else gdf


def build_q1_clusters_map(
    clusters_2025: gpd.GeoDataFrame,
    clusters_2026: gpd.GeoDataFrame,
    diff_gdf: gpd.GeoDataFrame,
    nodes_2025_df: pd.DataFrame | None = None,
    nodes_2026_df: pd.DataFrame | None = None,
) -> folium.Map:
    """[MOCK] Build multi-layer Folium map comparing 2025 vs 2026 UAV attack clusters.

    Args:
        clusters_2025: ``gpd.GeoDataFrame`` of 2025 cluster polygons (from Q1).
        clusters_2026: ``gpd.GeoDataFrame`` of 2026 cluster polygons (from Q1).
        diff_gdf: ``gpd.GeoDataFrame`` of persistent/changed territories (from Q1).
        nodes_2025_df: Optional 2025 node table with ``latitude``, ``longitude``,
            and ``attack_days`` for a HeatMap layer (unused in mock).
        nodes_2026_df: Optional 2026 node table with ``latitude``, ``longitude``,
            and ``attack_days`` for a HeatMap layer (unused in mock).

    Returns:
        Interactive ``folium.Map`` with toggleable ``FeatureGroup`` layers for
        2025 clusters, 2026 clusters, and territorial difference polygons.
    """
    _ = (nodes_2025_df, nodes_2026_df)
    m = _base_ukraine_map()

    fg_25 = folium.FeatureGroup(name="[MOCK] Кластери 2025", show=True)
    folium.GeoJson(
        _to_wgs84_geojson(clusters_2025)[["community_id", "n_nodes", "area_km2", "geometry"]].to_json(),
        style_function=lambda _: {"color": "#2563eb", "weight": 2, "fillOpacity": 0.2},
    ).add_to(fg_25)
    fg_25.add_to(m)

    fg_26 = folium.FeatureGroup(name="[MOCK] Кластери 2026", show=True)
    folium.GeoJson(
        _to_wgs84_geojson(clusters_2026)[["community_id", "n_nodes", "area_km2", "geometry"]].to_json(),
        style_function=lambda _: {"color": "#dc2626", "weight": 2, "fillOpacity": 0.2},
    ).add_to(fg_26)
    fg_26.add_to(m)

    fg_diff = folium.FeatureGroup(name="[MOCK] Зміна територій (intersection / diff)", show=False)
    folium.GeoJson(
        _to_wgs84_geojson(diff_gdf)[["zone_type", "area_km2", "geometry"]].to_json(),
        style_function=lambda _: {"color": "#16a34a", "weight": 2, "dashArray": "5, 5", "fillOpacity": 0.15},
    ).add_to(fg_diff)
    fg_diff.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def build_q2_centers_map(
    center_2025: dict[str, Any],
    center_2026: dict[str, Any],
    buffers_gdf: gpd.GeoDataFrame,
) -> folium.Map:
    """[MOCK] Build Folium map comparing topological centers, centroids, and reach buffers.

    Args:
        center_2025: 2025 center dictionary returned by
            ``q2_topological_center.find_topological_and_geo_centers``.
        center_2026: 2026 center dictionary returned by
            ``q2_topological_center.find_topological_and_geo_centers``.
        buffers_gdf: ``gpd.GeoDataFrame`` of 100/250 km buffer polygons around
            topological barycenters (from Q2).

    Returns:
        Interactive ``folium.Map`` displaying center/barycenter markers,
        geographic centroids, shift vectors, and concentric buffer rings.
    """
    m = _base_ukraine_map()

    fg_buffers = folium.FeatureGroup(name="[MOCK] Буферні зони (100 / 250 км)", show=True)
    folium.GeoJson(
        _to_wgs84_geojson(buffers_gdf)[["year", "radius_km", "share_attack_days", "geometry"]].to_json(),
        style_function=lambda feat: {
            "color": "#2563eb" if feat["properties"]["year"] == 2025 else "#dc2626",
            "weight": 1.5,
            "fillOpacity": 0.06,
        },
    ).add_to(fg_buffers)
    fg_buffers.add_to(m)

    fg_markers = folium.FeatureGroup(name="[MOCK] Центри 2025 vs 2026", show=True)
    centroid_coords = []
    for yr, info, color in [(2025, center_2025, "blue"), (2026, center_2026, "red")]:
        bary = info["barycenter_nodes"][0]
        bary_wgs = gpd.GeoSeries([bary["geometry"]], crs="EPSG:32636").to_crs("EPSG:4326").iloc[0]
        geo_wgs = gpd.GeoSeries([info["geo_centroid"]], crs="EPSG:32636").to_crs("EPSG:4326").iloc[0]
        centroid_coords.append([geo_wgs.y, geo_wgs.x])

        folium.Marker(
            location=[bary_wgs.y, bary_wgs.x],
            popup=f"[MOCK] Барицентр {yr}: {bary['asciiname']}",
            icon=folium.Icon(color=color, icon="star"),
        ).add_to(fg_markers)
        folium.CircleMarker(
            location=[geo_wgs.y, geo_wgs.x],
            radius=7,
            color=color,
            fill=True,
            popup=f"[MOCK] Географічний центроїд {yr}",
        ).add_to(fg_markers)

    if len(centroid_coords) == 2:
        folium.PolyLine(centroid_coords, color="#7c3aed", weight=3, tooltip="[MOCK] Зсув центроїда 2025→2026").add_to(fg_markers)

    fg_markers.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def build_q3_hubs_map(
    enriched_nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    core_tess_gdf: gpd.GeoDataFrame,
    min_edge_weight: int = 15,
) -> folium.Map:
    """[MOCK] Build Folium map of UAV hubs, bridges, k-core polygons, and strong links.

    Args:
        enriched_nodes_df: Node table enriched with ``pagerank``, ``betweenness``,
            ``in_max_k_core``, ``distfront_ref_km``, and ``frontline_zone`` (from Q3).
        edges_df: Co-occurrence edge table with ``source``, ``target``, and ``weight``.
        core_tess_gdf: ``gpd.GeoDataFrame`` of tessellated ``k-core`` polygons (from Q3).
        min_edge_weight: Minimum edge weight to render connecting ``PolyLine`` segments.

    Returns:
        Interactive ``folium.Map`` showing ``k-core`` settlement polygons, strong
        co-occurrence links, and ``CircleMarker`` nodes colored by frontline zone.
    """
    m = _base_ukraine_map()

    fg_core = folium.FeatureGroup(name="[MOCK] Полігони k-core ядра", show=True)
    if not core_tess_gdf.empty:
        folium.GeoJson(
            _to_wgs84_geojson(core_tess_gdf)[["geonameid", "tess_area_km2", "geometry"]].to_json(),
            style_function=lambda _: {"color": "#f59e0b", "weight": 1, "fillOpacity": 0.35},
        ).add_to(fg_core)
    fg_core.add_to(m)

    fg_edges = folium.FeatureGroup(name=f"[MOCK] Найсильніші зв’язки (w >= {min_edge_weight})", show=False)
    coords = enriched_nodes_df.set_index("geonameid")[["latitude", "longitude"]].to_dict("index")
    strong = edges_df[edges_df["weight"] >= min_edge_weight].head(150)
    for row in strong.itertuples():
        if row.source in coords and row.target in coords:
            p1 = [coords[row.source]["latitude"], coords[row.source]["longitude"]]
            p2 = [coords[row.target]["latitude"], coords[row.target]["longitude"]]
            folium.PolyLine([p1, p2], color="#64748b", weight=1.5, opacity=0.45).add_to(fg_edges)
    fg_edges.add_to(m)

    fg_nodes = folium.FeatureGroup(name="[MOCK] Хаби та мости", show=True)
    zone_colors = {
        "< 50 km (прифронтова)": "#dc2626",
        "50–150 km (ближній тил)": "#f97316",
        "> 150 km (глибокий тил)": "#2563eb",
    }
    for row in enriched_nodes_df.head(50).itertuples():
        color = zone_colors.get(row.frontline_zone, "#6b7280")
        radius = max(4.0, min(18.0, float(row.pagerank) * 250.0))
        folium.CircleMarker(
            location=[row.latitude, row.longitude],
            radius=radius,
            color=color,
            fill=True,
            fill_opacity=0.75,
            popup=(
                f"<b>{row.asciiname}</b> ({row.ADM1_NAME})<br>"
                f"Днів атак: {row.attack_days}<br>"
                f"[MOCK] PageRank: {row.pagerank:.4f}<br>"
                f"[MOCK] Betweenness: {row.betweenness:.4f}<br>"
                f"Зона фронту: {row.frontline_zone}"
            ),
        ).add_to(fg_nodes)
    fg_nodes.add_to(m)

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
    output_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(output_path))
    return output_path
