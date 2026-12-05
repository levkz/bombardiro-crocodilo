"""Mock implementation for Question 2: Topological Center vs Geographic Center (Софія).

Replace the mock bodies with full NetworkX (LCC extraction, eccentricity,
center, barycenter, closeness_centrality, radius, diameter, periphery) and
GeoPandas (centroid, representative_point, distance, buffer) computations.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import Point


def find_topological_and_geo_centers(
    G: nx.Graph,
    nodes_gdf: gpd.GeoDataFrame,
    year: int,
) -> dict[str, Any]:
    """[MOCK] Compute topological centers (LCC) and geographic centroids for one year.

    Args:
        G: Weighted undirected co-occurrence ``nx.Graph`` for a single year/window.
        nodes_gdf: ``gpd.GeoDataFrame`` of settlement geometries in ``EPSG:32636``
            containing ``geonameid``, ``asciiname``, ``ADM1_NAME``, and ``attack_days``.
        year: Calendar year label (e.g., ``2025`` or ``2026``).

    Returns:
        Dictionary summarizing topological and spatial centers:
        - ``'year'`` (int): Year label.
        - ``'lcc_size'`` (int): Node count of largest connected component.
        - ``'radius'`` (int): Graph radius on LCC.
        - ``'diameter'`` (int): Graph diameter on LCC.
        - ``'center_nodes'`` (list[dict]): Nodes in ``nx.center(G_lcc)``.
        - ``'barycenter_nodes'`` (list[dict]): Nodes in ``nx.barycenter(G_lcc)``.
        - ``'periphery_nodes'`` (list[dict]): Sample nodes in ``nx.periphery(G_lcc)``.
        - ``'geo_centroid'`` (shapely.Point): Unweighted centroid in ``EPSG:32636``.
        - ``'weighted_geo_centroid'`` (shapely.Point): Attack-days-weighted centroid in ``EPSG:32636``.
        - ``'center_to_centroid_km'`` (float): Distance (km) from top center to ``geo_centroid``.
        - ``'barycenter_to_centroid_km'`` (float): Distance (km) from barycenter to ``geo_centroid``.
        - ``'nodes_enriched_gdf'`` (gpd.GeoDataFrame): Copy of ``nodes_gdf`` with center flags.
        - ``'is_mock'`` (bool): Flag indicating mock output.
    """
    utm = nodes_gdf.to_crs("EPSG:32636") if nodes_gdf.crs != "EPSG:32636" else nodes_gdf.copy()
    active = utm[utm["geonameid"].isin(G.nodes())].copy()

    if active.empty:
        raise ValueError(f"No active nodes found in GeoDataFrame for year={year}.")

    lcc_nodes = max(nx.connected_components(G), key=len)
    # [MOCK] Pick the node with highest attack_days as a placeholder center/barycenter.
    top_row = active.sort_values("attack_days", ascending=False).iloc[0]
    bottom_row = active.sort_values("attack_days", ascending=True).iloc[0]

    top_info = {
        "geonameid": int(top_row["geonameid"]),
        "asciiname": str(top_row["asciiname"]),
        "ADM1_NAME": str(top_row["ADM1_NAME"]),
        "geometry": top_row.geometry,
    }
    periph_info = {
        "geonameid": int(bottom_row["geonameid"]),
        "asciiname": str(bottom_row["asciiname"]),
        "ADM1_NAME": str(bottom_row["ADM1_NAME"]),
        "geometry": bottom_row.geometry,
    }

    geo_centroid: Point = active.geometry.union_all().centroid
    weights = active["attack_days"].astype(float)
    w_x = float((active.geometry.x * weights).sum() / weights.sum())
    w_y = float((active.geometry.y * weights).sum() / weights.sum())
    weighted_centroid = Point(w_x, w_y)

    dist_km = round(float(top_row.geometry.distance(geo_centroid) / 1e3), 2)

    active["is_center"] = active["geonameid"] == top_info["geonameid"]
    active["is_barycenter"] = active["geonameid"] == top_info["geonameid"]
    active["is_periphery"] = active["geonameid"] == periph_info["geonameid"]
    active["closeness"] = 0.50  # [MOCK] placeholder
    active["eccentricity"] = 2  # [MOCK] placeholder

    return {
        "year": year,
        "lcc_size": int(len(lcc_nodes)),
        "radius": 2,  # [MOCK] placeholder
        "diameter": 4,  # [MOCK] placeholder
        "center_nodes": [top_info],
        "barycenter_nodes": [top_info],
        "periphery_nodes": [periph_info],
        "geo_centroid": geo_centroid,
        "weighted_geo_centroid": weighted_centroid,
        "center_to_centroid_km": dist_km,
        "barycenter_to_centroid_km": dist_km,
        "nodes_enriched_gdf": active,
        "is_mock": True,
    }


def analyze_center_shift_and_buffers(
    center_2025: dict[str, Any],
    center_2026: dict[str, Any],
    nodes_2025_gdf: gpd.GeoDataFrame,
    nodes_2026_gdf: gpd.GeoDataFrame,
    radii_km: tuple[int, ...] = (100, 250),
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """[MOCK] Measure 2025→2026 center shifts and attack shares inside buffer rings.

    Args:
        center_2025: Output dictionary for 2025 from :func:`find_topological_and_geo_centers`.
        center_2026: Output dictionary for 2026 from :func:`find_topological_and_geo_centers`.
        nodes_2025_gdf: 2025 settlement ``gpd.GeoDataFrame`` in ``EPSG:32636``.
        nodes_2026_gdf: 2026 settlement ``gpd.GeoDataFrame`` in ``EPSG:32636``.
        radii_km: Buffer radii (in km) around each year's topological barycenter.

    Returns:
        Tuple ``(summary_df, buffers_gdf)``:
        - ``summary_df``: ``pd.DataFrame`` with shift distances (km) and buffer capture
          ratios (``['metric', 'value', 'unit', 'is_mock']``).
        - ``buffers_gdf``: ``gpd.GeoDataFrame`` (CRS ``EPSG:32636``) of concentric
          buffer polygons with columns ``['year', 'radius_km', 'share_nodes',
          'share_attack_days', 'is_mock', 'geometry']``.
    """
    bary_25: Point = center_2025["barycenter_nodes"][0]["geometry"]
    bary_26: Point = center_2026["barycenter_nodes"][0]["geometry"]
    geo_25: Point = center_2025["geo_centroid"]
    geo_26: Point = center_2026["geo_centroid"]

    summary_rows = [
        {
            "metric": "barycenter_shift_2025_to_2026",
            "value": round(float(bary_25.distance(bary_26) / 1e3), 2),
            "unit": "km",
            "is_mock": True,
        },
        {
            "metric": "geo_centroid_shift_2025_to_2026",
            "value": round(float(geo_25.distance(geo_26) / 1e3), 2),
            "unit": "km",
            "is_mock": True,
        },
        {
            "metric": "topo_vs_geo_distance_2025",
            "value": center_2025["barycenter_to_centroid_km"],
            "unit": "km",
            "is_mock": True,
        },
        {
            "metric": "topo_vs_geo_distance_2026",
            "value": center_2026["barycenter_to_centroid_km"],
            "unit": "km",
            "is_mock": True,
        },
    ]

    buffer_rows = []
    for yr, center_info, gdf in [
        (2025, center_2025, nodes_2025_gdf.to_crs("EPSG:32636")),
        (2026, center_2026, nodes_2026_gdf.to_crs("EPSG:32636")),
    ]:
        bary_pt: Point = center_info["barycenter_nodes"][0]["geometry"]
        total_attacks = max(float(gdf["attack_days"].sum()), 1.0)
        for r_km in radii_km:
            ring = bary_pt.buffer(r_km * 1_000)
            inside = gdf[gdf.geometry.within(ring)]
            share_nodes = round(float(len(inside) / max(len(gdf), 1)), 4)
            share_attacks = round(float(inside["attack_days"].sum() / total_attacks), 4)
            buffer_rows.append(
                {
                    "year": yr,
                    "radius_km": int(r_km),
                    "share_nodes": share_nodes,
                    "share_attack_days": share_attacks,
                    "is_mock": True,
                    "geometry": ring,
                }
            )
            summary_rows.append(
                {
                    "metric": f"share_attack_days_within_{r_km}km_{yr}",
                    "value": round(share_attacks * 100, 2),
                    "unit": "%",
                    "is_mock": True,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    buffers_gdf = gpd.GeoDataFrame(buffer_rows, geometry="geometry", crs="EPSG:32636")
    return summary_df, buffers_gdf
