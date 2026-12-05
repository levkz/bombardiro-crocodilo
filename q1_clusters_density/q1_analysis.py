"""Mock implementation for Question 1: Geography & Connectivity Dynamics (Кароліна).

Replace the mock bodies with full NetworkX (Louvain, modularity, density,
average_clustering) and GeoPandas (concave_hull, convex_hull, area, union_all,
intersection, symmetric_difference) computations while preserving signatures.
"""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import Polygon


def detect_attack_clusters(
    G: nx.Graph,
    nodes_gdf: gpd.GeoDataFrame,
    hull_ratio: float = 0.3,
    seed: int = 42,
) -> tuple[gpd.GeoDataFrame, dict[str, float | int]]:
    """[MOCK] Detect UAV co-occurrence communities and compute their spatial hulls.

    Args:
        G: Weighted undirected co-occurrence ``nx.Graph`` for a single year/window
            (edges carry ``weight``).
        nodes_gdf: ``gpd.GeoDataFrame`` of settlement point geometries projected in
            metric CRS ``EPSG:32636``, containing ``geonameid`` and ``attack_days``.
        hull_ratio: Concavity parameter passed to ``GeoSeries.concave_hull`` in ``[0, 1]``
            when building cluster polygons (unused in mock).
        seed: Random seed for reproducible Louvain community detection (unused in mock).

    Returns:
        Tuple ``(clusters_gdf, graph_stats)``:
        - ``clusters_gdf``: ``gpd.GeoDataFrame`` (CRS ``EPSG:32636``) with one polygon
          row per detected community and columns:
          ``['community_id', 'n_nodes', 'total_attack_days', 'area_km2',
          'convex_area_km2', 'is_mock', 'geometry']``.
        - ``graph_stats``: ``dict`` with keys ``'n_nodes'``, ``'n_edges'``,
          ``'density'``, ``'avg_clustering'``, ``'modularity'``, ``'n_communities'``,
          ``'total_cluster_area_km2'``, ``'is_mock'``.
    """
    _ = (hull_ratio, seed)
    utm_gdf = nodes_gdf.to_crs("EPSG:32636") if nodes_gdf.crs != "EPSG:32636" else nodes_gdf
    active = utm_gdf[utm_gdf["geonameid"].isin(G.nodes())].copy()

    if active.empty:
        empty_gdf = gpd.GeoDataFrame(
            columns=[
                "community_id",
                "n_nodes",
                "total_attack_days",
                "area_km2",
                "convex_area_km2",
                "is_mock",
                "geometry",
            ],
            geometry="geometry",
            crs="EPSG:32636",
        )
        return empty_gdf, {
            "n_nodes": 0,
            "n_edges": 0,
            "density": 0.0,
            "avg_clustering": 0.0,
            "modularity": 0.0,
            "n_communities": 0,
            "total_cluster_area_km2": 0.0,
            "is_mock": True,
        }

    # [MOCK] Partition active nodes into 2 synthetic east/west clusters by median X coordinate.
    median_x = active.geometry.x.median()
    active["community_id"] = (active.geometry.x >= median_x).astype(int)

    rows = []
    for cid, grp in active.groupby("community_id"):
        hull = grp.geometry.union_all().convex_hull
        if isinstance(hull, Polygon):
            poly = hull
        else:
            poly = grp.geometry.buffer(15_000).union_all()
        area_km2 = float(poly.area / 1e6)
        rows.append(
            {
                "community_id": int(cid),
                "n_nodes": int(len(grp)),
                "total_attack_days": int(grp["attack_days"].sum()) if "attack_days" in grp else 0,
                "area_km2": round(area_km2, 2),
                "convex_area_km2": round(area_km2, 2),
                "is_mock": True,
                "geometry": poly,
            }
        )

    clusters_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:32636")
    stats: dict[str, float | int] = {
        "n_nodes": int(G.number_of_nodes()),
        "n_edges": int(G.number_of_edges()),
        "density": round(float(nx.density(G)), 4) if G.number_of_nodes() > 1 else 0.0,
        "avg_clustering": 0.05,  # [MOCK] placeholder value
        "modularity": 0.10,  # [MOCK] placeholder value
        "n_communities": int(len(clusters_gdf)),
        "total_cluster_area_km2": round(float(clusters_gdf["area_km2"].sum()), 2),
        "is_mock": True,
    }
    return clusters_gdf, stats


def compare_cluster_territories(
    clusters_2025: gpd.GeoDataFrame,
    clusters_2026: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """[MOCK] Compare 2025 and 2026 cluster footprints via spatial set operations.

    Args:
        clusters_2025: ``gpd.GeoDataFrame`` of 2025 cluster polygons (CRS ``EPSG:32636``),
            as returned by :func:`detect_attack_clusters`.
        clusters_2026: ``gpd.GeoDataFrame`` of 2026 cluster polygons (CRS ``EPSG:32636``),
            as returned by :func:`detect_attack_clusters`.

    Returns:
        Tuple ``(territory_diff_gdf, comparison_df)``:
        - ``territory_diff_gdf``: ``gpd.GeoDataFrame`` (CRS ``EPSG:32636``) with rows for
          ``'persistent_intersection'``, ``'changed_symmetric_diff'``, and ``'new_in_2026'``,
          columns ``['zone_type', 'area_km2', 'is_mock', 'geometry']``.
        - ``comparison_df``: ``pd.DataFrame`` summarizing area overlap and change metrics
          (columns: ``['metric', 'value_km2', 'is_mock']``).
    """
    fp_25 = clusters_2025.to_crs("EPSG:32636").geometry.union_all()
    fp_26 = clusters_2026.to_crs("EPSG:32636").geometry.union_all()

    inter_geom = fp_25.intersection(fp_26)
    sym_diff_geom = fp_25.symmetric_difference(fp_26)
    new_26_geom = fp_26.difference(fp_25)

    diff_rows = [
        {
            "zone_type": "persistent_intersection",
            "area_km2": round(float(inter_geom.area / 1e6), 2),
            "is_mock": True,
            "geometry": inter_geom,
        },
        {
            "zone_type": "changed_symmetric_diff",
            "area_km2": round(float(sym_diff_geom.area / 1e6), 2),
            "is_mock": True,
            "geometry": sym_diff_geom,
        },
        {
            "zone_type": "new_in_2026",
            "area_km2": round(float(new_26_geom.area / 1e6), 2),
            "is_mock": True,
            "geometry": new_26_geom,
        },
    ]
    territory_diff_gdf = gpd.GeoDataFrame(diff_rows, geometry="geometry", crs="EPSG:32636")

    comparison_df = pd.DataFrame(
        [
            {"metric": "footprint_2025_km2", "value_km2": round(float(fp_25.area / 1e6), 2), "is_mock": True},
            {"metric": "footprint_2026_km2", "value_km2": round(float(fp_26.area / 1e6), 2), "is_mock": True},
            {"metric": "persistent_intersection_km2", "value_km2": diff_rows[0]["area_km2"], "is_mock": True},
            {"metric": "symmetric_difference_km2", "value_km2": diff_rows[1]["area_km2"], "is_mock": True},
            {"metric": "new_in_2026_km2", "value_km2": diff_rows[2]["area_km2"], "is_mock": True},
        ]
    )
    return territory_diff_gdf, comparison_df
