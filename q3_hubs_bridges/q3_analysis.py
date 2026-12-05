"""Mock implementation for Question 3: Hubs, Bridges & Frontline Distance (Ліда).

Replace the mock bodies with full NetworkX (pagerank, betweenness_centrality
with `inv_weight`, k_core) and GeoPandas (tessellation area join, frontline
zone aggregation, pairwise hub distances) computations.
"""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import pandas as pd


def identify_hubs_and_bridges(
    G: nx.Graph,
    nodes_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """[MOCK] Rank settlements as UAV network hubs (PageRank) and bridges (Betweenness).

    Args:
        G: Weighted undirected co-occurrence ``nx.Graph`` (edges carry ``weight`` and
            ``inv_weight = 1 / weight``).
        nodes_df: Node attribute ``pd.DataFrame`` containing ``geonameid``,
            ``asciiname``, ``ADM1_NAME``, ``attack_days``, ``distfront_ref_km``,
            and ``frontline_zone``.
        top_n: Number of top hub and bridge rows to return in the ranking tables.

    Returns:
        Tuple ``(enriched_nodes_df, top_hubs_df, top_bridges_df)``:
        - ``enriched_nodes_df``: ``pd.DataFrame`` of active graph nodes enriched with
          ``['pagerank', 'betweenness', 'core_number', 'in_max_k_core', 'is_mock']``.
        - ``top_hubs_df``: Top ``top_n`` settlements sorted descending by ``pagerank``.
        - ``top_bridges_df``: Top ``top_n`` settlements sorted descending by ``betweenness``.
    """
    active = nodes_df[nodes_df["geonameid"].isin(G.nodes())].copy()
    if active.empty:
        empty = active.assign(
            pagerank=pd.Series(dtype=float),
            betweenness=pd.Series(dtype=float),
            core_number=pd.Series(dtype=int),
            in_max_k_core=pd.Series(dtype=bool),
            is_mock=pd.Series(dtype=bool),
        )
        return empty, empty.copy(), empty.copy()

    # [MOCK] Derive synthetic rankings from degree & attack_days instead of PageRank/Betweenness.
    deg_map = dict(G.degree())
    active["degree"] = active["geonameid"].map(deg_map).fillna(0).astype(int)
    total_days = max(float(active["attack_days"].sum()), 1.0)
    active["pagerank"] = (active["attack_days"] / total_days).round(6)
    active["betweenness"] = (active["degree"] / max(float(active["degree"].max()), 1.0) * 0.25).round(6)
    active["core_number"] = active["degree"].clip(upper=10)
    max_core = int(active["core_number"].max())
    active["in_max_k_core"] = active["core_number"] == max_core
    active["is_mock"] = True

    top_hubs = active.sort_values("pagerank", ascending=False).head(top_n).reset_index(drop=True)
    top_bridges = active.sort_values("betweenness", ascending=False).head(top_n).reset_index(drop=True)
    return active.reset_index(drop=True), top_hubs, top_bridges


def analyze_kcore_and_frontline_zones(
    G: nx.Graph,
    enriched_nodes_df: pd.DataFrame,
    tess_gdf: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """[MOCK] Compute k-core tessellated territory area and aggregate metrics by frontline zone.

    Args:
        G: Weighted undirected co-occurrence ``nx.Graph`` (used in full implementation
            for ``nx.k_core``).
        enriched_nodes_df: Output ``enriched_nodes_df`` from :func:`identify_hubs_and_bridges`.
        tess_gdf: ``gpd.GeoDataFrame`` of settlement polygons from ``gn_UA_tess.geojson``
            projected to ``EPSG:32636`` and keyed by integer ``geonameid``.

    Returns:
        Tuple ``(zone_summary_df, core_tess_gdf)``:
        - ``zone_summary_df``: ``pd.DataFrame`` grouped by ``frontline_zone`` with columns
          ``['frontline_zone', 'n_nodes', 'mean_pagerank', 'mean_betweenness',
          'median_distfront_km', 'n_in_max_k_core', 'is_mock']``.
        - ``core_tess_gdf``: ``gpd.GeoDataFrame`` (CRS ``EPSG:32636``) of tessellated
          polygons belonging to the ``in_max_k_core`` subset, with ``tess_area_km2``.
    """
    _ = G
    zone_summary_df = (
        enriched_nodes_df.groupby("frontline_zone", as_index=False)
        .agg(
            n_nodes=("geonameid", "count"),
            mean_pagerank=("pagerank", "mean"),
            mean_betweenness=("betweenness", "mean"),
            median_distfront_km=("distfront_ref_km", "median"),
            n_in_max_k_core=("in_max_k_core", "sum"),
        )
        .assign(is_mock=True)
        .sort_values("median_distfront_km")
        .reset_index(drop=True)
    )

    core_nodes = enriched_nodes_df[enriched_nodes_df["in_max_k_core"]].copy()
    utm_tess = tess_gdf.to_crs("EPSG:32636") if tess_gdf.crs != "EPSG:32636" else tess_gdf
    core_tess_gdf = utm_tess.merge(
        core_nodes[
            [
                "geonameid",
                "attack_days",
                "pagerank",
                "betweenness",
                "core_number",
                "distfront_ref_km",
                "frontline_zone",
            ]
        ],
        on="geonameid",
        how="inner",
    )
    core_tess_gdf["tess_area_km2"] = (core_tess_gdf.geometry.area / 1e6).round(3)
    core_tess_gdf["is_mock"] = True
    return zone_summary_df, core_tess_gdf
