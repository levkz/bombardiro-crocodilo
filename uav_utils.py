"""Graph and geospatial utilities for analyzing prepared VIINA 2.0 UAV datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd


def build_nx_graph(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    min_weight: int = 3,
    drop_isolates: bool = True,
) -> nx.Graph:
    """Construct a weighted undirected NetworkX graph from prepared node and edge tables.

    Args:
        nodes_df: Node attribute DataFrame containing ``geonameid`` and settlement metadata.
        edges_df: Edge list DataFrame with ``source``, ``target``, ``weight``, and ``inv_weight``.
        min_weight: Minimum edge weight threshold to retain an edge in the graph.
        drop_isolates: Whether to remove isolated nodes with degree 0 after edge filtering.

    Returns:
        Weighted ``nx.Graph`` whose integer node IDs are ``geonameid`` values and whose
        edges carry ``weight`` and ``inv_weight`` attributes.
    """
    graph = nx.Graph()
    filtered_edges = edges_df[edges_df["weight"] >= min_weight]

    for _, row in nodes_df.iterrows():
        attrs = row.to_dict()
        node_id = int(attrs.pop("geonameid"))
        graph.add_node(node_id, **attrs)

    for _, row in filtered_edges.iterrows():
        graph.add_edge(
            int(row["source"]),
            int(row["target"]),
            weight=int(row["weight"]),
            inv_weight=float(row["inv_weight"]),
        )

    if drop_isolates:
        isolates = list(nx.isolates(graph))
        graph.remove_nodes_from(isolates)

    return graph


def _prepare_metric_graph(G: nx.Graph) -> nx.Graph:
    """Create a clean simple undirected copy of ``G`` ensuring ``weight`` and ``inv_weight`` exist.

    Args:
        G: Input NetworkX graph.

    Returns:
        Simple ``nx.Graph`` without self-loops and with numeric ``weight`` and ``inv_weight``
        on every edge.
    """
    work = nx.Graph(G)
    work.remove_edges_from(nx.selfloop_edges(work))
    for _, _, data in work.edges(data=True):
        w = float(data.get("weight", 1.0))
        if w <= 0:
            w = 1.0
        data["weight"] = w
        if "inv_weight" not in data or float(data["inv_weight"]) <= 0:
            data["inv_weight"] = 1.0 / w
    return work


def compute_graph_metrics(G: nx.Graph, seed: int = 42) -> pd.DataFrame:
    """Compute node-level and global structural metrics for a weighted co-occurrence graph.

    Computes degree, weighted strength, clustering coefficient, Louvain communities,
    PageRank (``weight``), betweenness centrality (``inv_weight``), k-core numbers,
    and largest-component distance metrics (eccentricity, closeness, center, barycenter,
    periphery). Global graph statistics are stored in ``metrics_df.attrs["graph_summary"]``.

    Args:
        G: Weighted undirected NetworkX graph built by :func:`build_nx_graph`.
        seed: Random seed passed to ``nx.community.louvain_communities`` for reproducibility.

    Returns:
        DataFrame with one row per node (sorted by descending ``pagerank``) containing:
        ``geonameid``, retained node attributes (``asciiname``, ``ADM1_NAME``, ``latitude``,
        ``longitude``, ``attack_days``, ``distfront_ref_km``, ``frontline_zone``,
        ``modal_status``), ``degree``, ``weighted_degree``, ``clustering``,
        ``community_id``, ``pagerank``, ``betweenness``, ``closeness``, ``eccentricity``,
        ``is_in_lcc``, ``is_center``, ``is_barycenter``, ``is_periphery``,
        ``core_number``, and ``in_max_k_core``.
        Global metrics are stored in ``df.attrs["graph_summary"]``.
    """
    metric_cols = [
        "geonameid",
        "asciiname",
        "ADM1_NAME",
        "latitude",
        "longitude",
        "attack_days",
        "distfront_ref_km",
        "frontline_zone",
        "modal_status",
        "degree",
        "weighted_degree",
        "clustering",
        "community_id",
        "pagerank",
        "betweenness",
        "closeness",
        "eccentricity",
        "is_in_lcc",
        "is_center",
        "is_barycenter",
        "is_periphery",
        "core_number",
        "in_max_k_core",
    ]
    if G.number_of_nodes() == 0:
        empty = pd.DataFrame(columns=metric_cols)
        empty.attrs["graph_summary"] = {
            "n_nodes": 0,
            "n_edges": 0,
            "density": 0.0,
            "avg_clustering": 0.0,
            "modularity": np.nan,
            "n_communities": 0,
            "n_components": 0,
            "lcc_size": 0,
            "radius": np.nan,
            "diameter": np.nan,
            "max_core": 0,
        }
        return empty

    work = _prepare_metric_graph(G)
    n_nodes = work.number_of_nodes()
    n_edges = work.number_of_edges()

    # Communities & global clustering/density
    if n_edges > 0:
        communities = nx.community.louvain_communities(work, weight="weight", seed=seed)
        modularity = float(nx.community.modularity(work, communities, weight="weight"))
        avg_clustering = float(nx.average_clustering(work, weight="weight"))
    else:
        communities = [{n} for n in work.nodes()]
        modularity = 0.0
        avg_clustering = 0.0

    community_map: dict[Any, int] = {}
    for cid, comm in enumerate(sorted(communities, key=len, reverse=True)):
        for node in comm:
            community_map[node] = cid

    degree_map = dict(work.degree())
    strength_map = dict(work.degree(weight="weight"))
    clustering_map = nx.clustering(work, weight="weight") if n_edges > 0 else {n: 0.0 for n in work.nodes()}
    pagerank_map = nx.pagerank(work, weight="weight") if n_edges > 0 else {n: 1.0 / n_nodes for n in work.nodes()}
    betweenness_map = (
        nx.betweenness_centrality(work, weight="inv_weight", normalized=True)
        if n_edges > 0
        else {n: 0.0 for n in work.nodes()}
    )
    core_map = nx.core_number(work)
    max_core = max(core_map.values()) if core_map else 0

    # Distance-based topological metrics require a connected subgraph (LCC).
    components = list(nx.connected_components(work))
    lcc_nodes = max(components, key=len)
    lcc_subgraph = work.subgraph(lcc_nodes).copy()

    if lcc_subgraph.number_of_nodes() > 1 and lcc_subgraph.number_of_edges() > 0:
        ecc_map = nx.eccentricity(lcc_subgraph)
        closeness_map = nx.closeness_centrality(lcc_subgraph)
        center_set = set(nx.center(lcc_subgraph, e=ecc_map))
        barycenter_set = set(nx.barycenter(lcc_subgraph))
        periphery_set = set(nx.periphery(lcc_subgraph, e=ecc_map))
        radius = int(nx.radius(lcc_subgraph, e=ecc_map))
        diameter = int(nx.diameter(lcc_subgraph, e=ecc_map))
    else:
        only_node = next(iter(lcc_nodes))
        ecc_map = {only_node: 0}
        closeness_map = {only_node: 0.0}
        center_set = {only_node}
        barycenter_set = {only_node}
        periphery_set = {only_node}
        radius = 0
        diameter = 0

    rows = []
    for node_id, attrs in work.nodes(data=True):
        c_num = int(core_map[node_id])
        rows.append(
            {
                "geonameid": int(node_id),
                "asciiname": attrs.get("asciiname"),
                "ADM1_NAME": attrs.get("ADM1_NAME"),
                "latitude": attrs.get("latitude"),
                "longitude": attrs.get("longitude"),
                "attack_days": attrs.get("attack_days"),
                "distfront_ref_km": attrs.get("distfront_ref_km"),
                "frontline_zone": attrs.get("frontline_zone"),
                "modal_status": attrs.get("modal_status"),
                "degree": int(degree_map[node_id]),
                "weighted_degree": float(strength_map[node_id]),
                "clustering": float(clustering_map[node_id]),
                "community_id": int(community_map[node_id]),
                "pagerank": float(pagerank_map[node_id]),
                "betweenness": float(betweenness_map[node_id]),
                "closeness": float(closeness_map[node_id]) if node_id in closeness_map else np.nan,
                "eccentricity": int(ecc_map[node_id]) if node_id in ecc_map else np.nan,
                "is_in_lcc": node_id in lcc_nodes,
                "is_center": node_id in center_set,
                "is_barycenter": node_id in barycenter_set,
                "is_periphery": node_id in periphery_set,
                "core_number": c_num,
                "in_max_k_core": c_num == max_core,
            }
        )

    metrics_df = pd.DataFrame(rows).sort_values("pagerank", ascending=False).reset_index(drop=True)
    metrics_df.attrs["graph_summary"] = {
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "density": float(nx.density(work)),
        "avg_clustering": avg_clustering,
        "modularity": modularity,
        "n_communities": int(len(communities)),
        "n_components": int(len(components)),
        "lcc_size": int(len(lcc_nodes)),
        "radius": radius,
        "diameter": diameter,
        "max_core": int(max_core),
    }
    return metrics_df


def nodes_to_geodataframe(nodes_df: pd.DataFrame, crs: str = "EPSG:4326") -> gpd.GeoDataFrame:
    """Convert a node DataFrame with ``longitude`` and ``latitude`` columns into a GeoDataFrame.

    Args:
        nodes_df: DataFrame containing ``longitude`` and ``latitude`` (WGS84) columns.
        crs: Target coordinate reference system (e.g., ``'EPSG:4326'`` or ``'EPSG:32636'``).

    Returns:
        ``gpd.GeoDataFrame`` with Point geometries projected to ``crs``.
    """
    gdf = gpd.GeoDataFrame(
        nodes_df.copy(),
        geometry=gpd.points_from_xy(nodes_df["longitude"], nodes_df["latitude"]),
        crs="EPSG:4326",
    )
    if crs != "EPSG:4326":
        gdf = gdf.to_crs(crs)
    return gdf


def load_tessellation(
    geojson_path: Path,
    geonameids: Iterable[int] | None = None,
    crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """Load VIINA tessellated settlement polygons (``gn_UA_tess.geojson``) keyed by ``geonameid``.

    Args:
        geojson_path: Path to ``Data/gn_UA_tess.geojson``.
        geonameids: Optional iterable of integer ``geonameid`` values to filter polygons to.
        crs: Target coordinate reference system (e.g., ``'EPSG:32636'`` for area in m²).

    Returns:
        ``gpd.GeoDataFrame`` of settlement polygons with integer ``geonameid`` in ``crs``.
    """
    tess = gpd.read_file(geojson_path)
    tess["geonameid"] = tess["geonameid"].astype(int)
    if geonameids is not None:
        id_set = {int(gid) for gid in geonameids}
        tess = tess[tess["geonameid"].isin(id_set)].copy()
    if crs != "EPSG:4326":
        tess = tess.to_crs(crs)
    return tess
