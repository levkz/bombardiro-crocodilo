"""Question 2 package: topological center vs geographic centroid analysis."""

from .q2_analysis import (
    analyze_center_shift_and_buffers,
    analyze_year,
    find_topological_and_geo_centers,
)

__all__ = ["find_topological_and_geo_centers", "analyze_center_shift_and_buffers", "analyze_year"]
import networkx as nx

def analyze_year(G, nodes_gdf):
    nodes = nodes_gdf.to_crs("EPSG:32636")
    nodes = nodes[nodes["geonameid"].isin(G.nodes())]

    largest = G.subgraph(max(nx.connected_components(G), key=len))
    center_id = nx.barycenter(largest)[0]

    center_point = nodes[nodes["geonameid"] == center_id].geometry.iloc[0]
    center_name = nodes[nodes["geonameid"] == center_id]["asciiname"].iloc[0]
    geo_centroid = nodes.geometry.union_all().centroid

    distance_km = center_point.distance(geo_centroid) / 1000
    return center_name, center_point, distance_km
