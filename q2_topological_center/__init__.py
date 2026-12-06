"""Question 2 package: topological center vs geographic centroid analysis."""

from .q2_analysis import analyze_center_shift_and_buffers, find_topological_and_geo_centers

__all__ = ["find_topological_and_geo_centers", "analyze_center_shift_and_buffers"]
def find_topological_and_geo_centers(G, nodes_gdf, year):
    nodes = nodes_gdf.to_crs("EPSG:32636")
    nodes = nodes[nodes["geonameid"].isin(G.nodes())].copy()

    largest = G.subgraph(max(nx.connected_components(G), key=len))
    ecc = nx.eccentricity(largest)
    center = nx.center(largest, e=ecc)
    barycenter = nx.barycenter(largest)
    periphery = nx.periphery(largest, e=ecc)
    closeness = nx.closeness_centrality(largest)

    nodes["is_center"] = nodes["geonameid"].isin(center)
    nodes["is_barycenter"] = nodes["geonameid"].isin(barycenter)
    nodes["is_periphery"] = nodes["geonameid"].isin(periphery)
    nodes["closeness"] = nodes["geonameid"].map(closeness)
    nodes["eccentricity"] = nodes["geonameid"].map(ecc)

    columns = ["geonameid", "asciiname", "ADM1_NAME", "geometry"]
    center_nodes = nodes[nodes["is_center"]][columns].to_dict("records")
    barycenter_nodes = nodes[nodes["is_barycenter"]][columns].to_dict("records")
    periphery_nodes = nodes[nodes["is_periphery"]][columns].to_dict("records")

    geo_centroid = nodes.geometry.union_all().centroid
    days = nodes["attack_days"]
    weighted_centroid = Point(
        (nodes.geometry.x * days).sum() / days.sum(),
        (nodes.geometry.y * days).sum() / days.sum(),
    )

    return {
        "year": year,
        "lcc_size": largest.number_of_nodes(),
        "radius": nx.radius(largest, e=ecc),
        "diameter": nx.diameter(largest, e=ecc),
        "center_nodes": center_nodes,
        "barycenter_nodes": barycenter_nodes,
        "periphery_nodes": periphery_nodes,
        "geo_centroid": geo_centroid,
        "weighted_geo_centroid": weighted_centroid,
        "center_to_centroid_km": center_nodes[0]["geometry"].distance(geo_centroid) / 1000,
        "barycenter_to_centroid_km": barycenter_nodes[0]["geometry"].distance(geo_centroid) / 1000,
        "nodes_enriched_gdf": nodes,
        "is_mock": False,
    }
