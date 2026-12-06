"""Question 2 package: topological center vs geographic centroid analysis."""

from .q2_analysis import analyze_center_shift_and_buffers, find_topological_and_geo_centers
import geopandas as gpd
import pandas as pd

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


def analyze_center_shift_and_buffers(
    center_2025,
    center_2026,
    nodes_2025_gdf,
    nodes_2026_gdf,
    radii_km=(100, 250),
):
    bary_2025 = center_2025["barycenter_nodes"][0]["geometry"]
    bary_2026 = center_2026["barycenter_nodes"][0]["geometry"]

    summary_rows = [
        ("barycenter_shift_2025_to_2026", bary_2025.distance(bary_2026) / 1000, "km"),
        ("geo_centroid_shift_2025_to_2026", center_2025["geo_centroid"].distance(center_2026["geo_centroid"]) / 1000, "km"),
        ("topo_vs_geo_distance_2025", center_2025["barycenter_to_centroid_km"], "km"),
        ("topo_vs_geo_distance_2026", center_2026["barycenter_to_centroid_km"], "km"),
    ]
    buffer_rows = []

    for year, bary_point, nodes_gdf in [(2025, bary_2025, nodes_2025_gdf), (2026, bary_2026, nodes_2026_gdf)]:
        nodes = nodes_gdf.to_crs("EPSG:32636")
        for radius_km in radii_km:
            circle = bary_point.buffer(radius_km * 1000)
            inside = nodes[nodes.geometry.within(circle)]
            share_nodes = len(inside) / len(nodes)
            share_attack_days = inside["attack_days"].sum() / nodes["attack_days"].sum()

            buffer_rows.append({
                "year": year,
                "radius_km": radius_km,
                "share_nodes": share_nodes,
                "share_attack_days": share_attack_days,
                "is_mock": False,
                "geometry": circle,
            })
            summary_rows.append((f"share_attack_days_within_{radius_km}km_{year}", share_attack_days * 100, "%"))

    summary_df = pd.DataFrame(summary_rows, columns=["metric", "value", "unit"])
    summary_df["is_mock"] = False
    buffers_gdf = gpd.GeoDataFrame(buffer_rows, geometry="geometry", crs="EPSG:32636")
    return summary_df, buffers_gdf
