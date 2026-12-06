"""Питання 2: топологічний центр мережі атак БпЛА vs географічний центроїд (Софія).

Графова частина (NetworkX): виділення найбільшої компоненти зв'язності (LCC),
ексцентриситет, радіус, діаметр, топологічний центр (``nx.center``), барицентр
(``nx.barycenter``), периферія (``nx.periphery``), близькість (``closeness_centrality``)
та найкоротші шляхи від барицентра до периферії.
Геопросторова частина (GeoPandas / Shapely у ``EPSG:32636``): незважений і зважений
за ``attack_days`` центроїди, ``representative_point``, відстані між центрами та
буферне охоплення (100 км, 250 км).
"""

from typing import Any

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import Point

# Проєкція в метрах (UTM 36N) для точних відстаней і буферів
CRS_METRIC = "EPSG:32636"
MAX_SHORTEST_PATH_TARGETS = 20


def _to_metric(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Переводить GeoDataFrame у ``EPSG:32636``, якщо він ще не в цій проєкції."""
    if gdf.crs is None:
        return gdf.set_crs(CRS_METRIC)
    if gdf.crs.to_epsg() != 32636:
        return gdf.to_crs(CRS_METRIC)
    return gdf.copy()


def _sort_nodes_df(df: pd.DataFrame) -> pd.DataFrame:
    """Детерміновано сортує вузли за кількістю днів атак і closeness."""
    sort_cols: list[str] = []
    ascending: list[bool] = []
    if "attack_days" in df.columns:
        sort_cols.append("attack_days")
        ascending.append(False)
    if "closeness" in df.columns:
        sort_cols.append("closeness")
        ascending.append(False)
    sort_cols.append("geonameid")
    ascending.append(True)
    return df.sort_values(sort_cols, ascending=ascending, na_position="last")


def _row_to_node_dict(row: pd.Series) -> dict[str, Any]:
    """Перетворює рядок GeoDataFrame на словник атрибутів вузла з нативними типами Python."""
    gid = int(row["geonameid"])
    asciiname = (
        str(row["asciiname"])
        if "asciiname" in row and pd.notna(row["asciiname"])
        else str(gid)
    )
    adm1 = (
        str(row["ADM1_NAME"])
        if "ADM1_NAME" in row and pd.notna(row["ADM1_NAME"])
        else ""
    )
    info: dict[str, Any] = {
        "geonameid": gid,
        "asciiname": asciiname,
        "ADM1_NAME": adm1,
        "geometry": row.geometry,
    }
    if "attack_days" in row and pd.notna(row["attack_days"]):
        info["attack_days"] = int(row["attack_days"])
    if "closeness" in row and pd.notna(row["closeness"]):
        info["closeness"] = round(float(row["closeness"]), 4)
    if "eccentricity" in row and pd.notna(row["eccentricity"]):
        info["eccentricity"] = int(row["eccentricity"])
    if "latitude" in row and pd.notna(row["latitude"]):
        info["latitude"] = float(row["latitude"])
    if "longitude" in row and pd.notna(row["longitude"]):
        info["longitude"] = float(row["longitude"])
    return info


def find_topological_and_geo_centers(
    G: nx.Graph,
    nodes_gdf: gpd.GeoDataFrame,
    year: int,
) -> dict[str, Any]:
    """Обчислює топологічні центри (на LCC) та географічні центроїди для одного року.

    Args:
        G: Зважений неорієнтований граф синхронних атак ``nx.Graph`` за один рік/вікно.
        nodes_gdf: ``gpd.GeoDataFrame`` геометрій населених пунктів (у ``EPSG:32636`` або
            будь-якій валідній CRS) із колонками ``geonameid``, ``asciiname``,
            ``ADM1_NAME`` та ``attack_days``.
        year: Календарний рік дослідження (наприклад, ``2025`` або ``2026``).

    Returns:
        Словник із результатами топологічного та просторового аналізу:
        - ``'year'`` (int): Рік.
        - ``'n_nodes'`` (int): Кількість вузлів у графі ``G``.
        - ``'n_edges'`` (int): Кількість ребер у графі ``G``.
        - ``'lcc_size'`` (int): Кількість вузлів у найбільшій компоненті зв'язності (LCC).
        - ``'radius'`` (int): Радіус графа на LCC.
        - ``'diameter'`` (int): Діаметр графа на LCC.
        - ``'center_nodes'`` (list[dict]): Вузли з ``nx.center(G_lcc)``.
        - ``'barycenter_nodes'`` (list[dict]): Вузли з ``nx.barycenter(G_lcc)``.
        - ``'periphery_nodes'`` (list[dict]): Вузли з ``nx.periphery(G_lcc)``.
        - ``'shortest_paths'`` (dict[int, list[dict]]): Найкоротші шляхи від головного
          барицентра до перших 20 периферійних вузлів у форматі списків словників вузлів.
        - ``'geo_centroid'`` (shapely.Point): Незважений центроїд у ``EPSG:32636``.
        - ``'geo_representative_point'`` (shapely.Point): Репрезентативна точка в ``EPSG:32636``.
        - ``'weighted_geo_centroid'`` (shapely.Point): Зважений за ``attack_days`` центроїд.
        - ``'center_to_centroid_km'`` (float): Відстань (км) від головного центра до ``geo_centroid``.
        - ``'barycenter_to_centroid_km'`` (float): Відстань (км) від барицентра до ``geo_centroid``.
        - ``'nodes_enriched_gdf'`` (gpd.GeoDataFrame): Активні вузли з метриками центральності.
        - ``'is_mock'`` (bool): Прапорець mock-даних (``False``).
    """
    utm = _to_metric(nodes_gdf)
    active = utm[utm["geonameid"].isin(G.nodes())].copy()

    if active.empty or G.number_of_nodes() == 0:
        raise ValueError(f"No active nodes found in GeoDataFrame for year={year}.")

    # Топологічні метрики відстаней коректні лише на зв'язному підграфі (LCC).
    lcc_nodes = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(lcc_nodes).copy()

    if G_lcc.number_of_nodes() > 1 and G_lcc.number_of_edges() > 0:
        ecc = nx.eccentricity(G_lcc)
        center_ids = set(nx.center(G_lcc, e=ecc))
        bary_ids = set(nx.barycenter(G_lcc))
        periph_ids = set(nx.periphery(G_lcc, e=ecc))
        closeness_map = nx.closeness_centrality(G_lcc)
        radius = int(nx.radius(G_lcc, e=ecc))
        diameter = int(nx.diameter(G_lcc, e=ecc))
    else:
        only_node = next(iter(lcc_nodes))
        ecc = {only_node: 0}
        center_ids = {only_node}
        bary_ids = {only_node}
        periph_ids = {only_node}
        closeness_map = {only_node: 0.0}
        radius = 0
        diameter = 0

    active["is_center"] = active["geonameid"].isin(center_ids)
    active["is_barycenter"] = active["geonameid"].isin(bary_ids)
    active["is_periphery"] = active["geonameid"].isin(periph_ids)
    active["closeness"] = active["geonameid"].map(closeness_map).astype(float)
    active["eccentricity"] = active["geonameid"].map(ecc).astype("Int64")
    active = _sort_nodes_df(active).reset_index(drop=True)

    node_lookup: dict[int, dict[str, Any]] = {
        int(row["geonameid"]): _row_to_node_dict(row)
        for _, row in active.iterrows()
    }
    center_nodes = [
        node_lookup[int(gid)] for gid in active.loc[active["is_center"], "geonameid"]
    ]
    barycenter_nodes = [
        node_lookup[int(gid)] for gid in active.loc[active["is_barycenter"], "geonameid"]
    ]
    periphery_nodes = [
        node_lookup[int(gid)] for gid in active.loc[active["is_periphery"], "geonameid"]
    ]

    # Географічні центри в метровій проєкції EPSG:32636
    all_points = active.geometry.union_all()
    geo_centroid: Point = all_points.centroid
    geo_representative_point: Point = all_points.representative_point()

    if "attack_days" in active.columns:
        weights = active["attack_days"].astype(float).clip(lower=0.0)
    else:
        weights = pd.Series(1.0, index=active.index)
    weight_sum = float(weights.sum())
    if weight_sum > 0:
        w_x = float((active.geometry.x * weights).sum() / weight_sum)
        w_y = float((active.geometry.y * weights).sum() / weight_sum)
        weighted_centroid = Point(w_x, w_y)
    else:
        weighted_centroid = geo_centroid

    center_to_centroid_km = (
        round(float(center_nodes[0]["geometry"].distance(geo_centroid) / 1e3), 2)
        if center_nodes
        else float("nan")
    )
    barycenter_to_centroid_km = (
        round(float(barycenter_nodes[0]["geometry"].distance(geo_centroid) / 1e3), 2)
        if barycenter_nodes
        else float("nan")
    )

    shortest_paths: dict[int, list[dict[str, Any]]] = {}
    if barycenter_nodes:
        bary_id = barycenter_nodes[0]["geonameid"]
        if bary_id in G_lcc:
            for periph in periphery_nodes[:MAX_SHORTEST_PATH_TARGETS]:
                periph_id = periph["geonameid"]
                if periph_id not in G_lcc or periph_id == bary_id:
                    continue
                path_ids = nx.shortest_path(G_lcc, bary_id, periph_id)
                path_dicts = [
                    node_lookup[int(nid)]
                    for nid in path_ids
                    if int(nid) in node_lookup
                ]
                if len(path_dicts) >= 2:
                    shortest_paths[periph_id] = path_dicts

    return {
        "year": int(year),
        "n_nodes": int(G.number_of_nodes()),
        "n_edges": int(G.number_of_edges()),
        "lcc_size": int(len(lcc_nodes)),
        "radius": radius,
        "diameter": diameter,
        "center_nodes": center_nodes,
        "barycenter_nodes": barycenter_nodes,
        "periphery_nodes": periphery_nodes,
        "shortest_paths": shortest_paths,
        "geo_centroid": geo_centroid,
        "geo_representative_point": geo_representative_point,
        "weighted_geo_centroid": weighted_centroid,
        "center_to_centroid_km": center_to_centroid_km,
        "barycenter_to_centroid_km": barycenter_to_centroid_km,
        "nodes_enriched_gdf": active,
        "is_mock": False,
    }


def analyze_center_shift_and_buffers(
    center_2025: dict[str, Any],
    center_2026: dict[str, Any],
    nodes_2025_gdf: gpd.GeoDataFrame,
    nodes_2026_gdf: gpd.GeoDataFrame,
    radii_km: tuple[int, ...] = (100, 250),
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Оцінює зсув центрів між 2025 і 2026 рр. та частку атак у буферних кільцях.

    Args:
        center_2025: Результат :func:`find_topological_and_geo_centers` за 2025 рік.
        center_2026: Результат :func:`find_topological_and_geo_centers` за 2026 рік.
        nodes_2025_gdf: ``gpd.GeoDataFrame`` населених пунктів 2025 року.
        nodes_2026_gdf: ``gpd.GeoDataFrame`` населених пунктів 2026 року.
        radii_km: Радіуси концентричних буферних зон (у км) навколо барицентра.

    Returns:
        Кортеж ``(summary_df, buffers_gdf)``:
        - ``summary_df``: ``pd.DataFrame`` із колонками ``['metric', 'value', 'unit', 'is_mock']``.
        - ``buffers_gdf``: ``gpd.GeoDataFrame`` (CRS ``EPSG:32636``) із колонками
          ``['year', 'radius_km', 'n_nodes', 'attack_days', 'share_nodes',
          'share_attack_days', 'is_mock', 'geometry']``.
    """
    if not center_2025.get("barycenter_nodes") or not center_2026.get("barycenter_nodes"):
        raise ValueError("Both center_2025 and center_2026 must contain at least one barycenter node.")

    bary_25: Point = center_2025["barycenter_nodes"][0]["geometry"]
    bary_26: Point = center_2026["barycenter_nodes"][0]["geometry"]
    ctr_25: Point = center_2025["center_nodes"][0]["geometry"]
    ctr_26: Point = center_2026["center_nodes"][0]["geometry"]
    geo_25: Point = center_2025["geo_centroid"]
    geo_26: Point = center_2026["geo_centroid"]
    wgeo_25: Point = center_2025["weighted_geo_centroid"]
    wgeo_26: Point = center_2026["weighted_geo_centroid"]

    summary_rows: list[dict[str, Any]] = [
        {
            "metric": "barycenter_shift_2025_to_2026",
            "value": round(float(bary_25.distance(bary_26) / 1e3), 2),
            "unit": "km",
            "is_mock": False,
        },
        {
            "metric": "center_shift_2025_to_2026",
            "value": round(float(ctr_25.distance(ctr_26) / 1e3), 2),
            "unit": "km",
            "is_mock": False,
        },
        {
            "metric": "geo_centroid_shift_2025_to_2026",
            "value": round(float(geo_25.distance(geo_26) / 1e3), 2),
            "unit": "km",
            "is_mock": False,
        },
        {
            "metric": "weighted_centroid_shift_2025_to_2026",
            "value": round(float(wgeo_25.distance(wgeo_26) / 1e3), 2),
            "unit": "km",
            "is_mock": False,
        },
        {
            "metric": "topo_vs_geo_distance_2025",
            "value": center_2025["barycenter_to_centroid_km"],
            "unit": "km",
            "is_mock": False,
        },
        {
            "metric": "topo_vs_geo_distance_2026",
            "value": center_2026["barycenter_to_centroid_km"],
            "unit": "km",
            "is_mock": False,
        },
    ]

    buffer_rows: list[dict[str, Any]] = []
    for yr, center_info, raw_gdf in [
        (2025, center_2025, nodes_2025_gdf),
        (2026, center_2026, nodes_2026_gdf),
    ]:
        gdf = _to_metric(raw_gdf)
        bary_pt: Point = center_info["barycenter_nodes"][0]["geometry"]
        total_nodes = len(gdf)
        total_attacks = float(gdf["attack_days"].sum()) if "attack_days" in gdf.columns else 0.0

        for r_km in radii_km:
            ring = bary_pt.buffer(r_km * 1_000)
            inside = gdf[gdf.geometry.within(ring)]
            n_inside = int(len(inside))
            inside_attacks = int(inside["attack_days"].sum()) if "attack_days" in inside.columns else 0
            share_nodes = round(float(n_inside / total_nodes), 4) if total_nodes > 0 else 0.0
            share_attacks = round(float(inside_attacks / total_attacks), 4) if total_attacks > 0 else 0.0

            buffer_rows.append(
                {
                    "year": yr,
                    "radius_km": int(r_km),
                    "n_nodes": n_inside,
                    "attack_days": inside_attacks,
                    "share_nodes": share_nodes,
                    "share_attack_days": share_attacks,
                    "is_mock": False,
                    "geometry": ring,
                }
            )
            summary_rows.append(
                {
                    "metric": f"share_attack_days_within_{r_km}km_{yr}",
                    "value": round(share_attacks * 100, 2),
                    "unit": "%",
                    "is_mock": False,
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    buffers_gdf = gpd.GeoDataFrame(buffer_rows, geometry="geometry", crs=CRS_METRIC)
    return summary_df, buffers_gdf
