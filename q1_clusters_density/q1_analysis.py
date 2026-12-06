"""Питання 1: динаміка географії та зв'язності атак БпЛА, 2025 vs 2026 (Кароліна).

Графова частина (NetworkX): спільноти Лувена, модулярність, щільність графа
та зважена локальна згрупованість.
Геопросторова частина (GeoPandas): для кожної спільноти будуємо полігон
``concave_hull`` (і для порівняння ``convex_hull``), рахуємо площу в км²,
а потім порівнюємо загальні території 2025 та 2026 років через
``union_all`` / ``intersection`` / ``difference`` / ``symmetric_difference``.
"""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import pandas as pd
from shapely.geometry import MultiPoint, Polygon
from shapely.geometry.base import BaseGeometry

# Проєкція в метрах (UTM 36N): у градусах площу рахувати не можна
CRS_METRIC = "EPSG:32636"

# Радіус "кружечка" навколо міст для маленьких кластерів (< 3 точок),
# де опуклу/увігнуту оболонку побудувати неможливо
SMALL_CLUSTER_BUFFER_M = 10_000

CLUSTER_COLUMNS = [
    "community_id",
    "n_nodes",
    "total_attack_days",
    "density",
    "main_regions",
    "hull_type",
    "area_km2",
    "convex_area_km2",
    "is_mock",
    "geometry",
]


def _to_metric(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Переводить GeoDataFrame у EPSG:32636, якщо він ще не в цій проєкції."""
    if gdf.crs is None or gdf.crs.to_epsg() != 32636:
        return gdf.to_crs(CRS_METRIC)
    return gdf


def _km2(geom: BaseGeometry) -> float:
    """Площа геометрії (м² у EPSG:32636) → км², округлена до 2 знаків."""
    return round(float(geom.area) / 1e6, 2)


def _cluster_polygons(points: gpd.GeoSeries, hull_ratio: float) -> tuple[BaseGeometry, BaseGeometry, str]:
    """Будує увігнуту та опуклу оболонки для точок одного кластера.

    Returns:
        ``(concave_geom, convex_geom, hull_type)``. Якщо точок < 3 або вони
        лежать на одній лінії (оболонка не є полігоном), обидві геометрії —
        буфер радіусом ``SMALL_CLUSTER_BUFFER_M`` навколо точок,
        а ``hull_type == "buffer"``.
    """
    multipoint = MultiPoint(list(points))
    if len(points) >= 3:
        hull_series = gpd.GeoSeries([multipoint], crs=points.crs)
        concave = hull_series.concave_hull(ratio=hull_ratio).iloc[0]
        convex = hull_series.convex_hull.iloc[0]
        if isinstance(concave, Polygon) and isinstance(convex, Polygon) and concave.area > 0:
            return concave, convex, "concave"

    buffered = points.buffer(SMALL_CLUSTER_BUFFER_M).union_all()
    return buffered, buffered, "buffer"


def _main_regions(grp: pd.DataFrame, top: int = 3) -> str:
    """Найчастіші області (ADM1_NAME) у кластері, через кому."""
    if "ADM1_NAME" not in grp.columns:
        return ""
    return ", ".join(grp["ADM1_NAME"].dropna().value_counts().head(top).index.astype(str))


def detect_attack_clusters(
    G: nx.Graph,
    nodes_gdf: gpd.GeoDataFrame,
    hull_ratio: float = 0.3,
    seed: int = 42,
) -> tuple[gpd.GeoDataFrame, dict[str, float | int]]:
    """Знаходить кластери синхронних атак (Лувен) і будує для них полігони.

    Args:
        G: зважений неорієнтований граф синхронних атак за один рік/вікно
            (на ребрах є ``weight`` — кількість спільних днів атак).
        nodes_gdf: точки населених пунктів (бажано в ``EPSG:32636``) з колонками
            ``geonameid`` та ``attack_days`` (і за наявності ``ADM1_NAME``).
        hull_ratio: параметр увігнутості для ``GeoSeries.concave_hull`` у ``[0, 1]``
            (менше — щільніше облягає точки, 1 — те саме, що convex hull).
        seed: зерно для відтворюваного ``louvain_communities``.

    Returns:
        ``(clusters_gdf, graph_stats)``:
        - ``clusters_gdf`` (CRS ``EPSG:32636``): по рядку на спільноту з колонками
          ``community_id``, ``n_nodes``, ``total_attack_days``, ``density``
          (щільність підграфа кластера), ``main_regions``, ``hull_type``,
          ``area_km2`` (concave hull), ``convex_area_km2``, ``is_mock``, ``geometry``.
          ``community_id = 0`` — найбільший кластер.
        - ``graph_stats``: ``n_nodes``, ``n_edges``, ``density``, ``avg_clustering``,
          ``modularity``, ``n_communities``, ``total_cluster_area_km2``
          (площа об'єднання полігонів, без подвійного рахунку перекриттів), ``is_mock``.
    """
    utm_gdf = _to_metric(nodes_gdf)
    active = utm_gdf[utm_gdf["geonameid"].isin(G.nodes())].copy()

    # Порожній граф — порожній результат з правильними колонками
    if active.empty or G.number_of_nodes() == 0:
        empty_gdf = gpd.GeoDataFrame(columns=CLUSTER_COLUMNS, geometry="geometry", crs=CRS_METRIC)
        return empty_gdf, {
            "n_nodes": int(G.number_of_nodes()),
            "n_edges": int(G.number_of_edges()),
            "density": 0.0,
            "avg_clustering": 0.0,
            "modularity": 0.0,
            "n_communities": 0,
            "total_cluster_area_km2": 0.0,
            "is_mock": False,
        }

    # 1. Спільноти Лувена: групи міст, які найчастіше атакують в одні дні.
    #    Сортуємо від найбільшої, щоб community_id був стабільним і зрозумілим.
    communities = nx.community.louvain_communities(G, weight="weight", seed=seed)
    communities = sorted(communities, key=lambda c: (-len(c), min(c)))

    # 2. Глобальні метрики зв'язності
    modularity = nx.community.modularity(G, communities, weight="weight")
    density = nx.density(G)
    avg_clustering = nx.average_clustering(G, weight="weight")

    node_to_comm = {node: cid for cid, comm in enumerate(communities) for node in comm}
    active["community_id"] = active["geonameid"].map(node_to_comm).astype(int)

    # 3. Полігон для кожної спільноти
    rows = []
    for cid, grp in active.groupby("community_id"):
        concave, convex, hull_type = _cluster_polygons(grp.geometry, hull_ratio)
        attack_days = int(grp["attack_days"].sum()) if "attack_days" in grp.columns else 0
        rows.append(
            {
                "community_id": int(cid),
                "n_nodes": int(len(grp)),
                "total_attack_days": attack_days,
                "density": round(float(nx.density(G.subgraph(communities[cid]))), 4),
                "main_regions": _main_regions(grp),
                "hull_type": hull_type,
                "area_km2": _km2(concave),
                "convex_area_km2": _km2(convex),
                "is_mock": False,
                "geometry": concave,
            }
        )
    clusters_gdf = gpd.GeoDataFrame(rows, columns=CLUSTER_COLUMNS, geometry="geometry", crs=CRS_METRIC)

    # Оболонки різних кластерів можуть перекриватися, тому загальну площу
    # рахуємо через об'єднання, а не через .sum()
    total_area = _km2(clusters_gdf.geometry.union_all())

    stats: dict[str, float | int] = {
        "n_nodes": int(G.number_of_nodes()),
        "n_edges": int(G.number_of_edges()),
        "density": round(float(density), 4),
        "avg_clustering": round(float(avg_clustering), 4),
        "modularity": round(float(modularity), 4),
        "n_communities": int(len(communities)),
        "total_cluster_area_km2": total_area,
        "is_mock": False,
    }
    return clusters_gdf, stats


def compare_cluster_territories(
    clusters_2025: gpd.GeoDataFrame,
    clusters_2026: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Порівнює території кластерів 2025 та 2026 років операціями над множинами.

    Args:
        clusters_2025: полігони кластерів 2025 року (результат :func:`detect_attack_clusters`).
        clusters_2026: полігони кластерів 2026 року (результат :func:`detect_attack_clusters`).

    Returns:
        ``(territory_diff_gdf, comparison_df)``:
        - ``territory_diff_gdf`` (CRS ``EPSG:32636``): рядки
          ``persistent_intersection`` (2025 ∩ 2026), ``changed_symmetric_diff``
          (2025 △ 2026), ``new_in_2026`` (2026 \\ 2025), ``lost_since_2025``
          (2025 \\ 2026); колонки ``zone_type``, ``area_km2``, ``is_mock``, ``geometry``.
        - ``comparison_df``: площі у км² (``metric``, ``value_km2``, ``is_mock``).
    """
    # Зливаємо всі кластери року в один "відбиток" (перекриття рахуються один раз)
    fp_25 = _to_metric(clusters_2025).geometry.union_all()
    fp_26 = _to_metric(clusters_2026).geometry.union_all()

    zones = {
        "persistent_intersection": fp_25.intersection(fp_26),
        "changed_symmetric_diff": fp_25.symmetric_difference(fp_26),
        "new_in_2026": fp_26.difference(fp_25),
        "lost_since_2025": fp_25.difference(fp_26),
    }
    territory_diff_gdf = gpd.GeoDataFrame(
        [
            {"zone_type": name, "area_km2": _km2(geom), "is_mock": False, "geometry": geom}
            for name, geom in zones.items()
        ],
        geometry="geometry",
        crs=CRS_METRIC,
    )

    area = dict(zip(territory_diff_gdf["zone_type"], territory_diff_gdf["area_km2"]))
    metrics = [
        ("footprint_2025_km2", _km2(fp_25)),
        ("footprint_2026_km2", _km2(fp_26)),
        ("persistent_intersection_km2", area["persistent_intersection"]),
        ("symmetric_difference_km2", area["changed_symmetric_diff"]),
        ("new_in_2026_km2", area["new_in_2026"]),
        ("lost_since_2025_km2", area["lost_since_2025"]),
    ]
    comparison_df = pd.DataFrame(
        [{"metric": m, "value_km2": v, "is_mock": False} for m, v in metrics]
    )
    return territory_diff_gdf, comparison_df
