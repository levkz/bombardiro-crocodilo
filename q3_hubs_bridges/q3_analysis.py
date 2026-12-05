"""Питання 3: хаби, мости та відстань до лінії фронту (Ліда).

Хаби — PageRank, мости — betweenness centrality (з inv_weight),
структурне ядро — k-core. Потім порівнюємо метрики за зонами фронту
та рахуємо площу ядра за полігонами з gn_UA_tess.geojson.
"""

from __future__ import annotations

import geopandas as gpd
import networkx as nx
import pandas as pd

from uav_utils import nodes_to_geodataframe

# Проєкція в метрах (UTM 36N), щоб площа і відстані рахувались правильно
CRS_METRIC = "EPSG:32636"


def identify_hubs_and_bridges(
    G: nx.Graph,
    nodes_df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Знаходить хаби (PageRank), мости (betweenness) та ядро графа (k-core).

    Args:
        G: зважений граф синхронних атак (на ребрах є ``weight`` та ``inv_weight``).
        nodes_df: таблиця населених пунктів (``geonameid``, ``asciiname``,
            ``ADM1_NAME``, ``attack_days``, ``distfront_ref_km``, ``frontline_zone``).
        top_n: скільки найважливіших міст показати в таблицях хабів і мостів.

    Returns:
        ``(enriched_nodes_df, top_hubs_df, top_bridges_df)``:
        - ``enriched_nodes_df``: усі міста з графа + колонки ``pagerank``,
          ``betweenness``, ``core_number``, ``in_max_k_core``, ``is_mock``;
        - ``top_hubs_df``: топ-``top_n`` міст за ``pagerank``;
        - ``top_bridges_df``: топ-``top_n`` міст за ``betweenness``.
    """
    # Беремо лише ті міста, які є в графі
    active = nodes_df[nodes_df["geonameid"].isin(G.nodes())].copy()

    # Якщо граф порожній — повертаємо порожні таблиці з потрібними колонками
    if active.empty:
        active["pagerank"] = pd.Series(dtype=float)
        active["betweenness"] = pd.Series(dtype=float)
        active["core_number"] = pd.Series(dtype=int)
        active["in_max_k_core"] = pd.Series(dtype=bool)
        active["is_mock"] = pd.Series(dtype=bool)
        return active, active.copy(), active.copy()

    # 1. ХАБИ: PageRank. Тут weight = сила зв'язку (більше спільних днів — важливіше).
    pagerank = nx.pagerank(G, weight="weight")

    # 2. МОСТИ: betweenness. Алгоритм шукає найкоротші шляхи і вважає вагу "довжиною",
    #    тому даємо inv_weight = 1 / weight: сильний зв'язок = коротка дорога.
    betweenness = nx.betweenness_centrality(G, weight="inv_weight", normalized=True)

    # 3. ЯДРО: core_number — для кожного міста номер "шару цибулини" (k),
    #    а nx.k_core(G) без k повертає найглибше (максимальне) ядро.
    core_numbers = nx.core_number(G)
    max_core_graph = nx.k_core(G)
    max_core_nodes = list(max_core_graph.nodes())

    # Додаємо результати як нові колонки (словник geonameid -> значення)
    active["pagerank"] = active["geonameid"].map(pagerank)
    active["betweenness"] = active["geonameid"].map(betweenness)
    active["core_number"] = active["geonameid"].map(core_numbers)
    active["in_max_k_core"] = active["geonameid"].isin(max_core_nodes)
    active["is_mock"] = False

    # Сортуємо від найважливішого і беремо перші top_n рядків
    top_hubs = active.sort_values("pagerank", ascending=False).head(top_n)
    top_bridges = active.sort_values("betweenness", ascending=False).head(top_n)

    active = active.reset_index(drop=True)
    top_hubs = top_hubs.reset_index(drop=True)
    top_bridges = top_bridges.reset_index(drop=True)
    return active, top_hubs, top_bridges


def analyze_kcore_and_frontline_zones(
    G: nx.Graph,
    enriched_nodes_df: pd.DataFrame,
    tess_gdf: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Порівнює метрики за зонами фронту та рахує площу k-core ядра.

    Args:
        G: зважений граф синхронних атак.
        enriched_nodes_df: результат :func:`identify_hubs_and_bridges`.
        tess_gdf: полігони населених пунктів з ``gn_UA_tess.geojson``
            (колонка ``geonameid``).

    Returns:
        ``(zone_summary_df, core_tess_gdf)``:
        - ``zone_summary_df``: по одному рядку на зону фронту з колонками
          ``n_nodes``, ``mean_pagerank``, ``mean_betweenness``,
          ``median_distfront_km``, ``n_in_max_k_core``, ``is_mock``;
        - ``core_tess_gdf``: полігони міст із максимального k-core
          (у ``EPSG:32636``) з площею ``tess_area_km2``.
    """
    # 1. Зведення по зонах: < 50 km, 50–150 km, > 150 km
    zone_summary_df = enriched_nodes_df.groupby("frontline_zone", as_index=False).agg(
        n_nodes=("geonameid", "count"),
        mean_pagerank=("pagerank", "mean"),
        mean_betweenness=("betweenness", "mean"),
        median_distfront_km=("distfront_ref_km", "median"),
        n_in_max_k_core=("in_max_k_core", "sum"),
    )
    zone_summary_df["is_mock"] = False
    # Від найближчої до фронту зони до найвіддаленішої
    zone_summary_df = zone_summary_df.sort_values("median_distfront_km").reset_index(drop=True)

    # 2. Міста максимального k-core ядра
    core_ids = list(nx.k_core(G).nodes())
    core_nodes = enriched_nodes_df[enriched_nodes_df["geonameid"].isin(core_ids)]
    core_columns = [
        "geonameid",
        "attack_days",
        "pagerank",
        "betweenness",
        "core_number",
        "distfront_ref_km",
        "frontline_zone",
    ]

    # 3. Переводимо полігони в метри і приєднуємо до них міста ядра
    #    (how="inner" — залишаються лише полігони міст з ядра)
    utm_tess = tess_gdf.to_crs(CRS_METRIC)
    core_tess_gdf = utm_tess.merge(core_nodes[core_columns], on="geonameid", how="inner")

    # 4. Площа: .area дає м², ділимо на 1 000 000, щоб отримати км²
    core_tess_gdf["tess_area_km2"] = (core_tess_gdf.geometry.area / 1e6).round(3)
    core_tess_gdf["is_mock"] = False
    return zone_summary_df, core_tess_gdf


def hub_distances_km(top_hubs_df: pd.DataFrame, n_hubs: int = 5) -> pd.DataFrame:
    """Рахує відстані (км) між кожною парою головних хабів.

    Args:
        top_hubs_df: таблиця хабів (``top_hubs_df`` з :func:`identify_hubs_and_bridges`),
            має колонки ``asciiname``, ``latitude``, ``longitude``.
        n_hubs: скільки перших хабів брати.

    Returns:
        Таблиця з колонками ``hub_1``, ``hub_2``, ``distance_km``.
    """
    # Точки міст у метровій проєкції
    hubs = nodes_to_geodataframe(top_hubs_df.head(n_hubs), crs=CRS_METRIC).reset_index(drop=True)

    rows = []
    # Перебираємо всі пари (i, j), де j > i, щоб не рахувати пару двічі
    for i in range(len(hubs)):
        for j in range(i + 1, len(hubs)):
            point_1 = hubs.geometry[i]
            point_2 = hubs.geometry[j]
            distance_km = point_1.distance(point_2) / 1e3  # метри -> кілометри
            rows.append(
                {
                    "hub_1": hubs["asciiname"][i],
                    "hub_2": hubs["asciiname"][j],
                    "distance_km": round(distance_km, 1),
                }
            )
    return pd.DataFrame(rows, columns=["hub_1", "hub_2", "distance_km"])
