# Питання 3: Ключові «хаби», «мости» та відстань до лінії фронту

**Відповідальна:** Ліда

## Постановка питання

> **Які населені пункти є ключовими «хабами» та «мостами» в мережі атак БпЛА, і наскільки далеко вони розташовані від лінії фронту?**

Потрібно розрізнити два типи структурно важливих міст:
- **«Хаби» (`PageRank`)** — населені пункти з найбільшим зваженим впливом у системі синхронних атак.
- **«Мости» (`betweenness_centrality`)** — пункти, які з’єднують різні регіональні кластери.
Також потрібно виділити найщільніше ядро (`k-core`), об’єднати його з полігонами `gn_UA_tess.geojson` та порівняти ці метрики за зонами віддаленості від фронту (`< 50 km`, `50–150 km`, `> 150 km`).

---

## Запропоноване рішення

1. **Графовий аналіз (`NetworkX`):**
   - Визначити хаби: `nx.pagerank(G, weight="weight")`.
   - Визначити мости: `nx.betweenness_centrality(G, weight="inv_weight", normalized=True)` (обов’язково через `inv_weight = 1 / weight`, бо `betweenness_centrality` інтерпретує вагу як довжину ребра!).
   - Виділити структурне ядро: `nx.k_core(G)` та `nx.core_number(G)`.
2. **Геопросторовий аналіз (`GeoPandas` / `GeoSeries` у `EPSG:32636`):**
   - Використати підготовлені колонки `distfront_ref_km` і `frontline_zone` (у 2026 — точна щоденна `median_distfront_ucm`, у 2025 — базова `2026-01-01`).
   - Приєднати тесельовані полігони з `Data/gn_UA_tess.geojson` (`uav_utils.load_tessellation`) та підрахувати сумарну площу ядра `k-core` через `.area / 1e6` (км²).
   - Виміряти попарні відстані `.distance() / 1e3` (км) між головними хабами.

> **Поточний статус:** файл `q3_analysis.py` містить **mock-реалізацію** зі збереженими інтерфейсами. Замініть mock-оцінки на реальні `nx.pagerank`, `nx.betweenness_centrality` та `nx.k_core`.

---

## Опис функцій (`q3_analysis.py`)

### 1. `identify_hubs_and_bridges(G, nodes_df, top_n=10)`

Ранжує вузли мережі як хаби та мости й визначає належність до `k-core`.

- **Вхід (`Input`):**
  - `G: nx.Graph` — зважений граф (ребра мають `weight` та `inv_weight`).
  - `nodes_df: pd.DataFrame` — таблиця вузлів із `geonameid`, `asciiname`, `ADM1_NAME`, `attack_days`, `distfront_ref_km`, `frontline_zone`.
  - `top_n: int = 10` — кількість топ-вузлів у таблицях хабів і мостів.
- **Вихід (`Output`):** кортеж `(enriched_nodes_df, top_hubs_df, top_bridges_df)`:
  - `enriched_nodes_df: pd.DataFrame` — усі активні вузли графа з доданими колонками `pagerank`, `betweenness`, `core_number`, `in_max_k_core`, `is_mock`.
  - `top_hubs_df: pd.DataFrame` — топ-`top_n` вузлів за `pagerank`.
  - `top_bridges_df: pd.DataFrame` — топ-`top_n` вузлів за `betweenness`.

### 2. `analyze_kcore_and_frontline_zones(G, enriched_nodes_df, tess_gdf)`

Агрегує метрики хабів/мостів за зонами віддаленості від фронту та обчислює площу полігонів `k-core`.

- **Вхід (`Input`):**
  - `G: nx.Graph` — зважений граф.
  - `enriched_nodes_df: pd.DataFrame` — результат `identify_hubs_and_bridges`.
  - `tess_gdf: gpd.GeoDataFrame` — тесельовані полігони з `gn_UA_tess.geojson` у `EPSG:32636`.
- **Вихід (`Output`):** кортеж `(zone_summary_df, core_tess_gdf)`:
  - `zone_summary_df: pd.DataFrame` — агрегація по `frontline_zone`: `n_nodes`, `mean_pagerank`, `mean_betweenness`, `median_distfront_km`, `n_in_max_k_core`, `is_mock`.
  - `core_tess_gdf: gpd.GeoDataFrame` (CRS `EPSG:32636`) — полігони населених пунктів `k-core` ядра з обчисленою колонкою `tess_area_km2`.
