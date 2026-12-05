# Питання 2: Топологічний центр мережі атак БпЛА (2025 vs 2026)

**Відповідальна:** Софія

## Постановка питання

> **Де розташований топологічний центр мережі атак БпЛА у 2025 та 2026 роках, як він зміщувався та наскільки відрізняється від географічного центру?**

Потрібно визначити, які населені пункти є топологічним ядром графа синхронних атак (`center`, `barycenter`, `closeness_centrality`), виміряти географічну відстань між топологічним і геометричним центрами та оцінити просторовий зсув і «радіус охоплення» навколо центру у 2025 vs 2026 рр.

---

## Запропоноване рішення

1. **Графовий аналіз (`NetworkX`):**
   - Виділити найбільшу компоненту зв’язності: `G_lcc = G.subgraph(max(nx.connected_components(G), key=len))`.
   - Розрахувати `nx.eccentricity(G_lcc)`, `nx.center(G_lcc)`, `nx.barycenter(G_lcc)` та `nx.closeness_centrality(G_lcc)` (зробити чіткий вибір: незважений граф або `weight="inv_weight"`).
   - Оцінити розмах мережі: `nx.radius(G_lcc)`, `nx.diameter(G_lcc)`, `nx.periphery(G_lcc)`.
2. **Геопросторовий аналіз (`GeoPandas` / `GeoSeries` у `EPSG:32636`):**
   - Знайти простий географічний центроїд (`.centroid` та `.representative_point()`) та зважений за `attack_days` центр атак.
   - Виміряти відстані (`.distance() / 1e3`, км) між топологічним і географічним центрами та їхній зсув між 2025 і 2026 роками.
   - Побудувати буферні кільця `.buffer(100_000)` і `.buffer(250_000)` та порахувати частку атакованих пунктів і днів атак у кожному радіусі.

> **Поточний статус:** файл `q2_analysis.py` містить **mock-реалізацію** зі збереженими інтерфейсами. Замініть mock-логіку на реальні обчислення `NetworkX` (`eccentricity`, `center`, `barycenter`, `closeness_centrality`, `periphery`).

---

## Опис функцій (`q2_analysis.py`)

### 1. `find_topological_and_geo_centers(G, nodes_gdf, year)`

Обчислює топологічні й географічні центри для графа одного року.

- **Вхід (`Input`):**
  - `G: nx.Graph` — зважений граф синхронних атак.
  - `nodes_gdf: gpd.GeoDataFrame` — точкова геометрія населених пунктів у `EPSG:32636` (`geonameid`, `asciiname`, `ADM1_NAME`, `attack_days`).
  - `year: int` — рік дослідження (`2025` або `2026`).
- **Вихід (`Output`):** словник `dict[str, Any]` із ключами:
  - `year` (`int`), `lcc_size` (`int`), `radius` (`int`), `diameter` (`int`);
  - `center_nodes`, `barycenter_nodes`, `periphery_nodes` (`list[dict]` із полями `geonameid`, `asciiname`, `ADM1_NAME`, `geometry`);
  - `geo_centroid`, `weighted_geo_centroid` (`shapely.Point` у `EPSG:32636`);
  - `center_to_centroid_km`, `barycenter_to_centroid_km` (`float`);
  - `nodes_enriched_gdf` (`gpd.GeoDataFrame` з колонками `is_center`, `is_barycenter`, `is_periphery`, `closeness`, `eccentricity`);
  - `is_mock` (`bool`).

### 2. `analyze_center_shift_and_buffers(center_2025, center_2026, nodes_2025_gdf, nodes_2026_gdf, radii_km=(100, 250))`

Розраховує зсув центрів між 2025 і 2026 роками та частку атак у заданих радіусах.

- **Вхід (`Input`):**
  - `center_2025`, `center_2026: dict[str, Any]` — результати `find_topological_and_geo_centers`.
  - `nodes_2025_gdf`, `nodes_2026_gdf: gpd.GeoDataFrame` — точкові GeoDataFrame у `EPSG:32636`.
  - `radii_km: tuple[int, ...] = (100, 250)` — радіуси буферних зон у кілометрах.
- **Вихід (`Output`):** кортеж `(summary_df, buffers_gdf)`:
  - `summary_df: pd.DataFrame` — зведена таблиця відстаней і відсотків (`metric`, `value`, `unit`, `is_mock`).
  - `buffers_gdf: gpd.GeoDataFrame` (CRS `EPSG:32636`) — полігони буферних кіл із колонками `year`, `radius_km`, `share_nodes`, `share_attack_days`, `is_mock`, `geometry`.
