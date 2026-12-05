# Питання 1: Динаміка географії та зв’язності атак БпЛА (2025 vs 2026)

**Відповідальна:** Кароліна

## Постановка питання

> **Як змінювалась географія та зв’язність атак дронами між 2025 і 2026 роками (порівняння територіальних кластерів та щільності графа)?**

Потрібно перевірити, чи стали атаки БпЛА більш концентрованими та синхронізованими у 2026 році порівняно з аналогічним календарним вікном 2025 року (`01.01–04.12`), як змінилася модулярність мережі та які регіони утворили сталі або нові територіальні кластери.

---

## Запропоноване рішення

1. **Графовий аналіз (`NetworkX`):**
   - Виявити спільноти населених пунктів методом Лувена: `nx.community.louvain_communities(G, weight="weight", seed=42)`.
   - Оцінити чіткість кластеризації: `nx.community.modularity(G, communities, weight="weight")`.
   - Порівняти глобальну та локальну зв’язність мережі: `nx.density(G)` та `nx.average_clustering(G, weight="weight")`.
2. **Геопросторовий аналіз (`GeoPandas` / `GeoSeries` у метричній проєкції `EPSG:32636`):**
   - Для кожної спільноти побудувати полігон `GeoSeries.concave_hull(ratio=hull_ratio)` (для кластерів із `>= 3` точками) та порівняти з `.convex_hull` і `.area / 1e6` (км²).
   - За бажанням — додатково розрахувати площі через полігони `Data/gn_UA_tess.geojson` (`uav_utils.load_tessellation`).
   - Порівняти загальні території 2025 та 2026 років за допомогою `.union_all()`, `.intersection()`, `.symmetric_difference()` та `.difference()`.

> **Поточний статус:** файл `q1_analysis.py` містить **mock-реалізацію** зі збереженими сигнатурами функцій, щоб `main.ipynb` працював одразу. Замініть тіла функцій на реальні розрахунки.

---

## Опис функцій (`q1_analysis.py`)

### 1. `detect_attack_clusters(G, nodes_gdf, hull_ratio=0.3, seed=42)`

Виявляє кластери синхронних атак у графі та будує для них геополігони.

- **Вхід (`Input`):**
  - `G: nx.Graph` — зважений неорієнтований граф для одного року/вікна (ребра містять атрибут `weight`).
  - `nodes_gdf: gpd.GeoDataFrame` — точкова геометрія вузлів у `EPSG:32636` із колонками `geonameid` та `attack_days`.
  - `hull_ratio: float = 0.3` — параметр увігнутості для `GeoSeries.concave_hull`.
  - `seed: int = 42` — фіксація випадковості для `louvain_communities`.
- **Вихід (`Output`):** кортеж `(clusters_gdf, graph_stats)`:
  - `clusters_gdf: gpd.GeoDataFrame` (CRS `EPSG:32636`) — полігони кластерів із колонками: `community_id`, `n_nodes`, `total_attack_days`, `area_km2`, `convex_area_km2`, `is_mock`, `geometry`.
  - `graph_stats: dict[str, float | int]` — глобальні метрики графа: `n_nodes`, `n_edges`, `density`, `avg_clustering`, `modularity`, `n_communities`, `total_cluster_area_km2`, `is_mock`.

### 2. `compare_cluster_territories(clusters_2025, clusters_2026)`

Порівнює територіальне покриття кластерів 2025 та 2026 років.

- **Вхід (`Input`):**
  - `clusters_2025: gpd.GeoDataFrame` — полігони кластерів 2025 року (`EPSG:32636`).
  - `clusters_2026: gpd.GeoDataFrame` — полігони кластерів 2026 року (`EPSG:32636`).
- **Вихід (`Output`):** кортеж `(territory_diff_gdf, comparison_df)`:
  - `territory_diff_gdf: gpd.GeoDataFrame` (CRS `EPSG:32636`) — геометрії перетину (`persistent_intersection`), симетричної різниці (`changed_symmetric_diff`) та нових зон 2026 року (`new_in_2026`) із колонками: `zone_type`, `area_km2`, `is_mock`, `geometry`.
  - `comparison_df: pd.DataFrame` — зведена таблиця площ у км² (`metric`, `value_km2`, `is_mock`).
