# Питання 2: Топологічний центр мережі атак БпЛА (2025 vs 2026)

**Відповідальна:** Софія

## Постановка питання

> **Де розташований топологічний центр мережі атак БпЛА у 2025 та 2026 роках, як він зміщувався та наскільки відрізняється від географічного центру?**

Потрібно визначити, які населені пункти є топологічним ядром графа синхронних атак (`center`, `barycenter`, `closeness_centrality`), виміряти географічну відстань між топологічним і геометричним центрами та оцінити просторовий зсув і «радіус охоплення» навколо центру у 2025 vs 2026 рр.

---

## Пояснення ключових концепцій (для початківців)

> Повний словник усіх термінів проєкту також є у [`../CONCEPTS_GUIDE.md`](../CONCEPTS_GUIDE.md).

- **Топологічний центр vs Географічний центр:**
  - **Географічний центр** рахується лише за координатами на карті (де середина «хмари» міст).
  - **Топологічний центр** рахується по ребрах графа: яке місто розташоване за найменшу кількість «кроків» (найкоротших шляхів) від усіх інших.
- **Найбільша компонента зв’язності (`LCC`):** якщо граф розпався на кілька нез’єднаних груп («острівців»), між ними неможливо знайти шлях (відстань = $\infty$). Тому `center`, `barycenter`, `radius` і `diameter` завжди рахують на найбільшому зв’язному підграфі `G_lcc`.
- **Найкоротший шлях і `inv_weight = 1 / weight`:** алгоритми шляхів у `NetworkX` вважають більшу вагу *довшою* дорогою. Якщо рахувати зважені шляхи, треба передавати `weight="inv_weight"` (або залишити `weight=None`, щоб рахувати просто кількість кроків/ребер).
- **Ексцентриситет (`eccentricity`), `radius`, `diameter`, `periphery`:**
  - `eccentricity` вузла — скільки кроків до найдальшого від нього вузла в мережі («найгірший випадок»).
  - `radius` — найменший ексцентриситет (максимальна відстань від центра до краю мережі); `diameter` — найбільший (ширина всієї мережі в кроках).
  - `periphery` — найвіддаленіші вузли на «околиці» графа.
- **`center` vs `barycenter` vs `closeness_centrality`:**
  - `nx.center` — вузли з мінімальним *найгіршим* шляхом (їх може бути багато).
  - `nx.barycenter` — вузол із найменшою *сумою* шляхів до всіх інших (стійкіший до випадкових далеких точок).
  - `closeness_centrality` — чим ближче до `1`, тим менша середня відстань від міста до всіх інших вузлів.
- **`.centroid`, `.representative_point()`, `.distance()`, `.buffer()` у `EPSG:32636`:**
  - `.centroid` — середнє координат (або центр ваги, якщо зважити на `attack_days`); `.representative_point()` гарантовано лежить усередині фігури.
  - `.distance()` у `EPSG:32636` повертає відстань у метрах (ділимо на `1e3` для км).
  - `.buffer(100_000)` малює коло радіусом `100 км`, щоб через `.within()` порахувати, яка частка атак входить у цей радіус.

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

> **Поточний статус:** `q2_analysis.py` містить повну реальну реалізацію: виділення найбільшої компоненти зв’язності (`LCC`), обчислення `eccentricity`, `center`, `barycenter`, `closeness_centrality`, `periphery`, `radius`, `diameter`, найкоротших шляхів від барицентра до периферії (`shortest_paths`), незваженого та зваженого географічних центроїдів (`EPSG:32636`), а також буферних зон охоплення (`100 км`, `250 км`).

---

## Опис функцій (`q2_analysis.py`)

### 1. `find_topological_and_geo_centers(G, nodes_gdf, year)`

Обчислює топологічні й географічні центри для графа одного року.

- **Вхід (`Input`):**
  - `G: nx.Graph` — зважений граф синхронних атак.
  - `nodes_gdf: gpd.GeoDataFrame` — точкова геометрія населених пунктів (у `EPSG:32636` або іншій валідній CRS) із колонками `geonameid`, `asciiname`, `ADM1_NAME`, `attack_days`.
  - `year: int` — рік дослідження (`2025` або `2026`).
- **Вихід (`Output`):** словник `dict[str, Any]` із ключами:
  - `year` (`int`), `n_nodes` (`int`), `n_edges` (`int`), `lcc_size` (`int`), `radius` (`int`), `diameter` (`int`);
  - `center_nodes`, `barycenter_nodes`, `periphery_nodes` (`list[dict]` із полями `geonameid`, `asciiname`, `ADM1_NAME`, `geometry`, `attack_days`, `closeness`, `eccentricity` і, за наявності, `latitude`, `longitude`);
  - `shortest_paths` (`dict[int, list[dict]]`) — найкоротші шляхи графом від головного барицентра до перших 20 периферійних вузлів;
  - `geo_centroid`, `geo_representative_point`, `weighted_geo_centroid` (`shapely.Point` у `EPSG:32636`);
  - `center_to_centroid_km`, `barycenter_to_centroid_km` (`float`);
  - `nodes_enriched_gdf` (`gpd.GeoDataFrame` з колонками `is_center`, `is_barycenter`, `is_periphery`, `closeness`, `eccentricity`);
  - `is_mock` (`bool`, завжди `False`).

### 2. `analyze_center_shift_and_buffers(center_2025, center_2026, nodes_2025_gdf, nodes_2026_gdf, radii_km=(100, 250))`

Розраховує зсув центрів між 2025 і 2026 роками та частку атак у заданих радіусах.

- **Вхід (`Input`):**
  - `center_2025`, `center_2026: dict[str, Any]` — результати `find_topological_and_geo_centers`.
  - `nodes_2025_gdf`, `nodes_2026_gdf: gpd.GeoDataFrame` — точкові GeoDataFrame у `EPSG:32636` (або іншій валідній CRS).
  - `radii_km: tuple[int, ...] = (100, 250)` — радіуси буферних зон у кілометрах.
- **Вихід (`Output`):** кортеж `(summary_df, buffers_gdf)`:
  - `summary_df: pd.DataFrame` — зведена таблиця відстаней і відсотків (`metric`, `value`, `unit`, `is_mock`).
  - `buffers_gdf: gpd.GeoDataFrame` (CRS `EPSG:32636`) — полігони буферних кіл із колонками `year`, `radius_km`, `n_nodes`, `attack_days`, `share_nodes`, `share_attack_days`, `is_mock`, `geometry`.
