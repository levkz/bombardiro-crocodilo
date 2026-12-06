# Візуалізація результатів у `Folium`

**Відповідальний:** Ярко (+ оновлення головного `README.md`)

## Задача

Побудувати **три окремі інтерактивні карти `Folium`** (по одній на кожне дослідницьке питання) на базі даних, підготовлених у модулях `q1_clusters_density`, `q2_topological_center` та `q3_hubs_bridges`.

---

## Пояснення ключових концепцій (для початківців)

> Повний словник усіх термінів проєкту також є у [`../CONCEPTS_GUIDE.md`](../CONCEPTS_GUIDE.md).

- **`Folium` та базові тайли (`folium.Map`):** бібліотека для побудови інтерактивних веб-карт (зум, перетягування, кліки) прямо в Jupyter Notebook. Карта центрована на Україні (`[48.5, 31.5]`) і використовує `tiles="OpenStreetMap"` (у новій версії `folium` тайли `CartoDB` вимагають API-ключ).
- **Проєкції `EPSG:32636` → `EPSG:4326`:** розрахунки площ, буферів і відстаней у Q1–Q3 робляться в метрах (`EPSG:32636`), але веб-карти `Folium` розуміють **лише градуси (`EPSG:4326`)**. Тому перед передачею в `GeoJson` усе переводиться через `.to_crs("EPSG:4326")` (у `maps.py` це вже робить `_to_wgs84_geojson`).
- **Шари (`folium.FeatureGroup` + `folium.LayerControl`):** дозволяють групувати полігони, маркери та теплові карти в окремі шари, які можна вмикати/вимикати галочками у правому верхньому куті карти.
- **Геометрії та маркери:**
  - `folium.GeoJson` — малює готові полігони з `GeoDataFrame` (кластери, буферні кола `100/250 км`, плитки `k-core` ядра).
  - `folium.CircleMarker` — кружки, де **розмір (радіус)** кодує важливість (`PageRank`), а **колір** — категорію (наприклад, зону фронту).
  - `folium.PolyLine` — лінії на карті: вектори зміщення центрів (`2025 → 2026`), найкоротші шляхи до периферії або найсильніші ребра графа (фільтр `min_edge_weight=15` не дає карті перетворитися на «суцільну павутину»).
  - `folium.plugins.HeatMap` — «теплова карта» концентрації атак за координатами й вагою `attack_days`.
  - `Popup` і `Tooltip` — інтерактивні підказки з точними метриками при наведенні або кліку на об’єкт.

---

## Запропоноване рішення

1. **Карта 1 (Питання 1 — Кластери та динаміка):**
   - Багатошарова карта (`folium.FeatureGroup` + `folium.LayerControl`).
   - Полігони кластерів за 2025 і 2026 роки (`folium.GeoJson`), розфарбовані за `community_id`.
   - Шар просторових змін (`persistent_intersection`, `changed_symmetric_diff`, `new_in_2026`, `lost_since_2025`).
   - Теплові карти (`folium.plugins.HeatMap`) інтенсивності атак (`attack_days`) для 2025 і 2026 років.
2. **Карта 2 (Питання 2 — Топологічний центр vs Географічний центроїд):**
   - Окремі маркери для `nx.center`, `nx.barycenter` та `.centroid` за 2025 та 2026 роки.
   - Вектори зміщення центрів (`folium.PolyLine`).
   - Буферні кола `100 км` і `250 км` та найкоротші шляхи до вузлів периферії (`nx.periphery`).
3. **Карта 3 (Питання 3 — Хаби, мости та відстань до фронту):**
   - Полігони `k-core` ядра з `gn_UA_tess.geojson` (`folium.GeoJson`).
   - `CircleMarker` вузлів: радіус пропорційний `PageRank`, колір — зона віддаленості від фронту (`< 50 км`, `50–150 км`, `> 150 км`).
   - Найсильніші зв’язки графа (`PolyLine` з товщиною пропорційною `weight`).
   - Інформативні `Popup` з усіма графовими та геопросторовими метриками + легенда карти.

> **Важливо про CRS:** усі розрахунки у Q1–Q3 виконуються у `EPSG:32636` (метри), тому перед передачею в `Folium` геометрії обов’язково переводяться у `EPSG:4326` (широта/довгота).
> **Поточний статус:** `maps.py` містить повну реальну реалізацію інтерактивних карт `Folium` (без mock-шаблонів), повністю сумісну з результатами `q1_clusters_density`, `q2_topological_center` та `q3_hubs_bridges` у `main.ipynb`.

---

## Опис функцій (`maps.py`)

### 1. `build_q1_clusters_map(clusters_2025, clusters_2026, diff_gdf, nodes_2025_df=None, nodes_2026_df=None)`

- **Вхід (`Input`):**
  - `clusters_2025`, `clusters_2026: gpd.GeoDataFrame` — полігони кластерів із `q1_clusters_density`.
  - `diff_gdf: gpd.GeoDataFrame` — полігони перетину та різниці територій із `q1_clusters_density`.
  - `nodes_2025_df`, `nodes_2026_df: pd.DataFrame | None` — опціональні таблиці вузлів (`latitude`, `longitude`, `attack_days`) для побудови `HeatMap`.
- **Вихід (`Output`):**
  - `folium.Map` — інтерактивна карта кластерів із перемикачем шарів (`LayerControl`).

### 2. `build_q2_centers_map(center_2025, center_2026, buffers_gdf)`

- **Вхід (`Input`):**
  - `center_2025`, `center_2026: dict[str, Any]` — словники центрів із `q2_topological_center`.
  - `buffers_gdf: gpd.GeoDataFrame` — полігони буферних зон (`100 км`, `250 км`) із `q2_topological_center`.
- **Вихід (`Output`):**
  - `folium.Map` — інтерактивна карта центрів, векторів зсуву та буферів.

### 3. `build_q3_hubs_map(enriched_nodes_df, edges_df, core_tess_gdf, min_edge_weight=15)`

- **Вхід (`Input`):**
  - `enriched_nodes_df: pd.DataFrame` — таблиця вузлів із `pagerank`, `betweenness`, `frontline_zone`, `in_max_k_core` (із `q3_hubs_bridges`).
  - `edges_df: pd.DataFrame` — ребра (`source`, `target`, `weight`).
  - `core_tess_gdf: gpd.GeoDataFrame` — полігони населених пунктів `k-core` ядра (із `q3_hubs_bridges`).
  - `min_edge_weight: int = 15` — мінімальна вага ребра для відображення ліній зв’язку на карті.
- **Вихід (`Output`):**
  - `folium.Map` — інтерактивна карта хабів, мостів та ядра мережі.

### 4. `save_map_html(m, output_path)`

- **Вхід (`Input`):**
  - `m: folium.Map` — згенерована карта `Folium`.
  - `output_path: Path` — шлях до вихідного `.html` файлу.
- **Вихід (`Output`):**
  - `Path` — шлях до збереженого HTML-файлу.
