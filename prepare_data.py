"""Prepare and clean VIINA 2.0 UAV datasets (2022-2026) into Data/processed/."""

import json
from pathlib import Path

import pandas as pd

from data_preprocessing import (
    aggregate_daily_places,
    build_cooccurrence_edges,
    build_node_table,
    clean_uav_events,
    enrich_with_control,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
OUT_DIR = DATA_DIR / "processed"
YEARS = (2022, 2023, 2024, 2025, 2026)


def process_year(
    year: int,
    baseline_ctrl_2026: Path,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Run full cleaning, enrichment, deduplication, and graph table export for one year."""
    event_csv = DATA_DIR / f"event_1pd_latest_{year}.csv"
    control_csv = DATA_DIR / f"control_latest_{year}.csv"

    cleaned, audit = clean_uav_events(
        event_csv,
        year=year,
        matched_cutoff_mmdd=1204,
        russian_only=True,
    )
    enriched = enrich_with_control(
        cleaned,
        control_csv=control_csv,
        baseline_control_2026_csv=baseline_ctrl_2026,
    )
    daily = aggregate_daily_places(enriched)
    nodes = build_node_table(daily)
    edges = build_cooccurrence_edges(daily, min_weight=1)

    audit["unique_date_geonameid"] = int(len(daily))
    audit["edges_w1"] = int(len(edges))
    audit["edges_w3"] = int((edges["weight"] >= 3).sum())
    audit["nodes_w3"] = int(
        len(
            set(edges.loc[edges["weight"] >= 3, "source"]).union(
                set(edges.loc[edges["weight"] >= 3, "target"])
            )
        )
    )

    enriched.to_csv(OUT_DIR / f"uav_events_clean_{year}.csv", index=False)
    daily.to_csv(OUT_DIR / f"uav_daily_places_{year}.csv", index=False)
    nodes.to_csv(OUT_DIR / f"uav_nodes_{year}.csv", index=False)
    edges.to_csv(OUT_DIR / f"uav_edges_{year}.csv", index=False)

    # For 2025, keep Jan 1 - Dec 4 matched window tables for apples-to-apples comparison with 2026.
    if year == 2025:
        daily_win = daily[daily["in_matched_window"]].copy()
        nodes_win = build_node_table(daily_win)
        edges_win = build_cooccurrence_edges(daily_win, min_weight=1)
        nodes_win.to_csv(OUT_DIR / "uav_nodes_2025_matched_window.csv", index=False)
        edges_win.to_csv(OUT_DIR / "uav_edges_2025_matched_window.csv", index=False)
        audit["matched_window_date_geonameid"] = int(len(daily_win))
        audit["matched_window_unique_settlements"] = int(len(nodes_win))
        audit["matched_window_edges_w1"] = int(len(edges_win))
        audit["matched_window_edges_w3"] = int((edges_win["weight"] >= 3).sum())

    return audit, enriched, daily


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_ctrl_2026 = DATA_DIR / "control_latest_2026.csv"

    summary: dict[str, object] = {}
    all_events: list[pd.DataFrame] = []
    all_daily: list[pd.DataFrame] = []

    for yr in YEARS:
        audit, enriched, daily = process_year(yr, baseline_ctrl_2026)
        summary[str(yr)] = audit
        all_events.append(enriched)
        all_daily.append(daily)

    combined_events = pd.concat(all_events, ignore_index=True)
    combined_daily = pd.concat(all_daily, ignore_index=True)
    combined_nodes = build_node_table(combined_daily)
    combined_edges = build_cooccurrence_edges(combined_daily, min_weight=1)

    combined_events.to_csv(OUT_DIR / "uav_events_clean_all.csv", index=False)
    combined_daily.to_csv(OUT_DIR / "uav_daily_places_all.csv", index=False)
    combined_nodes.to_csv(OUT_DIR / "uav_nodes_all.csv", index=False)
    combined_edges.to_csv(OUT_DIR / "uav_edges_all.csv", index=False)

    summary["all_2022_2026"] = {
        "cleaned_event_rows": int(len(combined_events)),
        "unique_date_geonameid": int(len(combined_daily)),
        "unique_settlements": int(len(combined_nodes)),
        "unique_days": int(combined_daily["date"].nunique()),
        "edges_w1": int(len(combined_edges)),
        "edges_w3": int((combined_edges["weight"] >= 3).sum()),
        "nodes_w3": int(
            len(
                set(combined_edges.loc[combined_edges["weight"] >= 3, "source"]).union(
                    set(combined_edges.loc[combined_edges["weight"] >= 3, "target"])
                )
            )
        ),
    }

    with (OUT_DIR / "cleaning_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
