"""Data loading, filtering, control-status enrichment, and aggregation for VIINA 2.0 UAV data."""

from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Bounding box covering Ukraine (including Crimea) to guard against out-of-bounds geocoding.
UKRAINE_BBOX = {
    "lon_min": 22.0,
    "lon_max": 40.5,
    "lat_min": 44.0,
    "lat_max": 52.5,
}

# Binary indicator columns retained for daily aggregation when present in event_1pd.
TACTIC_ACTOR_COLS = [
    "t_aad_b",
    "t_airstrike_b",
    "t_airalert_b",
    "t_artillery_b",
    "t_property_b",
    "t_milcas_b",
    "t_civcas_b",
    "a_rus_b",
    "a_ukr_b",
    "a_rus_init_b",
    "a_ukr_init_b",
]


def classify_frontline_zone(dist_km: float | int | None) -> str:
    """Classify distance to frontline (km) into operational depth zones.

    Args:
        dist_km: Distance from the settlement to the frontline in kilometers (or None/NaN).

    Returns:
        Human-readable operational depth zone label:
        ``'< 50 km (прифронтова)'``, ``'50–150 km (ближній тил)'``,
        ``'> 150 km (глибокий тил)'``, or ``'unknown'`` when missing.
    """
    if pd.isna(dist_km):
        return "unknown"
    if dist_km < 50:
        return "< 50 km (прифронтова)"
    if dist_km <= 150:
        return "50–150 km (ближній тил)"
    return "> 150 km (глибокий тил)"


def clean_uav_events(
    event_csv: Path,
    year: int,
    matched_cutoff_mmdd: int = 1204,
    russian_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load VIINA event_1pd CSV and filter to clean military UAV events in Ukraine.

    Filtering steps (recorded in the returned audit dictionary):
    1. Keep military UAV events (`t_uav_b == 1` and `t_mil_b == 1`) to exclude civilian/5G false positives.
    2. When `russian_only` is True, keep only attacks initiated by Russian forces (`a_rus_init_b == 1`).
    3. Drop records missing `geonameid`, `longitude`, or `latitude` (ungeocoded or outside UA GeoNames gazetteer).
    4. Drop province-level geocodes (`GEO_PRECISION == 'ADM1'`) because they snap oblast-wide news to centroid villages.
    5. Guard coordinates against Ukraine's bounding box (`UKRAINE_BBOX`).

    Args:
        event_csv: Path to a raw ``event_1pd_latest_<year>.csv`` file.
        year: Calendar year of the dataset (e.g., ``2025`` or ``2026``).
        matched_cutoff_mmdd: Month-day integer cutoff (``MMDD``, default ``1204``) for
            marking records inside the comparable seasonal window across years.
        russian_only: If ``True`` (default), retain only events initiated by Russian or
            Russian-aligned forces (``a_rus_init_b == 1``).

    Returns:
        Tuple ``(cleaned_df, audit_stats)`` where ``cleaned_df`` is the filtered event
        DataFrame with parsed dates/types and ``audit_stats`` maps each filtering stage
        name to its remaining row/entity count.
    """
    df = pd.read_csv(event_csv, low_memory=False)
    stats: dict[str, int] = {"raw_rows": int(len(df))}

    df = df[df["t_uav_b"] == 1].copy()
    stats["after_t_uav"] = int(len(df))

    df = df[df["t_mil_b"] == 1].copy()
    stats["after_t_mil"] = int(len(df))

    if russian_only:
        df = df[df["a_rus_init_b"] == 1].copy()
        stats["after_a_rus_init"] = int(len(df))

    df = df.dropna(subset=["geonameid", "longitude", "latitude"]).copy()
    stats["after_valid_geo"] = int(len(df))

    df = df[df["GEO_PRECISION"] != "ADM1"].copy()
    stats["after_drop_adm1"] = int(len(df))

    in_bbox = (
        df["longitude"].between(UKRAINE_BBOX["lon_min"], UKRAINE_BBOX["lon_max"])
        & df["latitude"].between(UKRAINE_BBOX["lat_min"], UKRAINE_BBOX["lat_max"])
    )
    df = df[in_bbox].copy()
    stats["after_ukraine_bbox"] = int(len(df))

    df["geonameid"] = df["geonameid"].astype(int)
    df["date"] = df["date"].astype(int)
    df["year"] = year
    df["date_dt"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df["month"] = df["date_dt"].dt.month
    df["in_matched_window"] = df["date"] <= (year * 10000 + matched_cutoff_mmdd)

    stats["unique_settlements"] = int(df["geonameid"].nunique())
    stats["unique_days"] = int(df["date"].nunique())
    return df, stats


def enrich_with_control(
    events: pd.DataFrame,
    control_csv: Path,
    baseline_control_2026_csv: Path | None = None,
) -> pd.DataFrame:
    """Join cleaned events with daily territorial control status and frontline distance.

    Note: ``control_latest_2022.csv``–``2025.csv`` do not include ``distfront_ucm`` (added to
    VIINA in 2026). When ``baseline_control_2026_csv`` is supplied, ``distfront_20260101_km``
    is attached from the 2026-01-01 UAControlMap snapshot as a consistent baseline.

    Args:
        events: Cleaned UAV event DataFrame returned by :func:`clean_uav_events`.
        control_csv: Path to ``control_latest_<year>.csv`` matching ``events``.
        baseline_control_2026_csv: Optional path to ``control_latest_2026.csv`` used to
            attach ``distfront_20260101_km`` and ``status_20260101`` baseline columns.

    Returns:
        Copy of ``events`` enriched with ``status``, ``distfront_ucm`` (NaN if absent in
        that year's control file), and optional ``distfront_20260101_km`` / ``status_20260101``.
    """
    header = pd.read_csv(control_csv, nrows=0).columns.tolist()
    usecols = ["geonameid", "date", "status"]
    has_distfront = "distfront_ucm" in header
    if has_distfront:
        usecols.append("distfront_ucm")

    # Filter control chunks to relevant geonameids to keep memory overhead low on 12M-row files.
    target_ids = set(events["geonameid"].unique())
    chunks = []
    if target_ids:
        for chunk in pd.read_csv(control_csv, usecols=usecols, chunksize=500_000):
            sub = chunk[chunk["geonameid"].isin(target_ids)]
            if not sub.empty:
                chunks.append(sub)

    if chunks:
        ctrl = pd.concat(chunks, ignore_index=True)
        ctrl["geonameid"] = ctrl["geonameid"].astype(int)
        ctrl["date"] = ctrl["date"].astype(int)
        merged = events.merge(ctrl, on=["geonameid", "date"], how="left")
    else:
        merged = events.copy()
        merged["status"] = np.nan
        if has_distfront:
            merged["distfront_ucm"] = np.nan

    if not has_distfront:
        merged["distfront_ucm"] = np.nan

    if baseline_control_2026_csv is not None and baseline_control_2026_csv.exists():
        b_chunks = []
        if target_ids:
            for chunk in pd.read_csv(
                baseline_control_2026_csv,
                usecols=["geonameid", "date", "distfront_ucm", "status"],
                chunksize=500_000,
            ):
                sub = chunk[(chunk["date"] == 20260101) & (chunk["geonameid"].isin(target_ids))]
                if not sub.empty:
                    b_chunks.append(sub)
        if b_chunks:
            base = pd.concat(b_chunks, ignore_index=True).drop(columns=["date"])
            base = base.rename(
                columns={
                    "distfront_ucm": "distfront_20260101_km",
                    "status": "status_20260101",
                }
            )
            merged = merged.merge(base, on="geonameid", how="left")
        else:
            merged["distfront_20260101_km"] = np.nan
            merged["status_20260101"] = np.nan

    return merged


def _first_mode(series: pd.Series) -> Any:
    """Return the most frequent non-null value in a Series, or NaN if empty.

    Args:
        series: Input pandas Series.

    Returns:
        First modal non-null value, or ``np.nan`` if all values are null.
    """
    clean = series.dropna()
    if clean.empty:
        return np.nan
    return clean.mode().iloc[0]


def aggregate_daily_places(events: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate event_1pd rows to one observation per (date, geonameid).

    VIINA's ``event_1pd`` deduplicates by ``(date, geonameid, actor+tactic)``, so a city hit by
    a drone on one day can still produce multiple rows (e.g., ``t_property_b=1`` and
    ``t_airalert_b=1``). Deduplicating to ``(date, geonameid)`` prevents double-counting
    attack days or inflating co-occurrence edge weights.

    Args:
        events: Enriched event DataFrame from :func:`enrich_with_control`.

    Returns:
        Deduplicated DataFrame with one row per ``(date, geonameid)``, canonical
        median coordinates, report counts, territorial status, and max-aggregated flags.
    """
    if events.empty:
        cols = [
            "date",
            "geonameid",
            "n_event_rows",
            "total_reports",
            "year",
            "date_dt",
            "month",
            "in_matched_window",
            "status",
            "distfront_ucm",
        ]
        for extra in ("distfront_20260101_km", "status_20260101"):
            if extra in events.columns:
                cols.append(extra)
        cols.extend(c for c in TACTIC_ACTOR_COLS if c in events.columns)
        cols.extend(["longitude", "latitude", "asciiname", "ADM1_NAME", "ADM2_NAME", "feature_code"])
        return pd.DataFrame(columns=cols)

    # Compute canonical per-settlement coordinates to eliminate 1e-6 rounding jitter.
    canonical_coords = (
        events.groupby("geonameid", as_index=False)
        .agg(
            longitude=("longitude", "median"),
            latitude=("latitude", "median"),
            asciiname=("asciiname", _first_mode),
            ADM1_NAME=("ADM1_NAME", _first_mode),
            ADM2_NAME=("ADM2_NAME", _first_mode),
            feature_code=("feature_code", _first_mode),
        )
    )

    agg_spec: dict[str, tuple[str, str | object]] = {
        "n_event_rows": ("event_id_1pd", "count"),
        "total_reports": ("n_reports", "sum"),
        "year": ("year", "first"),
        "date_dt": ("date_dt", "first"),
        "month": ("month", "first"),
        "in_matched_window": ("in_matched_window", "first"),
        "status": ("status", _first_mode),
        "distfront_ucm": ("distfront_ucm", "median"),
    }
    if "distfront_20260101_km" in events.columns:
        agg_spec["distfront_20260101_km"] = ("distfront_20260101_km", "first")
    if "status_20260101" in events.columns:
        agg_spec["status_20260101"] = ("status_20260101", "first")

    for col in TACTIC_ACTOR_COLS:
        if col in events.columns:
            agg_spec[col] = (col, "max")

    daily = events.groupby(["date", "geonameid"], as_index=False).agg(**agg_spec)
    daily = daily.merge(canonical_coords, on="geonameid", how="left")
    return daily.sort_values(["date", "geonameid"]).reset_index(drop=True)


def build_node_table(daily_places: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily settlement records into a node attribute table keyed by ``geonameid``.

    Args:
        daily_places: Deduplicated daily settlement DataFrame from :func:`aggregate_daily_places`.

    Returns:
        Node table sorted descending by ``attack_days``, containing settlement metadata,
        coordinates, ``attack_days``, tactic/actor shares, ``distfront_ref_km``,
        ``distfront_source``, and ``frontline_zone``.
    """
    if daily_places.empty:
        cols = [
            "geonameid",
            "asciiname",
            "ADM1_NAME",
            "ADM2_NAME",
            "feature_code",
            "longitude",
            "latitude",
            "attack_days",
            "total_event_rows",
            "total_reports",
            "first_date",
            "last_date",
            "modal_status",
            "median_distfront_ucm",
        ]
        if "distfront_20260101_km" in daily_places.columns:
            cols.append("median_distfront_20260101_km")
        for col in ["a_rus_init_b", "a_ukr_init_b", "t_aad_b", "t_property_b", "t_civcas_b"]:
            if col in daily_places.columns:
                cols.append(f"share_{col}")
        cols.extend(["distfront_source", "distfront_ref_km", "frontline_zone"])
        return pd.DataFrame(columns=cols)

    agg_spec: dict[str, tuple[str, str | object]] = {
        "asciiname": ("asciiname", "first"),
        "ADM1_NAME": ("ADM1_NAME", "first"),
        "ADM2_NAME": ("ADM2_NAME", "first"),
        "feature_code": ("feature_code", "first"),
        "longitude": ("longitude", "first"),
        "latitude": ("latitude", "first"),
        "attack_days": ("date", "nunique"),
        "total_event_rows": ("n_event_rows", "sum"),
        "total_reports": ("total_reports", "sum"),
        "first_date": ("date", "min"),
        "last_date": ("date", "max"),
        "modal_status": ("status", _first_mode),
        "median_distfront_ucm": ("distfront_ucm", "median"),
    }
    if "distfront_20260101_km" in daily_places.columns:
        agg_spec["median_distfront_20260101_km"] = ("distfront_20260101_km", "first")

    for col in ["a_rus_init_b", "a_ukr_init_b", "t_aad_b", "t_property_b", "t_civcas_b"]:
        if col in daily_places.columns:
            agg_spec[f"share_{col}"] = (col, "mean")

    nodes = daily_places.groupby("geonameid", as_index=False).agg(**agg_spec)

    # Prefer exact daily frontline distance when available (2026); fall back to 2026-01-01 baseline.
    if nodes["median_distfront_ucm"].notna().any():
        ref_dist = nodes["median_distfront_ucm"]
        nodes["distfront_source"] = "daily_ucm"
    elif "median_distfront_20260101_km" in nodes.columns:
        ref_dist = nodes["median_distfront_20260101_km"]
        nodes["distfront_source"] = "baseline_20260101"
    else:
        ref_dist = pd.Series(np.nan, index=nodes.index)
        nodes["distfront_source"] = "unavailable"

    nodes["distfront_ref_km"] = ref_dist
    nodes["frontline_zone"] = nodes["distfront_ref_km"].apply(classify_frontline_zone)
    return nodes.sort_values("attack_days", ascending=False).reset_index(drop=True)


def build_cooccurrence_edges(daily_places: pd.DataFrame, min_weight: int = 1) -> pd.DataFrame:
    """Build undirected co-occurrence edge list for settlements attacked on the same day.

    Args:
        daily_places: Deduplicated daily settlement DataFrame from :func:`aggregate_daily_places`.
        min_weight: Minimum number of shared attack days required to keep an edge.

    Returns:
        DataFrame with columns ``['source', 'target', 'weight', 'inv_weight']`` sorted
        by descending ``weight``, where ``inv_weight = 1.0 / weight``.
    """
    edge_weights: Counter[tuple[int, int]] = Counter()
    for _, grp in daily_places.groupby("date"):
        place_ids = sorted(grp["geonameid"].astype(int).unique())
        if len(place_ids) > 1:
            for u, v in combinations(place_ids, 2):
                edge_weights[(u, v)] += 1

    rows = [
        {"source": u, "target": v, "weight": w, "inv_weight": 1.0 / w}
        for (u, v), w in edge_weights.items()
        if w >= min_weight
    ]
    if not rows:
        return pd.DataFrame(columns=["source", "target", "weight", "inv_weight"])
    return pd.DataFrame(rows).sort_values(["weight", "source", "target"], ascending=[False, True, True]).reset_index(drop=True)
