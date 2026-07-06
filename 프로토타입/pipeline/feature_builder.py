from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import NODE_FEAT_COLS as FEAT_COLS, TICKER_TO_TIER  # Single Source of Truth

__all__ = ["FEAT_COLS", "FeatureSnapshot", "build_snapshot"]


@dataclass(frozen=True)
class FeatureSnapshot:
    """Per-ticker node feature matrix for a single event."""
    features: pd.DataFrame  # index=ticker, columns=FEAT_COLS, z-score normalised
    event_date: str         # requested D-Day (YYYY-MM-DD)
    cutoff_date: str        # last data date actually used (< event_date)


def build_snapshot(node_feat_path: Path, event_date: str) -> FeatureSnapshot:
    """
    Extract per-ticker t-1 feature snapshot for a given event D-Day.

    Filters strictly to rows before *event_date* to prevent data leakage,
    then picks the most recent row available for each ticker.

    Args:
        node_feat_path: Path to node_features_filled.csv
        event_date:     ISO date string of the event D-Day (YYYY-MM-DD)

    Returns:
        FeatureSnapshot with z-score normalised feature matrix.

    Raises:
        ValueError: when no data exists before event_date.
    """
    df = _load_node_features(node_feat_path)
    event_dt = pd.Timestamp(event_date)

    pre = df[df["date_unified"] < event_dt]
    if pre.empty:
        raise ValueError(f"No data found before event_date={event_date!r}")

    cutoff = pre["date_unified"].max().strftime("%Y-%m-%d")

    snapshot = (
        pre.sort_values("date_unified")
        .groupby("ticker")[FEAT_COLS]
        .last()
        .fillna(0.0)
    )

    return FeatureSnapshot(
        features=_zscore(snapshot),
        event_date=event_date,
        cutoff_date=cutoff,
    )


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_node_features(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    date_col = df["날짜"] if "날짜" in df.columns else pd.Series(dtype="object")
    alt_col  = df["Date"] if "Date" in df.columns else pd.Series(dtype="object")
    df["date_unified"] = pd.to_datetime(date_col.fillna(alt_col))
    # CSV의 Tier 오기입 수정 — 해외 종목이 Tier=0으로 잘못 저장된 경우 덮어씀
    df["Tier"] = df["ticker"].map(TICKER_TO_TIER).fillna(df["Tier"])
    return df


def _zscore(df: pd.DataFrame) -> pd.DataFrame:
    std = df.std().replace(0.0, 1.0)
    return (df - df.mean()) / std
