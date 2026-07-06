from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HORIZONS: tuple[int, ...] = (1, 2, 3, 4, 5)
HORIZON_COLS: list[str]   = [f"t+{h}" for h in HORIZONS]

CLASS_LABELS: dict[int, str] = {0: "하락 ▼", 1: "보합 ─", 2: "상승 ▲"}

__all__ = [
    "HORIZONS", "HORIZON_COLS", "CLASS_LABELS",
    "IntensityLabels", "ar_to_class", "build_labels",
]


class _StaticThreshold:
    """고정 AR 임계값 — 시장 변동성 무관."""
    DECLINE = -0.005   # AR < -0.5% → 하락
    RISE    = +0.005   # AR > +0.5% → 상승


@dataclass(frozen=True)
class IntensityLabels:
    """
    Per-ticker × per-horizon direction class + raw AR matrix.

    labels:    int [0-2]  분류 레이블 — CrossEntropyLoss 목적함수
    ar_values: float      원시 AR 값  — HuberLoss 목적함수 (회귀 헤드)
    decline_threshold: 실제 적용된 하락 임계값 (동적 or 고정)
    rise_threshold:    실제 적용된 상승 임계값 (동적 or 고정)
    """
    labels:            pd.DataFrame  # index=ticker, columns=HORIZON_COLS
    ar_values:         pd.DataFrame  # 동일 shape, float AR 값
    event:             str
    decline_threshold: float = _StaticThreshold.DECLINE
    rise_threshold:    float = _StaticThreshold.RISE


def ar_to_class(ar: float, decline: float = _StaticThreshold.DECLINE,
                rise: float = _StaticThreshold.RISE) -> int:
    """
    Map a single daily Abnormal Return to a 3-class direction label.

    동적 임계값: τ(t) = k × σ(t) — 시장 변동성에 비례하는 경계값.
    고정 임계값: decline=-0.5%, rise=+0.5% (기본값).

      0: 하락  (AR < decline)
      1: 보합  (decline ≤ AR ≤ rise)
      2: 상승  (AR > rise)
    """
    if ar < decline:  return 0
    if ar <= rise:    return 1
    return 2


def build_labels(
    car_detailed_path: Path,
    event_name:        str,
    tickers:           list[str],
    *,
    market_vol:    float | None = None,
    threshold_k:   float = 1.0,
) -> IntensityLabels:
    """
    Build per-ticker × per-horizon intensity label matrix and raw AR values.

    임계값 모드:
      고정 (market_vol=None):  decline=-0.5%, rise=+0.5%
      동적 (market_vol=σ(t)):  τ(t) = ±threshold_k × σ(t)
                               σ(t): 이벤트 전일 기준 시장 수익률 표준편차

    동적 임계값 장점:
      - 고변동성 시기(FOMC 충격 등): 더 넓은 보합 구간 → 노이즈 레이블 감소
      - 저변동성 시기: 더 좁은 구간 → 미세한 움직임도 방향 포착 가능

    Missing tickers default to class 1 (보합) and AR = 0.0.

    Args:
        car_detailed_path: Path to car_detailed.csv
        event_name:        Exact event string (e.g. '일본 수출규제')
        tickers:           Ordered ticker list matching graph node order
        market_vol:        Optional σ(t) — rolling std of market returns before event.
                           None → static ±0.5% thresholds.
        threshold_k:       Multiplier for dynamic threshold (default 1.0).

    Returns:
        IntensityLabels with classification labels, regression AR values,
        and the actual thresholds used.
    """
    if market_vol is not None and market_vol > 0:
        decline = -threshold_k * market_vol
        rise    = +threshold_k * market_vol
    else:
        decline = _StaticThreshold.DECLINE
        rise    = _StaticThreshold.RISE

    df = pd.read_csv(car_detailed_path, encoding="utf-8-sig")

    event_rows = df[
        (df["event"] == event_name) & (df["relative_day"].isin(list(HORIZONS)))
    ].copy()
    event_rows["class"] = event_rows["AR"].apply(
        lambda ar: ar_to_class(ar, decline, rise)
    )

    cls_pivot = event_rows.pivot(index="ticker", columns="relative_day", values="class")
    ar_pivot  = event_rows.pivot(index="ticker", columns="relative_day", values="AR")
    cls_pivot.columns = [f"t+{c}" for c in cls_pivot.columns]
    ar_pivot.columns  = [f"t+{c}" for c in ar_pivot.columns]

    cls_result = pd.DataFrame(1,   index=tickers, columns=HORIZON_COLS, dtype=int)
    ar_result  = pd.DataFrame(0.0, index=tickers, columns=HORIZON_COLS, dtype=float)

    for col in HORIZON_COLS:
        if col in cls_pivot.columns:
            cls_result[col] = cls_pivot[col].reindex(tickers).fillna(1).astype(int).values
        if col in ar_pivot.columns:
            ar_result[col]  = ar_pivot[col].reindex(tickers).fillna(0.0).values

    return IntensityLabels(
        labels=cls_result,
        ar_values=ar_result,
        event=event_name,
        decline_threshold=decline,
        rise_threshold=rise,
    )
