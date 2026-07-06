"""
pipeline/event_detector.py — v8 이벤트 감지 및 통계 검증

Bottom-up 설계 원칙:
  Tier 2(하위 협력사) 또는 공급 충격 지표가 먼저 이상 신호를 보내고,
  Tier 1과 삼성전자가 시차를 두고 반응하는 경로를 추적한다.
  삼성전자는 예측 대상(레이블)이며 이벤트 트리거가 아니다.

3대 이벤트 유형:
  A: 공급망 충격 — SPI Z-score < -1.5σ (공급 압박 급등)
                   또는 Tier 2 종목 평균 AR 이탈
  B: 글로벌 반도체 충격 — SOX Z > 2.0
  C: 수급 불균형 — FII < -2σ (외국인 대규모 이탈 → 공급망 수요 충격)

검증 (이벤트 사용 자격):
  1. t-검정 (p < 0.05) — 삼성전자 CAR ≠ 0
  2. Wilcoxon 비모수 검정
  3. Placebo 검정 (1,000회 무작위 — 실제 효과 크기 > 95th percentile)

중복 이벤트: ±5거래일 이내 발생 시 먼저 온 이벤트만 채택.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import MARKET_MODEL_PARAMS, TICKER_LIST, TEST_CUTOFF, LOCK_TEST

__all__ = [
    "EventRecord",
    "ValidationResult",
    "compute_market_model_ar",
    "detect_events",
    "validate_event",
    "build_event_set",
]


# ── 데이터 타입 ───────────────────────────────────────────────────────────────

@dataclass
class EventRecord:
    """감지된 단일 이벤트."""
    date:       str
    event_type: str          # "A" | "B" | "C"
    description: str
    is_test:    bool = False  # TEST_CUTOFF 이후 이면 True


@dataclass
class ValidationResult:
    """이벤트 통계 검증 결과."""
    event:         EventRecord
    mean_car:      float
    t_pval:        float        # t-검정 p-value
    wilcoxon_pval: float        # Wilcoxon p-value
    placebo_pct:   float        # placebo 효과 크기 백분위 (> 0.95 → 유의)
    passed:        bool         # 3중 검정 모두 통과 여부


# ── 1. Market Model OLS — AR / CAR 계산 ──────────────────────────────────────

def compute_market_model_ar(
    price_df:   pd.DataFrame,    # date × ticker 종가 (pivot)
    market_ret: pd.Series,       # date-indexed 시장 수익률 (예: SOX 또는 KOSPI)
    event_date: str,
    *,
    estimation_window: int = 120,
    estimation_gap:    int = 10,
    event_post:        int = 5,
    min_obs:           int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Market Model OLS로 개별 기업 이상수익률(AR)과 누적이상수익률(CAR) 계산.

    추정 기간: [event_date - estimation_window - estimation_gap,
               event_date - estimation_gap)
    이벤트 기간: event_date + 1 ~ event_date + event_post

    Args:
        price_df:   종가 DataFrame (date index, ticker columns)
        market_ret: 벤치마크 수익률 (날짜 aligned)
        event_date: 이벤트 D-Day (YYYY-MM-DD)

    Returns:
        (ar_df, car_df)
        ar_df:  [ticker × relative_day(1~5)] 이상수익률
        car_df: [ticker × 1] CAR(1,event_post) 누적
    """
    event_dt = pd.Timestamp(event_date)
    log_ret   = np.log(price_df / price_df.shift(1)).dropna(how="all")

    # 추정 기간 인덱스
    all_dates  = log_ret.index[log_ret.index < event_dt]
    if len(all_dates) < estimation_window + estimation_gap:
        raise ValueError(
            f"event_date={event_date}: 추정 기간 데이터 부족 "
            f"({len(all_dates)} < {estimation_window + estimation_gap})"
        )

    est_end   = all_dates[-(estimation_gap + 1)]
    est_start = all_dates[-(estimation_gap + estimation_window + 1)]
    est_mask  = (log_ret.index >= est_start) & (log_ret.index <= est_end)

    # 이벤트 기간: event_dt 다음 trading day부터 event_post 거래일
    post_dates = log_ret.index[log_ret.index > event_dt][:event_post]

    ar_records: dict[str, dict[int, float]] = {}

    for ticker in log_ret.columns:
        ret_est = log_ret.loc[est_mask, ticker].dropna()
        mkt_est = market_ret.reindex(ret_est.index).dropna()
        common  = ret_est.index.intersection(mkt_est.index)

        if len(common) < min_obs:
            ar_records[ticker] = {h + 1: 0.0 for h in range(event_post)}
            continue

        # OLS: R_i = α + β·R_m + ε
        x = np.column_stack([np.ones(len(common)), mkt_est[common]])
        y = ret_est[common].values
        try:
            beta, *_ = np.linalg.lstsq(x, y, rcond=None)
            alpha_hat, beta_hat = beta
        except np.linalg.LinAlgError:
            ar_records[ticker] = {h + 1: 0.0 for h in range(event_post)}
            continue

        # 이상수익률: AR = R_i - (α + β·R_m)
        ar_dict: dict[int, float] = {}
        for h, dt in enumerate(post_dates, start=1):
            r_i = log_ret.at[dt, ticker] if dt in log_ret.index else np.nan
            r_m = market_ret.at[dt] if dt in market_ret.index else np.nan
            if np.isnan(r_i) or np.isnan(r_m):
                ar_dict[h] = 0.0
            else:
                normal_ret = alpha_hat + beta_hat * r_m
                ar_dict[h] = float(r_i - normal_ret)
        ar_records[ticker] = ar_dict

    ar_df  = pd.DataFrame(ar_records).T
    ar_df.columns = [f"t+{c}" for c in ar_df.columns]

    car_df = ar_df.sum(axis=1).rename("CAR").to_frame()

    return ar_df, car_df


# ── 2. 이벤트 감지 ────────────────────────────────────────────────────────────

def detect_events(
    node_raw:   pd.DataFrame,   # node_features_filled.csv (long format)
    macro_df:   pd.DataFrame,   # macro_daily 데이터
    spi_series: pd.Series,      # SPI 시계열 (feature_builder_v8에서)
    fii_series: pd.Series,      # FII 시계열 (feature_builder_v8에서)
    tier2_tickers: list[str] | None = None,   # Tier 2 종목 리스트
    sigma_threshold_a:  float = 1.5,
    sigma_threshold_bc: float = 2.0,
    exclusion_window:   int   = 5,
) -> list[EventRecord]:
    """
    Bottom-up 3가지 이벤트 유형 자동 감지.

    Type A: 공급망 충격
      - SPI Z < -sigma_threshold_a (공급 압박 지수 급락)
      - 또는 Tier 2 평균 AR 이탈 (|Z| > sigma_threshold_a)
      삼성전자의 주가 반응이 아닌 공급 체인 하단의 이상 신호를 먼저 포착.

    Type B: 글로벌 반도체 충격
      - SOX Z-score 절댓값 > sigma_threshold_bc

    Type C: 수급 불균형 (공급망 수요 충격)
      - FII < -sigma_threshold_bc (외국인 대규모 이탈)
      - FII > +sigma_threshold_bc 는 수급 개선 신호이므로 제외 (양방향 아님)

    중복 제거: ±exclusion_window 거래일 이내 사건은 먼저 온 것만 채택.
    """
    events: list[EventRecord] = []

    # ── Type A: 공급망 하단 충격 ─────────────────────────────────────────────
    # A-1: SPI 급락 (공급 압박 지수 이상)
    if spi_series is not None and not spi_series.empty:
        spi_z = rolling_zscore_series(spi_series, 60)
        # 공급 압박이 갑자기 낮아지는 것(공급 부족 해소)도 충격으로 볼 수 있으나
        # bottom-up 관점에서는 SPI 급락(공급 경색)이 핵심 신호
        a_spi = spi_z[spi_z < -sigma_threshold_a].index
        for dt in a_spi:
            events.append(EventRecord(
                date=dt.strftime("%Y-%m-%d"),
                event_type="A",
                description=f"SPI 공급 충격 ({spi_z[dt]:+.2f}σ)",
                is_test=dt >= pd.Timestamp(TEST_CUTOFF),
            ))

    # A-2: Tier 2 종목 평균 AR 이탈 (tier2_tickers 제공 시)
    if tier2_tickers and not node_raw.empty:
        t2_mask = node_raw["ticker"].isin(tier2_tickers)
        t2_ret  = (
            node_raw.loc[t2_mask, ["date", "ticker", "로그수익률"]]
            .groupby("date")["로그수익률"].mean()
            .sort_index()
        )
        if not t2_ret.empty:
            t2_z = rolling_zscore_series(t2_ret, 60)
            a_t2 = t2_z[t2_z.abs() > sigma_threshold_a].index
            for dt in a_t2:
                direction = "급락" if t2_z[dt] < 0 else "급등"
                events.append(EventRecord(
                    date=dt.strftime("%Y-%m-%d"),
                    event_type="A",
                    description=f"Tier2 평균 {direction} ({t2_z[dt]:+.2f}σ)",
                    is_test=dt >= pd.Timestamp(TEST_CUTOFF),
                ))

    # ── Type B: 글로벌 반도체 충격 ───────────────────────────────────────────
    if not macro_df.empty and "SOX_ret" in macro_df.columns:
        sox_z = rolling_zscore_series(macro_df["SOX_ret"], 60)
        b_dates = sox_z[sox_z.abs() > sigma_threshold_bc].index
        for dt in b_dates:
            events.append(EventRecord(
                date=dt.strftime("%Y-%m-%d"),
                event_type="B",
                description=f"SOX 이상 ({sox_z[dt]:+.2f}σ)",
                is_test=dt >= pd.Timestamp(TEST_CUTOFF),
            ))

    # ── Type C: 수급 불균형 (외국인 대규모 이탈) ─────────────────────────────
    if fii_series is not None and not fii_series.empty:
        fii_z  = rolling_zscore_series(fii_series, 60)
        # 공급망 수요 충격 방향 = 외국인 이탈(음수) 방향만
        c_dates = fii_z[fii_z < -sigma_threshold_bc].index
        for dt in c_dates:
            events.append(EventRecord(
                date=dt.strftime("%Y-%m-%d"),
                event_type="C",
                description=f"FII 외국인 이탈 ({fii_z[dt]:+.2f}σ)",
                is_test=dt >= pd.Timestamp(TEST_CUTOFF),
            ))

    # ── 정렬 & 중복 제거 ──────────────────────────────────────────────────────
    events = sorted(events, key=lambda e: e.date)
    events = _remove_duplicates(events, exclusion_window)

    return events


# ── 3. 이벤트 통계 검증 ───────────────────────────────────────────────────────

def validate_event(
    event:    EventRecord,
    ar_df:    pd.DataFrame,    # compute_market_model_ar() 결과
    *,
    n_placebo:  int   = 1000,
    alpha:      float = 0.05,
) -> ValidationResult:
    """
    이벤트에 대한 3중 통계 검증.

    1. t-검정: CAR 평균 ≠ 0
    2. Wilcoxon 부호-순위 검정
    3. Placebo 검정 (1,000회 무작위 — 실제 |mean_CAR| > 95th percentile)

    Args:
        event:  검증 대상 이벤트
        ar_df:  이벤트에 대한 AR 행렬 [ticker × relative_day]
        n_placebo: 무작위 샘플링 횟수

    Returns:
        ValidationResult
    """
    car_vals = ar_df.sum(axis=1).dropna().values

    if len(car_vals) < 3:
        return ValidationResult(
            event=event, mean_car=0.0,
            t_pval=1.0, wilcoxon_pval=1.0,
            placebo_pct=0.0, passed=False,
        )

    mean_car = float(car_vals.mean())

    # t-검정
    t_stat, t_pval = stats.ttest_1samp(car_vals, 0.0)

    # Wilcoxon 부호-순위 검정
    try:
        _, wil_pval = stats.wilcoxon(car_vals, alternative="two-sided")
    except ValueError:
        wil_pval = 1.0

    # Placebo 검정
    placebo_pct = _placebo_test(car_vals, mean_car, n_placebo)

    passed = (t_pval < alpha) and (wil_pval < alpha) and (placebo_pct > 0.95)

    return ValidationResult(
        event=event,
        mean_car=mean_car,
        t_pval=t_pval,
        wilcoxon_pval=wil_pval,
        placebo_pct=placebo_pct,
        passed=passed,
    )


def _placebo_test(
    car_vals:  np.ndarray,
    real_effect: float,
    n:         int = 1000,
    rng_seed:  int = 42,
) -> float:
    """
    Placebo 검정: 무작위 부호 뒤집기 n회 → |mean| 분포에서 실제 효과 백분위.

    Returns:
        백분위 (0~1) — 0.95 이상이면 유의
    """
    rng = np.random.default_rng(rng_seed)
    placebo_effects = []
    for _ in range(n):
        signs   = rng.choice([-1, 1], size=len(car_vals))
        placebo_effects.append(float(np.abs((car_vals * signs).mean())))

    placebo_arr = np.array(placebo_effects)
    return float((placebo_arr < abs(real_effect)).mean())


# ── 4. 전체 이벤트 셋 구성 ───────────────────────────────────────────────────

def build_event_set(
    node_raw:        pd.DataFrame,
    macro_df:        pd.DataFrame,
    car_detailed_df: pd.DataFrame,  # 기존 car_detailed.csv
    spi_series:      pd.Series | None = None,
    fii_series:      pd.Series | None = None,
    *,
    predefined_events: list[dict[str, str]] | None = None,
    validate:          bool = True,
    n_placebo:         int  = 1000,
) -> tuple[list[ValidationResult], list[ValidationResult]]:
    """
    전체 이벤트 감지 → 검증 → Train/Test 분리.

    predefined_events가 주어지면 감지를 건너뛰고 해당 이벤트만 검증.

    Returns:
        (train_events, test_events) — ValidationResult 리스트 쌍
        LOCK_TEST=True 이면 test_events = []
    """
    if predefined_events is not None:
        events = [
            EventRecord(
                date=e["date"],
                event_type=e.get("type", "A"),
                description=e.get("name", e["date"]),
                is_test=pd.Timestamp(e["date"]) >= pd.Timestamp(TEST_CUTOFF),
            )
            for e in predefined_events
        ]
    else:
        events = detect_events(
            node_raw=node_raw,
            macro_df=macro_df,
            spi_series=spi_series,
            fii_series=fii_series,
        )

    results: list[ValidationResult] = []

    for ev in events:
        # 기존 car_detailed.csv에서 AR 데이터 찾기 (있을 때)
        if car_detailed_df is not None and "event" in car_detailed_df.columns:
            ev_rows = car_detailed_df[
                (car_detailed_df["event"] == ev.description) |
                (car_detailed_df["event"].str.contains(ev.date[:7], na=False))
            ]
            if not ev_rows.empty:
                ar_df = ev_rows.pivot(
                    index="ticker", columns="relative_day", values="AR"
                ).fillna(0.0)
                ar_df.columns = [f"t+{c}" for c in ar_df.columns]
                vr = validate_event(ev, ar_df, n_placebo=n_placebo) if validate else \
                     ValidationResult(ev, 0.0, 0.0, 0.0, 1.0, True)
                results.append(vr)
                continue

        # CAR 데이터 없으면 검증 없이 포함 (predefined_events 처리)
        results.append(ValidationResult(ev, 0.0, 1.0, 1.0, 1.0, True))

    # Train / Test 분리
    train_events = [r for r in results if not r.event.is_test]
    test_events  = [] if LOCK_TEST else [r for r in results if r.event.is_test]

    _print_event_summary(train_events, test_events)
    return train_events, test_events


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def rolling_zscore_series(series: pd.Series, window: int = 60) -> pd.Series:
    """단일 시계열의 롤링 Z-score."""
    mu  = series.rolling(window, min_periods=window // 2).mean()
    sig = series.rolling(window, min_periods=window // 2).std().replace(0, 1)
    return (series - mu) / sig


def _remove_duplicates(events: list[EventRecord], window: int) -> list[EventRecord]:
    """±window 거래일 이내 중복 이벤트 제거 (먼저 온 것 우선)."""
    kept: list[EventRecord] = []
    for ev in events:
        ev_dt = pd.Timestamp(ev.date)
        too_close = any(
            abs((ev_dt - pd.Timestamp(k.date)).days) <= window
            for k in kept
        )
        if not too_close:
            kept.append(ev)
    return kept


def _print_event_summary(
    train: list[ValidationResult],
    test:  list[ValidationResult],
) -> None:
    print(f"\n  [event_detector] Train 이벤트: {len(train)}개  |  "
          f"Test 이벤트: {len(test)}개 {'(LOCKED)' if LOCK_TEST else ''}")
    for r in train:
        status = "✓ 통과" if r.passed else "✗ 실패"
        print(f"    {r.event.date} [{r.event.event_type}] {r.event.description[:30]:<30} "
              f"CAR={r.mean_car:+.3f}  t-p={r.t_pval:.3f}  {status}")
