# ============================================================
# Script : 06_label_generation.py
# Input  : data/processed/tier2_event_dates.csv  (06e 산출물)
#          data/processed/returns_df.pkl
#          data/processed/derived_indices.csv
# Output : data/processed/event_dates.csv        (trigger_company 포함)
#          data/processed/car_values.csv          (date, event_type, CAR_5, CAR_20, CAR_60, sigma_t)
#          data/processed/labels.csv              (date, label, CAR_5 기반 3-class)
#
# [Bottom-up 구조]
#   t=0 이벤트 주체 : Tier 2 협력사 (06e에서 탐지)
#   CAR 측정 대상   : 삼성전자 (005930)
#   인과 방향       : Tier 2 → Tier 1 → 삼성전자
#
# leakage 주의사항:
#   - CAR 계산 시 삼성전자 t=0 당일 수익률 미포함 (t+1부터 시작)
#   - estimation window에 이벤트 전후 10일 overlap 없음
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

ESTIMATION_WINDOW = 250        # Market Model 추정 윈도우 (이벤트 -250일 ~ -10일)
HORIZONS          = [5, 20, 60]  # CAR 계산 horizon 목록
LOOKBACK          = 20         # 동적 임계치 rolling 윈도우 (KOSPI rolling std 기준)
K_DEFAULT         = 1.0        # 3-class 레이블 임계치 (σ 배수) — kospi_semi 특성상 1.0이 적절

print(f"[06] CAR horizons: {HORIZONS}  K_label={K_DEFAULT}")


# ─────────────────────────────────────────────────────────────
# Market Model → CAR (삼성전자 단일 종목)
# ─────────────────────────────────────────────────────────────

def compute_samsung_car(
    event_date: pd.Timestamp,
    samsung_ret: pd.Series,
    kospi_ret: pd.Series,
    horizon: int,
    est_window: int = ESTIMATION_WINDOW,
) -> float | None:
    """
    삼성전자 Market Model 기반 CAR 계산.

    1) 추정 윈도우: 이벤트 -250일 ~ -10일  (KOSPI → Samsung OLS)
    2) 이벤트 윈도우: t+1 ~ t+horizon  (leakage 방지: t=0 제외)
    3) CAR = Σ AR_t  (AR = actual - predicted)
    """
    if event_date not in samsung_ret.index:
        return None
    idx = samsung_ret.index.get_loc(event_date)

    # 추정 구간
    est_start = max(0, idx - est_window)
    est_end   = max(0, idx - 10)
    if est_end - est_start < 30:
        return None

    sam_est  = samsung_ret.iloc[est_start:est_end].values.reshape(-1, 1)
    kos_est  = kospi_ret.iloc[est_start:est_end].values.reshape(-1, 1)
    valid    = ~(np.isnan(sam_est.flatten()) | np.isnan(kos_est.flatten()))
    if valid.sum() < 30:
        return None

    model = LinearRegression()
    model.fit(kos_est[valid], sam_est[valid])

    # 이벤트 구간 (t+1부터 시작 — leakage 방지)
    ev_start = idx + 1
    ev_end   = min(idx + horizon + 1, len(samsung_ret))
    if ev_end <= ev_start:
        return None

    sam_ev = samsung_ret.iloc[ev_start:ev_end].values.reshape(-1, 1)
    kos_ev = kospi_ret.iloc[ev_start:ev_end].values.reshape(-1, 1)
    valid_ev = ~(np.isnan(sam_ev.flatten()) | np.isnan(kos_ev.flatten()))
    if valid_ev.sum() == 0:
        return None

    ar = sam_ev[valid_ev].flatten() - model.predict(kos_ev[valid_ev]).flatten()
    return float(ar.sum())


# ─────────────────────────────────────────────────────────────
# 3-class 레이블
# ─────────────────────────────────────────────────────────────

def assign_label(car: float, sigma_t: float, k: float = K_DEFAULT) -> int:
    """
    tau = k × σ_t  (KOSPI 20일 rolling std 기반 동적 임계치)
    2 = 삼성전자 상승 반응  (CAR > tau)
    1 = 무반응 (보합)       (|CAR| ≤ tau)
    0 = 삼성전자 하락 반응  (CAR < -tau)
    """
    tau = k * sigma_t
    if car > tau:
        return 2
    elif car < -tau:
        return 0
    return 1


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    # ── 입력 데이터 로드 ──────────────────────────────────────
    event_path = PROCESSED / "tier2_event_dates.csv"
    if not event_path.exists():
        raise FileNotFoundError(
            f"tier2_event_dates.csv 없음: {event_path}\n"
            "먼저 06e_tier2_event_detection.py를 실행하세요."
        )

    event_df   = pd.read_csv(event_path, parse_dates=["date"])
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    print(f"[06] 로드된 Tier 2 이벤트: {len(event_df)}건")

    # ── 삼성전자 & KOSPI 시계열 ───────────────────────────────
    samsung_col = "samsung"
    kospi_col   = next((c for c in ["kospi", "kospi_semi"] if c in returns_df.columns), None)

    samsung_ret = (returns_df[samsung_col]
                   if samsung_col in returns_df.columns
                   else pd.Series(dtype=float))
    kospi_ret   = (returns_df[kospi_col]
                   if kospi_col
                   else pd.Series(dtype=float, index=returns_df.index))

    if kospi_ret.empty:
        print("[06] KOSPI 수익률 없음 → 삼성전자 수익률 사용 (임시)")
        kospi_ret = samsung_ret.copy()

    # KOSPI 20일 rolling std (동적 레이블 임계치용)
    kospi_std = kospi_ret.rolling(LOOKBACK).std()
    # Phase 4.1: 폴백 중앙값을 Train 기간(2023 이전)으로 한정 — 미래 std 참조 차단
    _TRAIN_END_FOR_FALLBACK = pd.Timestamp("2023-01-01")
    _train_kospi_std = kospi_std[kospi_std.index < _TRAIN_END_FOR_FALLBACK].dropna()
    median_std = float(
        _train_kospi_std.median()
        if len(_train_kospi_std) > 0
        else kospi_std.dropna().median()
    )

    # ── 유효 이벤트 필터 (최대 horizon이 데이터 끝 초과 시 제외) ──
    max_horizon = max(HORIZONS)
    n_dates     = len(samsung_ret)
    valid_events = []
    for _, ev in event_df.iterrows():
        d = ev["date"]
        if d not in samsung_ret.index:
            continue
        idx_pos = samsung_ret.index.get_loc(d)
        if idx_pos + max_horizon < n_dates:
            valid_events.append(ev)

    print(f"[06] 유효 이벤트 (horizon={max_horizon}): {len(valid_events)}/{len(event_df)}건")
    if len(valid_events) < 50:
        print(f"[WARN][06] 유효 이벤트 부족 ({len(valid_events)}건) → 신뢰성 낮음")

    # ── CAR 계산 (h=5, 20, 60) ────────────────────────────────
    car_records   = []
    label_records = []

    for ev in valid_events:
        d = ev["date"]

        # 각 horizon별 CAR
        cars = {}
        for h in HORIZONS:
            car_h = compute_samsung_car(d, samsung_ret, kospi_ret, h)
            cars[f"CAR_{h}"] = car_h

        # CAR_5가 None이면 이벤트 제외
        if cars["CAR_5"] is None:
            continue

        sigma_t = float(kospi_std.get(d, np.nan))
        if np.isnan(sigma_t) or sigma_t == 0:
            sigma_t = median_std

        label = assign_label(cars["CAR_5"], sigma_t)

        car_records.append({
            "date":             d,
            "event_type":       ev["event_type"],
            "trigger_company":  ev.get("trigger_company", ""),
            "CAR_5":            round(cars["CAR_5"], 6),
            "CAR_20":           round(cars["CAR_20"], 6) if cars["CAR_20"] is not None else np.nan,
            "CAR_60":           round(cars["CAR_60"], 6) if cars["CAR_60"] is not None else np.nan,
            "sigma_t":          round(sigma_t, 6),
        })
        label_records.append({
            "date":             d,
            "event_type":       ev["event_type"],
            "trigger_company":  ev.get("trigger_company", ""),
            "CAR_5":            round(cars["CAR_5"], 6),
            "label":            label,
            "sigma_t":          round(sigma_t, 6),
            "tau":              round(K_DEFAULT * sigma_t, 6),
        })

    car_df   = pd.DataFrame(car_records)
    label_df = pd.DataFrame(label_records)

    # ── 저장 ─────────────────────────────────────────────────
    # event_dates.csv: trigger_company 포함
    event_out = event_df[event_df["date"].isin(car_df["date"])].copy()
    event_out.to_csv(PROCESSED / "event_dates.csv", index=False, encoding="utf-8-sig")

    car_df.to_csv(PROCESSED / "car_values.csv",  index=False, encoding="utf-8-sig")
    label_df.to_csv(PROCESSED / "labels.csv",    index=False, encoding="utf-8-sig")

    # ── 출력 요약 ─────────────────────────────────────────────
    if not label_df.empty:
        label_dist = label_df["label"].value_counts().sort_index().to_dict()
        type_dist  = label_df["event_type"].value_counts().to_dict()
        print(f"[06] 레이블 분포    : {label_dist}  (0=하락, 1=보합, 2=상승)")
        print(f"[06] event_type 분포: {type_dist}")
        print(f"[06] CAR_5 범위: [{car_df['CAR_5'].min():.4f}, {car_df['CAR_5'].max():.4f}]")
        if "CAR_20" in car_df.columns:
            valid_20 = car_df["CAR_20"].dropna()
            print(f"[06] CAR_20 범위: [{valid_20.min():.4f}, {valid_20.max():.4f}]  "
                  f"(유효 {len(valid_20)}건)")

    return event_df, car_df, label_df


if __name__ == "__main__":
    run()
    print("[06] 완료 → data/processed/car_values.csv / labels.csv 확인")
