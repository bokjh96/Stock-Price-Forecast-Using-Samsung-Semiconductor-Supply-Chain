# ============================================================
# Script : 06e_tier2_event_detection.py
# Input  : data/processed/returns_df.pkl
#          data/processed/derived_indices.csv
#          data/processed/meta_df.pkl
# Output : data/processed/tier2_event_dates.csv
#            columns: date, event_type, trigger_company, trigger_return, signal_count
#          data/processed/tier2_event_meta.json
#
# 역할   : Tier 2 협력사 기반 이벤트 날짜 탐지 모듈 (Bottom-up 구조)
#          t=0 = Tier 2 협력사에서 유의미한 충격이 발생한 날
#
# 이벤트 종류:
#   tier2_positive : 개별 Tier2 수익률 > μ + K×σ   (공급망 급등 충격)
#   tier2_negative : 개별 Tier2 수익률 < μ - K×σ   (공급망 급락 충격)
#   spi_stress     : SPI > μ_SPI + 1.5×σ_SPI      (공급망 압박 강화)
#   spi_relief     : SPI < μ_SPI - 1.5×σ_SPI      (공급망 압박 완화)
#
# 동일 날짜 복수 기업 신호 시 처리:
#   가장 큰 절대 수익률 기업을 trigger_company로 선정 (선택 1 적용)
# ============================================================

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

LOOKBACK              = 20    # Tier 2 rolling 통계 윈도우 (거래일)
SPI_LOOKBACK          = 60    # SPI rolling 윈도우 (집계 지수이므로 더 긴 윈도우)
SPI_SIGMA_MULT        = 1.5   # SPI 임계치 배수
MIN_EVENT_GAP         = 5     # 이전 이벤트 이후 최소 거래일 간격 (CAR window overlap 방지)

# ── 이벤트 품질 필터 (신호 대 노이즈 개선) ──────────────────────
# 기존 문제: K=0.5σ는 98.8%의 날이 raw 이벤트. gap 필터만으로는
#           "처음 걸리는 날" 무작위 선택이라 신호 quality 없음.
# 개선: 수익률 + 거래량 AND 조건 + 동시 충격 기업 수 임계
VOL_ZSCORE_THRESHOLD  = 1.0   # 거래량 log-return이 20일 rolling 평균 + 1σ 초과 (AND 조건)
MIN_SIGNALS           = 5     # 동시에 조건을 만족하는 최소 Tier2 기업 수 (섹터 이벤트 선별)


def _load_optimal_k() -> float:
    """k_selection_result.json에서 최적 K 로드. 없으면 환경변수 → 기본값 1.0.

    AND 조건(거래량 + min_signals) 활성 시 K_MIN_WITH_QUALITY_FILTER=1.0 하한 적용.
    k_selection은 단일 수익률 임계만 평가했으므로 품질 필터 조합에서 재보정 필요.
    """
    K_MIN_WITH_QUALITY_FILTER = 1.0  # vol AND + min_signals 조합 시 최소 의미 있는 K

    k_path = PROCESSED / "k_selection_result.json"
    if k_path.exists():
        with open(k_path, encoding="utf-8") as f:
            data = json.load(f)
        k_raw = float(data.get("optimal_k", 1.0))
        k = max(k_raw, K_MIN_WITH_QUALITY_FILTER)
        if k != k_raw:
            print(f"[06e] k_selection K={k_raw} → AND 조건 하한 적용 K={k}")
        else:
            print(f"[06e] k_selection_result.json에서 K={k} 로드")
        return k
    env_k = os.environ.get("TIER2_K")
    if env_k:
        return float(env_k)
    return 1.0


K_DEFAULT = _load_optimal_k()


# ─────────────────────────────────────────────────────────────
# Tier 2 개별 충격 탐지
# ─────────────────────────────────────────────────────────────

def detect_tier2_events(
    tier2_returns: pd.DataFrame,
    tier2_volumes: pd.DataFrame | None = None,
    K: float = K_DEFAULT,
    vol_z_threshold: float = VOL_ZSCORE_THRESHOLD,
    min_signals: int = MIN_SIGNALS,
) -> pd.DataFrame:
    """
    각 Tier 2 기업의 rolling 통계 기반 양방향 충격 탐지.

    품질 필터 (AND 조건):
      ① 수익률 조건: abs(ret) > μ ± K×σ  (rolling 20일)
      ② 거래량 조건: vol_log_ret의 z-score > vol_z_threshold (rolling 20일)
      ③ 동시 신호 조건: 조건 ①②를 동시에 만족하는 기업 수 ≥ min_signals

    ③이 핵심: 개별 기업 노이즈가 아닌 섹터 전반 충격만 선별.
    동일 날짜 복수 신호 시 절대 수익률이 가장 큰 기업을 trigger로 선정.

    Returns DataFrame: date, event_type, trigger_company, trigger_return, signal_count
    """
    by_date: dict[pd.Timestamp, list[dict]] = {}

    for col in tier2_returns.columns:
        s         = tier2_returns[col].dropna()
        roll_mean = s.rolling(LOOKBACK).mean()
        roll_std  = s.rolling(LOOKBACK).std()
        upper     = roll_mean + K * roll_std
        lower     = roll_mean - K * roll_std

        # 거래량 surge 신호 계산 (AND 조건)
        vol_surge = pd.Series(True, index=s.index)
        if tier2_volumes is not None:
            vcol = f"vol_{col.replace('t2_', '')}"
            if vcol in tier2_volumes.columns:
                v    = tier2_volumes[vcol].reindex(s.index)
                v_m  = v.rolling(LOOKBACK).mean()
                v_s  = v.rolling(LOOKBACK).std().replace(0, np.nan)
                v_z  = (v - v_m) / v_s
                vol_surge = v_z.fillna(0) > vol_z_threshold

        ret_up   = s > upper
        ret_down = s < lower

        for date in s.index[ret_up & vol_surge]:
            by_date.setdefault(date, []).append({
                "event_type":      "tier2_positive",
                "trigger_company": col,
                "trigger_return":  float(s.loc[date]),
            })
        for date in s.index[ret_down & vol_surge]:
            by_date.setdefault(date, []).append({
                "event_type":      "tier2_negative",
                "trigger_company": col,
                "trigger_return":  float(s.loc[date]),
            })

    # 동시 신호 수 임계 필터 (min_signals): 섹터 이벤트만 통과
    by_date = {d: sigs for d, sigs in by_date.items() if len(sigs) >= min_signals}

    # 날짜별 대표 신호 선정: 절대 수익률 최대 기업
    records = []
    for date, signals in sorted(by_date.items()):
        best = max(signals, key=lambda x: abs(x["trigger_return"]))
        records.append({
            "date":             date,
            "event_type":       best["event_type"],
            "trigger_company":  best["trigger_company"],
            "trigger_return":   round(best["trigger_return"], 6),
            "signal_count":     len(signals),
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
# SPI 기반 이벤트 탐지
# ─────────────────────────────────────────────────────────────

def detect_spi_events(spi: pd.Series) -> pd.DataFrame:
    """
    SPI 집계 지수 기반 양방향 이벤트 탐지.
    SPI는 이미 Tier 2 집계 신호를 반영하므로 tier2 개별 이벤트의 보완 관계.

    Returns DataFrame: date, event_type, trigger_company, trigger_return, signal_count
    """
    roll_mean = spi.rolling(SPI_LOOKBACK).mean()
    roll_std  = spi.rolling(SPI_LOOKBACK).std()
    upper     = roll_mean + SPI_SIGMA_MULT * roll_std
    lower     = roll_mean - SPI_SIGMA_MULT * roll_std

    records = []
    for date in spi.index[spi > upper]:
        records.append({
            "date":             date,
            "event_type":       "spi_stress",
            "trigger_company":  "SPI",
            "trigger_return":   round(float(spi.loc[date]), 6),
            "signal_count":     1,
        })
    for date in spi.index[spi < lower]:
        records.append({
            "date":             date,
            "event_type":       "spi_relief",
            "trigger_company":  "SPI",
            "trigger_return":   round(float(spi.loc[date]), 6),
            "signal_count":     1,
        })

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
# 이벤트 병합 + 중복 처리
# ─────────────────────────────────────────────────────────────

_TYPE_PRIORITY = ["tier2_positive", "tier2_negative", "spi_stress", "spi_relief"]


def _priority(etype: str) -> int:
    try:
        return _TYPE_PRIORITY.index(etype)
    except ValueError:
        return len(_TYPE_PRIORITY)


def merge_and_filter(
    tier2_df: pd.DataFrame,
    spi_df: pd.DataFrame,
    min_gap: int = MIN_EVENT_GAP,
) -> pd.DataFrame:
    """
    Tier2 개별 이벤트와 SPI 이벤트를 날짜 기준으로 병합.
    동일 날짜 충돌 시 Tier2 개별 이벤트를 우선 사용.
    min_gap 거래일 미만 간격 이벤트 제거 (CAR window overlap 방지).
    """
    # 두 DataFrame 합치기
    if tier2_df.empty and spi_df.empty:
        return pd.DataFrame(columns=["date", "event_type",
                                     "trigger_company", "trigger_return", "signal_count"])

    frames = [df for df in [tier2_df, spi_df] if not df.empty]
    combined = pd.concat(frames, ignore_index=True).sort_values("date")

    # 동일 날짜 중복 제거: tier2 개별 > SPI (우선순위 낮을수록 먼저)
    combined["_pri"] = combined["event_type"].map(_priority)
    combined = (combined
                .sort_values(["date", "_pri"])
                .drop_duplicates(subset=["date"], keep="first")
                .drop(columns=["_pri"])
                .reset_index(drop=True))

    # 최소 간격 필터
    if min_gap > 0:
        keep = []
        last_date = None
        for _, row in combined.iterrows():
            if last_date is None or (row["date"] - last_date).days >= min_gap:
                keep.append(True)
                last_date = row["date"]
            else:
                keep.append(False)
        combined = combined[keep].reset_index(drop=True)

    return combined


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run(K: float = K_DEFAULT) -> pd.DataFrame:
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")

    # Tier 2 수익률 + 거래량 컬럼 추출
    tier2_codes    = meta_df.loc[meta_df["tier"] == 2, "종목코드"].dropna().tolist()
    tier2_ret_cols = [f"t2_{c}" for c in tier2_codes if f"t2_{c}" in returns_df.columns]
    tier2_vol_cols = [f"vol_{c}" for c in tier2_codes if f"vol_{c}" in returns_df.columns]
    tier2_returns  = returns_df[tier2_ret_cols]
    tier2_volumes  = returns_df[tier2_vol_cols] if tier2_vol_cols else None

    n_with_vol = len(tier2_vol_cols)
    print(f"[06e] Tier 2 기업 수: {len(tier2_ret_cols)}  거래량 데이터: {n_with_vol}개")
    print(f"[06e] K={K}  vol_z_threshold={VOL_ZSCORE_THRESHOLD}  min_signals={MIN_SIGNALS}")

    # Tier 2 개별 충격 이벤트 탐지 (거래량 AND + 동시 신호 수 필터 포함)
    tier2_df = detect_tier2_events(
        tier2_returns, tier2_volumes, K,
        vol_z_threshold=VOL_ZSCORE_THRESHOLD,
        min_signals=MIN_SIGNALS,
    )
    print(f"[06e] Tier2 개별 이벤트 (gap 필터 전): {len(tier2_df)}건")

    # SPI 이벤트 탐지
    spi = derived_df["spi"] if "spi" in derived_df.columns else pd.Series(dtype=float)
    spi_df = pd.DataFrame()
    if not spi.empty:
        spi_aligned = spi.reindex(returns_df.index)
        spi_df = detect_spi_events(spi_aligned.dropna())
        print(f"[06e] SPI 이벤트: {len(spi_df)}건")

    # 병합 + 최소 간격 필터
    before_merge = len(tier2_df) + len(spi_df)
    event_df = merge_and_filter(tier2_df, spi_df, min_gap=MIN_EVENT_GAP)
    print(f"[06e] 병합 후: {before_merge} → {len(event_df)}건 "
          f"(동일날짜 중복 제거 + {MIN_EVENT_GAP}일 gap 필터)")

    # 이벤트 타입별 분포
    if not event_df.empty:
        type_counts = event_df["event_type"].value_counts().to_dict()
        t2_pos = type_counts.get("tier2_positive", 0)
        t2_neg = type_counts.get("tier2_negative", 0)
        spi_st = type_counts.get("spi_stress", 0)
        spi_re = type_counts.get("spi_relief", 0)
        date_range = f"{event_df['date'].min().year}~{event_df['date'].max().year}"
        density    = len(event_df) / max((event_df["date"].max() - event_df["date"].min()).days / 365, 1)

        print(f"[06e] Tier 2 이벤트 탐지 완료")
        print(f"[06e] 총 이벤트 수: {len(event_df)}개")
        print(f"[06e] tier2_positive: {t2_pos}개 / tier2_negative: {t2_neg}개")
        print(f"[06e] spi_stress: {spi_st}개 / spi_relief: {spi_re}개")
        print(f"[06e] 이벤트 밀도: {density:.1f}개/년 ({date_range} 기준)")

        if len(event_df) < 200:
            print(f"[WARN][06e] 이벤트 수 {len(event_df)}개 < 200 → K 값 조정 권장")

    # 저장
    event_df.to_csv(PROCESSED / "tier2_event_dates.csv",
                    index=False, encoding="utf-8-sig")

    meta = {
        "total_events":       int(len(event_df)),
        "type_distribution":  {str(k): int(v) for k, v in
                               event_df["event_type"].value_counts().items()} if not event_df.empty else {},
        "K":                  float(K),
        "lookback_window":    LOOKBACK,
        "spi_lookback":       SPI_LOOKBACK,
        "min_event_gap":      MIN_EVENT_GAP,
        "analysis_period":    f"{event_df['date'].min().strftime('%Y-%m-%d') if not event_df.empty else 'N/A'}"
                              f"~{event_df['date'].max().strftime('%Y-%m-%d') if not event_df.empty else 'N/A'}",
    }
    with open(PROCESSED / "tier2_event_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[06e] tier2_event_dates.csv, tier2_event_meta.json 저장 완료")
    return event_df


if __name__ == "__main__":
    run()
    print("[06e] 완료 → data/processed/tier2_event_dates.csv 확인")
