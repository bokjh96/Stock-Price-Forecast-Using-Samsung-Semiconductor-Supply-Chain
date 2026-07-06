"""
pipeline/feature_builder_v8.py — v8 노드 피처 빌더

19개 피처 계산:
  (1~3)   가격·수익률: log_ret, vol_20d, vol_ratio
  (4~6)   기술 지표:   RSI_14, MACD_hist, BB_pos
  (7~10)  수급 지표:   foreign_z, inst_z, short_ratio, short_ban_flag
  (11~16) 산업·매크로: dram_ret, sector_ret, semi_bb, fx_ret, VIX_level, rate_level
  (17~19) 파생 지수:  KSM, SPI, FII

short_ban_flag: 공매도 금지 기간 중이면 1, 아니면 0.
  → 제도적 0(규제)과 실제 0(공매도 잔고 없음)을 모델이 구분할 수 있게 함.

t-1 Leakage 규칙: 모든 피처는 event_date 이전 데이터만 사용.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    NODE_FEAT_COLS_V8,
    TICKER_TO_TIER,
    SHORT_BAN_PERIODS,
    SPI_WEIGHTS,
    KSM_WEIGHTS,
)
from pipeline.data_collector import RawDataBundle, rolling_zscore

__all__ = ["FeatureSnapshotV8", "build_snapshot_v8", "build_feature_series_v8"]


# ── 결과 컨테이너 ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeatureSnapshotV8:
    """이벤트 1개에 대한 t-1 노드 피처 스냅샷."""
    features:    pd.DataFrame  # index=ticker, columns=NODE_FEAT_COLS_V8 (z-score 정규화)
    event_date:  str
    cutoff_date: str           # 실제 사용된 마지막 거래일 (< event_date)
    vol_20d_map: dict[str, float]  # ticker → σ(t-1) — 동적 τ(t) 계산용


# ── 메인 API ──────────────────────────────────────────────────────────────────

def build_snapshot_v8(
    bundle:     RawDataBundle,
    event_date: str,
    tickers:    list[str],
) -> FeatureSnapshotV8:
    """
    이벤트 D-Day에 대한 t-1 피처 스냅샷 생성.

    1. build_feature_series_v8()으로 전체 시계열 18개 피처 계산
    2. event_date 이전 마지막 거래일 값만 추출 (t-1 스냅샷)
    3. z-score 정규화

    Args:
        bundle:     collect_all()의 반환값
        event_date: 이벤트 날짜 (YYYY-MM-DD)
        tickers:    노드 순서 (config.TICKER_LIST)

    Returns:
        FeatureSnapshotV8
    """
    event_dt = pd.Timestamp(event_date)

    # 전체 시계열 피처 계산
    series_df = build_feature_series_v8(bundle)   # MultiIndex (date, ticker)

    # t-1 스냅샷: event_date 미만 행만
    pre = series_df[series_df.index.get_level_values("date") < event_dt]
    if pre.empty:
        raise ValueError(f"No data before {event_date}")

    cutoff = pre.index.get_level_values("date").max().strftime("%Y-%m-%d")

    # 각 티커의 가장 최근 행 추출
    snapshot = (
        pre.groupby(level="ticker")[NODE_FEAT_COLS_V8]
        .last()
        .reindex(tickers)
        .fillna(0.0)
    )

    # vol_20d 추출 (동적 τ(t) 계산용)
    vol_map: dict[str, float] = {}
    if "vol_20d" in snapshot.columns:
        for tkr in tickers:
            # vol_20d는 z-score 이전 원본값이 필요 → 별도로 추출
            mask = (
                (series_df.index.get_level_values("date") < event_dt) &
                (series_df.index.get_level_values("ticker") == tkr)
            )
            sub = series_df.loc[mask, "vol_20d"]
            vol_map[tkr] = float(sub.iloc[-1]) if not sub.empty else 0.008

    return FeatureSnapshotV8(
        features=_zscore(snapshot),
        event_date=event_date,
        cutoff_date=cutoff,
        vol_20d_map=vol_map,
    )


def build_feature_series_v8(bundle: RawDataBundle) -> pd.DataFrame:
    """
    전체 기간 18개 피처 시계열 계산 (MultiIndex: date × ticker).

    build_snapshot_v8()의 내부 함수.
    캐싱 목적으로 직접 호출 가능.
    """
    node = bundle.node_raw.copy()
    node["date"] = pd.to_datetime(node["date"])

    parts: list[pd.DataFrame] = []

    for ticker, grp in node.groupby("ticker"):
        grp = grp.set_index("date").sort_index()
        feat = _compute_node_features(grp, ticker, bundle)
        feat.index = pd.MultiIndex.from_tuples(
            [(d, ticker) for d in feat.index], names=["date", "ticker"]
        )
        parts.append(feat)

    if not parts:
        raise ValueError("node_raw 데이터가 없습니다.")

    return pd.concat(parts).sort_index()


# ── 노드별 피처 계산 ──────────────────────────────────────────────────────────

def _compute_node_features(
    grp:    pd.DataFrame,
    ticker: str,
    bundle: RawDataBundle,
) -> pd.DataFrame:
    """
    단일 ticker의 전체 기간 피처 시계열 계산.

    grp: date-indexed DataFrame from node_raw (one ticker)
    """
    out = pd.DataFrame(index=grp.index)

    # ── (1) log_ret ───────────────────────────────────────────────────────────
    if "로그수익률" in grp.columns:
        out["log_ret"] = grp["로그수익률"].shift(1)
    elif "종가" in grp.columns:
        out["log_ret"] = np.log(grp["종가"] / grp["종가"].shift(1)).shift(1)
    else:
        out["log_ret"] = 0.0

    # ── (2) vol_20d ───────────────────────────────────────────────────────────
    if "변동성_20일" in grp.columns:
        out["vol_20d"] = grp["변동성_20일"].shift(1)
    elif "log_ret" in out.columns:
        out["vol_20d"] = out["log_ret"].rolling(20).std()
    else:
        out["vol_20d"] = 0.008

    # ── (3) vol_ratio — 거래량 / 20일 평균거래량 ─────────────────────────────
    if "거래량증가율" in grp.columns:
        # 기존 컬럼이 이미 vol_ratio 개념 (비율)
        out["vol_ratio"] = grp["거래량증가율"].shift(1).clip(-5, 5)
    elif "거래량" in grp.columns:
        vol = grp["거래량"]
        vol_ma = vol.rolling(20, min_periods=5).mean().replace(0, np.nan)
        out["vol_ratio"] = (vol / vol_ma).shift(1).clip(0, 10)
    else:
        out["vol_ratio"] = 1.0

    # ── (4) RSI_14 ────────────────────────────────────────────────────────────
    if "RSI" in grp.columns:
        out["RSI_14"] = (grp["RSI"].shift(1) / 100.0)  # 0~1 정규화
    else:
        close = grp.get("종가", pd.Series(dtype=float))
        out["RSI_14"] = _calc_rsi(close, 14).shift(1) / 100.0

    # ── (5) MACD_hist ─────────────────────────────────────────────────────────
    close_col = grp.get("종가", pd.Series(0.0, index=grp.index))
    out["MACD_hist"] = _calc_macd_hist(close_col).shift(1)

    # ── (6) BB_pos = (Close - 하단) / (상단 - 하단) ─────────────────────────
    if "BB_상단" in grp.columns and "BB_하단" in grp.columns:
        band_width = (grp["BB_상단"] - grp["BB_하단"]).replace(0, np.nan)
        if "종가" in grp.columns:
            bb_pos = (grp["종가"] - grp["BB_하단"]) / band_width
        else:
            bb_pos = pd.Series(0.5, index=grp.index)
        out["BB_pos"] = bb_pos.shift(1).clip(-0.5, 1.5)
    else:
        close_s = grp.get("종가", pd.Series(0.0, index=grp.index))
        ma20 = close_s.rolling(20).mean()
        std20 = close_s.rolling(20).std().replace(0, np.nan)
        band_width = 4 * std20
        out["BB_pos"] = ((close_s - (ma20 - 2 * std20)) / band_width).shift(1).clip(-0.5, 1.5)

    # ── (7) foreign_z ─────────────────────────────────────────────────────────
    if "외국인순매수_Z" in grp.columns:
        out["foreign_z"] = grp["외국인순매수_Z"].shift(1)
    elif "외국인순매수" in grp.columns:
        out["foreign_z"] = rolling_zscore(grp["외국인순매수"], 60).shift(1)
    else:
        out["foreign_z"] = 0.0

    # ── (8) inst_z ────────────────────────────────────────────────────────────
    if "기관순매수" in grp.columns:
        out["inst_z"] = rolling_zscore(grp["기관순매수"], 60).shift(1)
    else:
        out["inst_z"] = 0.0

    # ── (9~10) short_ratio + short_ban_flag ──────────────────────────────────
    # short_ratio: 공매도 잔량 비율 (별도 CSV 없으면 0)
    # short_ban_flag: 공매도 금지 기간이면 1, 아니면 0 — 제도적 0과 실제 0 구분
    out["short_ratio"]    = 0.0
    out["short_ban_flag"] = 0.0
    out = _apply_short_ban_features(out)

    # ── (10~15) 매크로 피처 병합 ─────────────────────────────────────────────
    out = _merge_macro(out, bundle, ticker)

    # ── (16~18) 파생 지수 ─────────────────────────────────────────────────────
    out["KSM"] = _calc_ksm(out, bundle)
    out["SPI"] = _calc_spi(out, bundle)
    out["FII"] = out["foreign_z"] - 0.5 * out["short_ratio"]

    # 최종 컬럼 정렬
    for col in NODE_FEAT_COLS_V8:
        if col not in out.columns:
            out[col] = 0.0

    return out[NODE_FEAT_COLS_V8].replace([np.inf, -np.inf], 0.0).fillna(0.0)


# ── 매크로 피처 병합 ──────────────────────────────────────────────────────────

def _merge_macro(
    out:    pd.DataFrame,
    bundle: RawDataBundle,
    ticker: str,
) -> pd.DataFrame:
    """매크로/산업 피처를 out DataFrame에 병합."""

    # ── (10) dram_ret ─────────────────────────────────────────────────────────
    if not bundle.dram.empty and "dram_close" in bundle.dram.columns:
        dram_ret = np.log(bundle.dram["dram_close"] / bundle.dram["dram_close"].shift(1))
        out["dram_ret"] = dram_ret.reindex(out.index, method="ffill").shift(1)
    else:
        out["dram_ret"] = 0.0

    # ── (11) sector_ret ───────────────────────────────────────────────────────
    if not bundle.sector.empty and "sector_ret" in bundle.sector.columns:
        out["sector_ret"] = bundle.sector["sector_ret"].reindex(out.index, method="ffill").shift(1)
    else:
        out["sector_ret"] = 0.0

    # ── (12) semi_bb ──────────────────────────────────────────────────────────
    if not bundle.semi_bb.empty and "bb_ratio" in bundle.semi_bb.columns:
        bb = bundle.semi_bb["bb_ratio"].reindex(out.index, method="ffill").shift(1)
        out["semi_bb"] = (bb - 1.0).clip(-2, 2)   # 1.0 기준으로 중앙화
    else:
        out["semi_bb"] = 0.0

    # ── (13) fx_ret ───────────────────────────────────────────────────────────
    if not bundle.macro.empty and "USD_KRW_ret" in bundle.macro.columns:
        out["fx_ret"] = bundle.macro["USD_KRW_ret"].reindex(out.index, method="ffill").shift(1)
    else:
        out["fx_ret"] = 0.0

    # ── (14) VIX_level ────────────────────────────────────────────────────────
    if not bundle.macro.empty and "VIX_level" in bundle.macro.columns:
        # VIX 수준값 그대로 사용 (log 변환하지 않음 — threshold 효과 보존)
        out["VIX_level"] = bundle.macro["VIX_level"].reindex(out.index, method="ffill").shift(1)
    else:
        out["VIX_level"] = 20.0   # 시장 안정 기본값

    # ── (15) rate_level ───────────────────────────────────────────────────────
    if not bundle.macro.empty and "rate_level" in bundle.macro.columns:
        out["rate_level"] = bundle.macro["rate_level"].reindex(out.index, method="ffill").shift(1)
    else:
        out["rate_level"] = 0.03   # 3% 기본값

    return out


# ── 파생 지수 계산 ────────────────────────────────────────────────────────────

def _calc_ksm(out: pd.DataFrame, bundle: RawDataBundle) -> pd.Series:
    """
    KSM = 0.3·SOX(t-2) + 0.5·KOSPI반도체(t-1) - 0.2·환율변화율(t-1)

    SOX는 t-2 사용 (미국→한국 1거래일 시차 보정).
    """
    sox_ret = pd.Series(0.0, index=out.index)
    if not bundle.macro.empty and "SOX_ret" in bundle.macro.columns:
        sox_ret = bundle.macro["SOX_ret"].reindex(out.index, method="ffill").shift(2)

    ksm = (
        KSM_WEIGHTS["sox_lag2"]   * sox_ret +
        KSM_WEIGHTS["sector_ret"] * out.get("sector_ret", pd.Series(0.0, index=out.index)) +
        KSM_WEIGHTS["neg_fx_ret"] * (-1) * out.get("fx_ret", pd.Series(0.0, index=out.index))
    )
    return ksm.fillna(0.0)


def _calc_spi(out: pd.DataFrame, bundle: RawDataBundle) -> pd.Series:
    """
    SPI = 0.4·Z(Δdram) + 0.2·Z(Δnand) + 0.2·Z(Δwafer) + 0.2·Z(Δneon)

    각 항목: 60일 롤링 Z-score 정규화 후 가중합.
    """
    weights = SPI_WEIGHTS
    spi = pd.Series(0.0, index=out.index)

    if bundle.dram.empty:
        return spi

    col_map = {
        "dram_ret":  "dram_close",
        "nand_ret":  "nand_close",
        "wafer_ret": "wafer_close",
        "neon_ret":  "neon_close",
    }

    for key, col in col_map.items():
        w = weights.get(key, 0.0)
        if col in bundle.dram.columns and w > 0:
            price_ret = np.log(bundle.dram[col] / bundle.dram[col].shift(1))
            z = rolling_zscore(price_ret, 60).reindex(out.index, method="ffill").shift(1)
            spi += w * z.fillna(0.0)

    return spi


# ── 보조 함수 ─────────────────────────────────────────────────────────────────

def _calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI (0~100)."""
    delta = series.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _calc_macd_hist(series: pd.Series) -> pd.Series:
    """MACD 히스토그램 (MACD선 - Signal선)."""
    ema12  = series.ewm(span=12, adjust=False).mean()
    ema26  = series.ewm(span=26, adjust=False).mean()
    macd   = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return macd - signal


def _apply_short_ban_features(df: pd.DataFrame) -> pd.DataFrame:
    """공매도 금지 기간: short_ratio → 0, short_ban_flag → 1."""
    for ban_start, ban_end in SHORT_BAN_PERIODS:
        mask = (df.index >= ban_start) & (df.index <= ban_end)
        df.loc[mask, "short_ratio"]    = 0.0
        df.loc[mask, "short_ban_flag"] = 1.0
    return df


def _zscore(df: pd.DataFrame) -> pd.DataFrame:
    """피처별 독립 z-score 정규화 (std=0 컬럼은 skip)."""
    std = df.std().replace(0.0, 1.0)
    return (df - df.mean()) / std
