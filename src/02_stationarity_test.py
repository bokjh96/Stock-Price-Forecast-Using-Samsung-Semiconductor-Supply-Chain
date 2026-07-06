# ============================================================
# Script : 02_stationarity_test.py
# Input  : data/processed/clean_df.pkl
# Output : data/processed/stationary_df.pkl
#          data/processed/stationarity_results.csv
# Note   : t=0 기준 = Tier 2 Up-day / SPI 임계치 돌파
#          X는 t-1 데이터만 사용 (Data Leakage 방지)
#          Granger 검정은 정상 시계열에서만 유효.
# ============================================================

from __future__ import annotations

from enum import Enum, auto
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from tqdm import tqdm

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
MIN_OBS = 30

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# 컬럼 종류 분류
# ─────────────────────────────────────────────────────────────

class ColKind(Enum):
    INSUFFICIENT = auto()   # 유효 관측치 < MIN_OBS (전체 NaN 포함)
    BINARY       = auto()   # {0, 1}만 존재하는 더미 변수 — 정상으로 간주
    NUMERIC      = auto()   # 일반 연속형 수치 시계열


def classify(series: pd.Series) -> ColKind:
    valid = series.dropna()
    if len(valid) < MIN_OBS:
        return ColKind.INSUFFICIENT
    unique_vals = set(valid.unique())
    if unique_vals <= {0.0, 1.0}:
        return ColKind.BINARY
    return ColKind.NUMERIC


# ─────────────────────────────────────────────────────────────
# ADF + KPSS 정상성 검정
# ─────────────────────────────────────────────────────────────

def _run_adf(s: pd.Series) -> float:
    try:
        _, p, *_ = adfuller(s, autolag="AIC")
        return round(float(p), 4)
    except Exception:
        return np.nan


def _run_kpss(s: pd.Series) -> float:
    try:
        _, p, *_ = kpss(s, regression="c", nlags="auto")
        return round(float(p), 4)
    except Exception:
        return np.nan


def _is_stationary(adf_p: float, kpss_p: float) -> bool:
    if np.isnan(adf_p) or np.isnan(kpss_p):
        return False
    return (adf_p < 0.05) and (kpss_p > 0.05)


def test_stationarity(series: pd.Series) -> dict:
    """ADF + KPSS 검정. 정상 판단: ADF p < 0.05 AND KPSS p > 0.05."""
    s = series.dropna()
    if len(s) < MIN_OBS:
        return {"adf_p": np.nan, "kpss_p": np.nan, "is_stationary": False}

    adf_p  = _run_adf(s)
    kpss_p = _run_kpss(s)
    return {
        "adf_p":         adf_p,
        "kpss_p":        kpss_p,
        "is_stationary": _is_stationary(adf_p, kpss_p),
    }


# ─────────────────────────────────────────────────────────────
# 컬럼 종류별 처리
# ─────────────────────────────────────────────────────────────

def _handle_insufficient(col: str) -> dict:
    """유효 관측치가 너무 적거나 전부 NaN인 컬럼."""
    return {
        "column":       col,
        "kind":         "insufficient",
        "diff_order":   0,
        "is_stationary": False,
        "adf_p": np.nan, "kpss_p": np.nan,
    }


def _handle_binary(col: str) -> dict:
    """이진 더미 변수 — 차분 없이 정상으로 처리."""
    return {
        "column":        col,
        "kind":          "binary",
        "diff_order":    0,
        "is_stationary": True,
        "adf_p": np.nan, "kpss_p": np.nan,
    }


def _handle_numeric(col: str, series: pd.Series) -> tuple[dict, pd.Series]:
    """
    연속형 수치: 원시 → 1차 차분 → 2차 차분 순으로 검정.
    반환: (결과 dict, 정상화된 시리즈)
    """
    base = test_stationarity(series)
    info = {
        "column":     col,
        "kind":       "numeric",
        "diff_order": 0,
        "adf_p":      base["adf_p"],
        "kpss_p":     base["kpss_p"],
        "is_stationary": base["is_stationary"],
    }

    if base["is_stationary"]:
        return info, series

    diff1 = series.diff()
    res1  = test_stationarity(diff1)
    if res1["is_stationary"]:
        info.update({
            "diff_order":    1,
            "adf_p_after":   res1["adf_p"],
            "kpss_p_after":  res1["kpss_p"],
            "is_stationary": True,
        })
        return info, diff1

    diff2 = series.diff().diff()
    res2  = test_stationarity(diff2)
    info.update({
        "diff_order":    2,
        "adf_p_after":   res2["adf_p"],
        "kpss_p_after":  res2["kpss_p"],
        "is_stationary": res2["is_stationary"],
    })
    return info, diff2


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_df     = pd.read_pickle(PROCESSED / "clean_df.pkl")
    numeric_cols = clean_df.select_dtypes(include=[np.number]).columns.tolist()

    results      = []
    stationary_df = clean_df.copy()

    for col in tqdm(numeric_cols, desc="정상성 검정"):
        kind = classify(clean_df[col])

        if kind is ColKind.INSUFFICIENT:
            results.append(_handle_insufficient(col))

        elif kind is ColKind.BINARY:
            results.append(_handle_binary(col))

        else:
            info, transformed = _handle_numeric(col, clean_df[col])
            stationary_df[col] = transformed
            results.append(info)

    result_df = pd.DataFrame(results)

    stationary_df.to_pickle(PROCESSED / "stationary_df.pkl")
    result_df.to_csv(PROCESSED / "stationarity_results.csv", index=False, encoding="utf-8-sig")

    _print_summary(result_df)
    return stationary_df, result_df


def _print_summary(result_df: pd.DataFrame) -> None:
    n_total        = len(result_df)
    n_insufficient = (result_df["kind"] == "insufficient").sum()
    n_binary       = (result_df["kind"] == "binary").sum()
    n_orig_stat    = ((result_df["kind"] == "numeric") & (result_df["diff_order"] == 0) & result_df["is_stationary"]).sum()
    n_diff1        = (result_df["diff_order"] == 1).sum()
    n_diff2        = (result_df["diff_order"] == 2).sum()
    n_problem      = (~result_df["is_stationary"] & (result_df["kind"] == "numeric")).sum()

    print(f"[02] 전체 컬럼         : {n_total}")
    print(f"[02] 데이터 부족 제외  : {n_insufficient}개 → kind=insufficient")
    print(f"[02] 이진 더미 (정상)  : {n_binary}개")
    print(f"[02] 원래 정상         : {n_orig_stat}")
    print(f"[02] 1차 차분 후 정상  : {n_diff1}")
    print(f"[02] 2차 차분 후 정상  : {n_diff2}")
    if n_problem > 0:
        bad_cols = result_df[~result_df["is_stationary"] & (result_df["kind"] == "numeric")]["column"].tolist()
        print(f"[02] 여전히 비정상     : {n_problem}개 → {bad_cols}")


if __name__ == "__main__":
    run()
    print("[02] 완료 → data/processed/stationary_df.pkl 확인")
