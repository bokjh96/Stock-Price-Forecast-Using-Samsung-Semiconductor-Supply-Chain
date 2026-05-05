# ============================================================
# Script : 28_lag_analysis.py
# Input  : data/processed/path_features.pkl
#          data/processed/car_values.csv          (CAR_5, CAR_20, CAR_60)
#          data/processed/returns_df.pkl          (daily returns, "samsung")
#          data/processed/path_inference_posthbm.csv
# Output : data/processed/lag_analysis_result.json
#          data/processed/lag_analysis_detail.csv
#
# 목적  : "존재 → 시차 → 크기 → 안정성" 프레임의 시차(lag) 항목 완성
#
# 방법  : BH-유의 경로(posthbm) 8개를 대상으로
#         CAR_k (k = 5, 10, 20, 40, 60 거래일) 각각에
#         단변량 OLS(HAC 표준오차)를 실행한다.
#         |β|가 최대이고 p < P_THRESH 인 창을 peak_window로 정의.
#         peak_window 분포의 가중 평균 = 공급망 신호 반영 시차.
#
# 데이터 노트:
#   CAR_5 / CAR_20 / CAR_60 : car_values.csv (시장모형 초과수익률)
#   CAR_10 / CAR_40          : returns_df["samsung"] 누적 수익률 (원시)
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

WINDOWS        = [5, 10, 20, 40, 60]   # 분석할 forward return 창 (거래일)
POSTHBM_START  = pd.Timestamp("2023-07-01")
P_THRESH       = 0.10                  # peak 판정 기준 (탐색 목적으로 완화)
SIG_COL        = "significant_bh"      # BH 보정 유의 여부 컬럼


# ── 데이터 로드 ───────────────────────────────────────────────

def load_inputs() -> tuple:
    feat = pd.read_pickle(PROCESSED / "path_features.pkl")
    feat.index = pd.DatetimeIndex(feat.index)

    ret = pd.read_pickle(PROCESSED / "returns_df.pkl")
    ret.index = pd.DatetimeIndex(ret.index)

    inf = pd.read_csv(PROCESSED / "path_inference_posthbm.csv")

    return feat, ret["samsung"], inf


# ── CAR_K 계산 (원시 누적 수익률, 10·40일용) ──────────────────

def raw_car_k(event_dates: pd.DatetimeIndex, ret: pd.Series, k: int) -> np.ndarray:
    out = np.full(len(event_dates), np.nan)
    for i, date in enumerate(event_dates):
        pos = ret.index.get_indexer([date], method="pad")[0]
        if pos < 0 or pos + k >= len(ret):
            continue
        fwd = ret.iloc[pos + 1 : pos + k + 1].values
        out[i] = float(np.prod(1.0 + fwd) - 1.0)
    return out


# ── 단변량 OLS (HAC 표준오차, 시계열 자기상관 보정) ───────────

def ols_univariate(x: np.ndarray, y: np.ndarray) -> dict:
    mask = ~(np.isnan(x) | np.isnan(y))
    n = int(mask.sum())
    if n < 10:
        return {"beta": np.nan, "t": np.nan, "p": np.nan, "r2": np.nan, "n": n}
    try:
        res = sm.OLS(y[mask], sm.add_constant(x[mask])).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3}
        )
        return {
            "beta": float(res.params[1]),
            "t":    float(res.tvalues[1]),
            "p":    float(res.pvalues[1]),
            "r2":   float(res.rsquared),
            "n":    n,
        }
    except Exception:
        return {"beta": np.nan, "t": np.nan, "p": np.nan, "r2": np.nan, "n": n}


# ── 메인 ─────────────────────────────────────────────────────

def main() -> dict:
    print("[28] === 공급망 경로 시차 분석 ===")

    feat, samsung, inf = load_inputs()

    # posthbm 구간 이벤트만 사용
    feat_ph = feat.loc[feat.index >= POSTHBM_START].copy()
    event_dates = feat_ph.index
    print(f"[28] posthbm 이벤트: {len(event_dates)}개 "
          f"({event_dates[0].date()} ~ {event_dates[-1].date()})")

    # BH-유의 경로 목록 (feature 컬럼명 + 메타 정보)
    sig_df = inf[inf[SIG_COL]].copy()
    print(f"[28] BH 유의 경로: {len(sig_df)}개")

    # ── CAR 시리즈 구성 ────────────────────────────────────────
    # 모든 창을 삼성 원시 누적 수익률로 통일 → 스케일 일관성 보장
    # (market-adjusted vs raw 혼용 시 창간 β 비교가 불공정해짐)
    car: dict[int, np.ndarray] = {}
    for k in WINDOWS:
        arr = raw_car_k(event_dates, samsung, k)
        car[k] = arr
        print(f"[28] CAR_{k:2d}: {(~np.isnan(arr)).sum()}개 유효  [raw cumulative]")

    # ── 경로별 창별 OLS ────────────────────────────────────────
    detail_rows: list[dict] = []
    path_details: dict[str, dict] = {}

    print()
    for _, row in sig_df.iterrows():
        feat_col  = row["feature"]
        path_id   = row["path_id"]
        path_label = row["path_label"]

        if feat_col not in feat_ph.columns:
            print(f"[28] {path_id}: 피처 컬럼 없음, 건너뜀")
            continue

        x = feat_ph[feat_col].values.astype(float)

        window_stats: dict[int, dict] = {}
        peak_window:  int | None = None
        peak_abs_beta = -1.0

        for k in WINDOWS:
            s = ols_univariate(x, car[k])
            s["window"] = k
            s["path_id"] = path_id
            detail_rows.append(s)
            window_stats[k] = {"beta": s["beta"], "t": s["t"], "p": s["p"], "r2": s["r2"]}

            abs_b = abs(s["beta"]) if not np.isnan(s["beta"]) else 0.0
            if not np.isnan(s["p"]) and s["p"] < P_THRESH and abs_b > peak_abs_beta:
                peak_abs_beta = abs_b
                peak_window = k

        path_details[path_id] = {
            "path_label":     path_label,
            "peak_window":    peak_window,
            "posthbm_beta60": round(float(row["beta"]), 4),
            "windows":        {
                str(k): {ks: round(vs, 4) if isinstance(vs, float) else vs
                         for ks, vs in window_stats[k].items()}
                for k in WINDOWS
            },
        }

        pw_str = f"{peak_window}d" if peak_window else "유의없음"
        print(f"[28] {path_id:6s}  peak={pw_str:8s}  |β_peak|={peak_abs_beta:.4f}"
              f"  ({path_label})")

    # ── 집계 ──────────────────────────────────────────────────
    valid_peaks = [v["peak_window"] for v in path_details.values()
                   if v["peak_window"] is not None]

    if valid_peaks:
        avg_peak  = float(np.mean(valid_peaks))
        med_peak  = float(np.median(valid_peaks))
        peak_dist = {str(w): valid_peaks.count(w) for w in WINDOWS}
        # 가장 많은 경로가 몰린 창
        mode_peak = max(peak_dist, key=lambda k: peak_dist[k])
    else:
        avg_peak = med_peak = float("nan")
        peak_dist = {}
        mode_peak = None

    print(f"\n[28] ===== 시차 분석 결과 =====")
    print(f"[28] 유의 peak 보유 경로: {len(valid_peaks)}/{len(sig_df)}")
    print(f"[28] 평균 peak window  : {avg_peak:.1f} 거래일")
    print(f"[28] 중앙값 peak window: {med_peak:.1f} 거래일")
    print(f"[28] peak 분포: {peak_dist}")

    # ── 저장 ──────────────────────────────────────────────────
    result = {
        "analysis":        "lag_analysis",
        "split_mode":      "posthbm",
        "posthbm_start":   str(POSTHBM_START.date()),
        "n_events":        len(event_dates),
        "n_sig_paths":     len(sig_df),
        "windows":         WINDOWS,
        "p_thresh_window": P_THRESH,
        "avg_peak_window": round(avg_peak, 1) if not np.isnan(avg_peak) else None,
        "med_peak_window": round(med_peak, 1) if not np.isnan(med_peak) else None,
        "mode_peak_window": int(mode_peak) if mode_peak else None,
        "n_paths_with_peak": len(valid_peaks),
        "peak_distribution": peak_dist,
        "path_details":    path_details,
        "note": (
            "peak_window = argmax|β| 조건: p < 0.10. "
            "모든 CAR_k: returns_df['samsung'] 원시 누적 수익률 (창간 스케일 일관성)."
        ),
    }

    out_json = PROCESSED / "lag_analysis_result.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    detail_df = (
        pd.DataFrame(detail_rows)[["path_id", "window", "beta", "t", "p", "r2", "n"]]
        .round(4)
    )
    out_csv = PROCESSED / "lag_analysis_detail.csv"
    detail_df.to_csv(out_csv, index=False)

    print(f"\n[28] → {out_json}")
    print(f"[28] → {out_csv}")
    return result


if __name__ == "__main__":
    main()