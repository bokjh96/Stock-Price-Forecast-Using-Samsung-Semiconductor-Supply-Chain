# ============================================================
# Script : 28b_lag_analysis_robust.py
# Input  : data/processed/path_features.pkl
#          data/processed/returns_df.pkl
#          data/processed/path_inference_posthbm.csv
# Output : data/processed/lag_robust_result.json
#          data/processed/lag_robust_detail.csv
#
# 목적  : 28_lag_analysis.py 3가지 구조적 문제 해결
#
#   [FIX-1] 다중 비교 (8경로 × 5창 = 40회 검정)
#            → 전체 40개 p-값에 BH-FDR 보정 적용 (q < Q_THRESH = 0.10)
#
#   [FIX-2] 부호 역전 (P160: 5일 양수 ↔ 60일 음수)
#            → "명목 유의(p<0.10) 창 중 부호 불일치" 시 sign_inconsistent 판정
#            → sign_inconsistent 경로는 peak 집계에서 제외
#
#   [FIX-3] 단순 평균 — 강한/약한 경로 동등 취급
#            → BH 유의 peak의 |t-통계량| 을 가중치로 사용 (|t|-weighted 평균)
#
#   [추가] adj. R² 보고, 창별 효과 크기 기준값 명시
#
# 비교 기준:
#   28_lag_analysis : p<0.10, 단순 평균, 부호 미검사 → avg=20.8일, n_peak=6/8
#   28b (본 스크립트): BH q<0.10, |t|-가중 평균, 부호 일관성 필터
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

WINDOWS       = [5, 10, 20, 40, 60]
POSTHBM_START = pd.Timestamp("2023-07-01")
Q_THRESH      = 0.10   # BH FDR 임계값
P_SCREEN      = 0.10   # 부호 일관성 검사에 사용할 명목 유의 수준
SIG_COL       = "significant_bh"


# ── BH-FDR 보정 ──────────────────────────────────────────────

def bh_correction(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR 보정. q-값 반환 (scipy 불필요)."""
    m = len(pvals)
    order = np.argsort(pvals)          # 오름차순 인덱스
    ranks = np.empty(m, dtype=float)
    ranks[order] = np.arange(1, m + 1)

    # BH 공식: q_i = p_i * m / rank_i
    q = pvals * m / ranks

    # 단조성 보정: 큰 순위에서 작은 순위 방향으로 min 적용
    q_sorted = q[order]
    for i in range(len(q_sorted) - 2, -1, -1):
        q_sorted[i] = min(q_sorted[i], q_sorted[i + 1])
    q[order] = q_sorted

    return np.minimum(q, 1.0)


# ── 데이터 로드 ───────────────────────────────────────────────

def load_inputs() -> tuple:
    feat = pd.read_pickle(PROCESSED / "path_features.pkl")
    feat.index = pd.DatetimeIndex(feat.index)

    ret = pd.read_pickle(PROCESSED / "returns_df.pkl")
    ret.index = pd.DatetimeIndex(ret.index)

    inf = pd.read_csv(PROCESSED / "path_inference_posthbm.csv")

    return feat, ret["samsung"], inf


# ── k거래일 누적 수익률 (원시) ────────────────────────────────

def raw_car_k(event_dates: pd.DatetimeIndex, ret: pd.Series, k: int) -> np.ndarray:
    out = np.full(len(event_dates), np.nan)
    for i, date in enumerate(event_dates):
        pos = ret.index.get_indexer([date], method="pad")[0]
        if pos < 0 or pos + k >= len(ret):
            continue
        fwd = ret.iloc[pos + 1 : pos + k + 1].values
        out[i] = float(np.prod(1.0 + fwd) - 1.0)
    return out


# ── 단변량 OLS (HAC, adj. R² 포함) ───────────────────────────

def ols_univariate(x: np.ndarray, y: np.ndarray) -> dict:
    mask = ~(np.isnan(x) | np.isnan(y))
    n = int(mask.sum())
    base = {"beta": np.nan, "t": np.nan, "p": np.nan, "r2": np.nan, "adj_r2": np.nan, "n": n}
    if n < 10:
        return base
    try:
        res = sm.OLS(y[mask], sm.add_constant(x[mask])).fit(
            cov_type="HAC", cov_kwds={"maxlags": 3}
        )
        # adj. R² = 1 - (1-R²)(n-1)/(n-2) for univariate OLS
        adj_r2 = 1.0 - (1.0 - res.rsquared) * (n - 1) / (n - 2)
        return {
            "beta":    float(res.params[1]),
            "t":       float(res.tvalues[1]),
            "p":       float(res.pvalues[1]),
            "r2":      float(res.rsquared),
            "adj_r2":  float(adj_r2),
            "n":       n,
        }
    except Exception:
        return base


# ── 부호 일관성 검사 ──────────────────────────────────────────

def check_sign_consistency(window_stats: dict[int, dict], bh_peak: int | None,
                           p_screen: float = P_SCREEN) -> str:
    """
    명목 유의(p < p_screen) 창 중 BH peak 부호와 상충하는 창이 있으면
    'sign_inconsistent' 반환.

    상태 종류:
      no_peak          : BH 유의 창 없음
      single_window    : BH 유의 창 1개 (부호 충돌 불가능)
      sign_consistent  : 2개 이상 BH 유의 창, 모두 같은 부호
      sign_inconsistent: BH peak 부호와 반대 창 존재 (명목 유의 포함)
    """
    if bh_peak is None:
        return "no_peak"

    peak_sign = np.sign(window_stats[bh_peak]["beta"])

    # 명목 유의 창 모두 수집
    nom_sig = {
        k: v for k, v in window_stats.items()
        if not np.isnan(v["p"]) and v["p"] < p_screen
    }

    if not nom_sig:
        return "single_window"

    # BH peak 반대 부호인 명목 유의 창이 하나라도 있으면 → inconsistent
    for k, v in nom_sig.items():
        if np.sign(v["beta"]) != peak_sign and not np.isnan(v["beta"]):
            return "sign_inconsistent"

    # BH 유의 창 개수 기준
    bh_sig_count = sum(
        1 for v in window_stats.values()
        if not np.isnan(v.get("q", np.nan)) and v.get("q", 1.0) < Q_THRESH
    )
    return "single_window" if bh_sig_count == 1 else "sign_consistent"


# ── 메인 ─────────────────────────────────────────────────────

def main() -> dict:
    print("[28b] === 공급망 시차 분석 (구조적 보정판) ===")
    print(f"[28b] BH FDR 임계값: q < {Q_THRESH}  |  부호 스크리닝: p < {P_SCREEN}")

    feat, samsung, inf = load_inputs()

    feat_ph = feat.loc[feat.index >= POSTHBM_START].copy()
    event_dates = feat_ph.index
    print(f"[28b] posthbm 이벤트: {len(event_dates)}개 "
          f"({event_dates[0].date()} ~ {event_dates[-1].date()})")

    sig_df = inf[inf[SIG_COL]].copy()
    print(f"[28b] BH 유의 경로: {len(sig_df)}개")

    # ── CAR 시리즈 (창간 스케일 일관성 — 모두 원시 누적 수익률) ──
    car: dict[int, np.ndarray] = {}
    for k in WINDOWS:
        arr = raw_car_k(event_dates, samsung, k)
        car[k] = arr

    # ── 1단계: 40회 OLS 전체 실행 ────────────────────────────
    print("\n[28b] [FIX-1] 40회 OLS 실행 후 BH 보정 ...")
    all_rows: list[dict] = []          # 전체 40행 (경로 × 창)
    path_windows: dict[str, dict] = {} # 경로별 창별 통계

    for _, row in sig_df.iterrows():
        feat_col   = row["feature"]
        path_id    = row["path_id"]
        path_label = row["path_label"]

        if feat_col not in feat_ph.columns:
            print(f"[28b] {path_id}: 피처 컬럼 없음, 건너뜀")
            continue

        x = feat_ph[feat_col].values.astype(float)
        path_windows[path_id] = {"path_label": path_label, "windows": {}}

        for k in WINDOWS:
            s = ols_univariate(x, car[k])
            s["window"]   = k
            s["path_id"]  = path_id
            all_rows.append(s)
            path_windows[path_id]["windows"][k] = {
                "beta": s["beta"], "t": s["t"], "p": s["p"],
                "r2": s["r2"], "adj_r2": s["adj_r2"],
            }

    # ── 2단계: BH 보정 (40개 p-값 일괄 처리) ─────────────────
    all_p = np.array([r["p"] for r in all_rows])
    all_q = bh_correction(all_p)

    for i, (r, q) in enumerate(zip(all_rows, all_q)):
        all_rows[i]["q_bh"] = float(q)
        pid = r["path_id"]
        k   = r["window"]
        path_windows[pid]["windows"][k]["q_bh"] = float(q)

    n_bh_sig = int((all_q < Q_THRESH).sum())
    print(f"[28b] BH 유의 (q<{Q_THRESH}): {n_bh_sig}개 창 / 40개 전체")
    for r in all_rows:
        if r["q_bh"] < Q_THRESH:
            print(f"[28b]   {r['path_id']:6s} / {r['window']:2d}일 : "
                  f"β={r['beta']:+.2f}  t={r['t']:+.3f}  p={r['p']:.4f}  q={r['q_bh']:.4f}")

    # ── 3단계: 경로별 peak_window 선택 + 부호 일관성 검사 ────
    print("\n[28b] [FIX-2] 부호 일관성 검사 + peak 선택 ...")
    path_details: dict[str, dict] = {}

    for pid, info in path_windows.items():
        wstats = info["windows"]

        # BH 유의 창 목록
        bh_sig_windows = {
            k: v for k, v in wstats.items()
            if not np.isnan(v.get("q_bh", np.nan)) and v["q_bh"] < Q_THRESH
        }

        # peak_window = BH 유의 창 중 |β| 최대
        if bh_sig_windows:
            bh_peak = max(bh_sig_windows, key=lambda k: abs(bh_sig_windows[k]["beta"])
                          if not np.isnan(bh_sig_windows[k]["beta"]) else 0.0)
        else:
            bh_peak = None

        # 부호 일관성 검사
        status = check_sign_consistency(wstats, bh_peak, P_SCREEN)

        peak_t = abs(wstats[bh_peak]["t"]) if bh_peak else np.nan

        path_details[pid] = {
            "path_label":    info["path_label"],
            "bh_peak_window": bh_peak,
            "bh_n_sig_windows": len(bh_sig_windows),
            "sign_status":   status,
            "peak_abs_t":    round(float(peak_t), 4) if not np.isnan(peak_t) else None,
            "windows": {
                str(k): {ks: (round(vs, 4) if isinstance(vs, float) else vs)
                         for ks, vs in v.items()}
                for k, v in wstats.items()
            },
        }

        status_icon = {"no_peak": "[FAIL]", "sign_inconsistent": "[WARN]",
                       "single_window": "[OK]", "sign_consistent": "[OK]"}.get(status, "?")
        pw_str = f"{bh_peak}d" if bh_peak else "none"
        print(f"[28b] {pid:6s}  BH_peak={pw_str:5s}  {status:20s} {status_icon}  "
              f"({info['path_label']})")

    # ── 4단계: |t|-가중 평균 peak (FIX-3) ────────────────────
    print("\n[28b] [FIX-3] |t|-가중 평균 peak (sign_consistent / single_window만) ...")

    eligible = {
        pid: d for pid, d in path_details.items()
        if d["sign_status"] in ("sign_consistent", "single_window")
        and d["bh_peak_window"] is not None
    }

    if eligible:
        weights = np.array([d["peak_abs_t"] for d in eligible.values()], dtype=float)
        peaks   = np.array([d["bh_peak_window"] for d in eligible.values()], dtype=float)
        weighted_avg = float(np.average(peaks, weights=weights))
        simple_avg   = float(np.mean(peaks))
        for pid, d in eligible.items():
            print(f"[28b]   {pid:6s}  peak={d['bh_peak_window']:2d}일  |t|={d['peak_abs_t']:.3f}  "
                  f"status={d['sign_status']}")
    else:
        weighted_avg = float("nan")
        simple_avg   = float("nan")

    n_eligible = len(eligible)
    n_inconsistent = sum(1 for d in path_details.values() if d["sign_status"] == "sign_inconsistent")
    n_no_peak = sum(1 for d in path_details.values() if d["sign_status"] == "no_peak")

    print(f"\n[28b] ===== 최종 결과 비교 =====")
    print(f"[28b] 28_lag (보정 전) : peak 보유 6/8, 단순 평균=20.8일, p<0.10 기준")
    print(f"[28b] 28b_lag (보정 후): peak 보유 {n_eligible}/{len(sig_df)}, "
          f"|t|-가중 평균={weighted_avg:.1f}일 (BH q<{Q_THRESH})")
    print(f"[28b]   부호 불일치 제외: {n_inconsistent}경로")
    print(f"[28b]   BH 통과 창 없음: {n_no_peak}경로")
    print(f"[28b]   집계 참여:        {n_eligible}경로")

    # ── 저장 ──────────────────────────────────────────────────
    result = {
        "analysis":         "lag_analysis_robust",
        "fixes_applied":    ["BH-FDR(q<0.10)", "sign_consistency_filter", "|t|-weighted_avg"],
        "split_mode":       "posthbm",
        "posthbm_start":    str(POSTHBM_START.date()),
        "n_events":         len(event_dates),
        "n_sig_paths":      len(sig_df),
        "windows":          WINDOWS,
        "q_thresh":         Q_THRESH,
        "p_screen":         P_SCREEN,
        "n_total_tests":    len(all_rows),
        "n_bh_sig":         n_bh_sig,
        "n_paths_eligible": n_eligible,
        "n_sign_inconsistent": n_inconsistent,
        "n_no_peak":        n_no_peak,
        "weighted_avg_peak": round(weighted_avg, 1) if not np.isnan(weighted_avg) else None,
        "simple_avg_peak":  round(simple_avg, 1) if not np.isnan(simple_avg) else None,
        "comparison": {
            "lag28_avg_peak": 20.8,
            "lag28_n_peaks": 6,
            "lag28_criterion": "p<0.10, 단순 평균, 부호 미검사",
            "lag28b_avg_peak": round(weighted_avg, 1) if not np.isnan(weighted_avg) else None,
            "lag28b_n_peaks": n_eligible,
            "lag28b_criterion": f"BH q<{Q_THRESH}, |t|-가중 평균, 부호 일관성 필터",
        },
        "path_details": path_details,
        "note": (
            "BH 보정: 40개 (8경로×5창) p-값 일괄 처리. "
            "부호 일관성: 명목 유의(p<0.10) 창 중 BH peak와 반대 부호 있으면 sign_inconsistent. "
            "가중 평균: sign_consistent + single_window 경로만 참여, 가중치=|t_peak|."
        ),
    }

    out_json = PROCESSED / "lag_robust_result.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    detail_df = (
        pd.DataFrame(all_rows)[["path_id", "window", "beta", "t", "p", "q_bh", "r2", "adj_r2", "n"]]
        .round(4)
    )
    out_csv = PROCESSED / "lag_robust_detail.csv"
    detail_df.to_csv(out_csv, index=False)

    print(f"\n[28b] → {out_json}")
    print(f"[28b] → {out_csv}")
    return result


if __name__ == "__main__":
    main()