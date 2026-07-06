# ============================================================
# Step 06 : 이중 앵커 레이블 생성 (CAR_60)
# Origin  : src/06f_dual_anchor_labels.py
# Input   : data/processed/tier2_event_dates.csv  (06e 산출)
#           data/processed/returns_df.pkl
# Output  : data/processed/labels_binary_h60_dual.csv
#           data/processed/dual_anchor_label_meta.json
#
# Note    : Samsung(005930) CAR_60 계산
#           Market Model: anchor_ret = α + β×KOSPI_ret + ε
#           CAR_60 = Σ(AR_t) for t=1~60 (이벤트일 다음날부터)
#           Binary label: |CAR_60| > K×σ → y=1 (강한 반응)
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
START, END = "2019-01-01", "2025-12-31"

ESTIMATION_WINDOW = 250   # Market Model 추정 윈도우 (이벤트 -250일 ~ -10일)
HORIZON           = 60    # CAR_60 (60거래일 누적)
LOOKBACK          = 20    # KOSPI rolling std 윈도우

ANCHORS = {
    "samsung": {"code": "005930", "ret_col": "samsung",  "vol_col": "vol_005930"},
    "hynix":   {"code": "000660", "ret_col": "hynix",    "vol_col": "vol_000660"},
}

K_CANDIDATES     = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5,
                    3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]


def _add_hynix(returns_df: pd.DataFrame) -> pd.DataFrame:
    if "hynix" in returns_df.columns:
        print("[06] hynix 컬럼 이미 존재 - 스킵")
        return returns_df

    try:
        import FinanceDataReader as fdr
    except ImportError:
        raise ImportError("[06] finance-datareader 미설치: uv pip install finance-datareader")

    print("[06] SK하이닉스(000660) 주가·거래량 수집 중...")
    raw    = fdr.DataReader("000660", START, END)
    close  = raw["Close"].reindex(returns_df.index).ffill(limit=5)
    volume = raw["Volume"].reindex(returns_df.index).ffill(limit=5)

    returns_df["hynix"]      = np.log(close / close.shift(1))
    returns_df["vol_000660"] = np.log(
        volume.replace(0, np.nan) / volume.replace(0, np.nan).shift(1)
    )
    print(f"[06] hynix 추가 완료 (유효 거래일: {returns_df['hynix'].notna().sum()}일)")
    return returns_df


def _compute_car(event_date, anchor_ret, kospi_ret, horizon=HORIZON):
    """Market Model 기반 CAR 계산 (t+1 ~ t+horizon)."""
    if event_date not in anchor_ret.index:
        return None
    idx = anchor_ret.index.get_loc(event_date)

    est_start = max(0, idx - ESTIMATION_WINDOW)
    est_end   = max(0, idx - 10)
    if est_end - est_start < 30:
        return None

    a_est = anchor_ret.iloc[est_start:est_end].values.reshape(-1, 1)
    k_est = kospi_ret.iloc[est_start:est_end].values.reshape(-1, 1)
    valid  = ~(np.isnan(a_est.flatten()) | np.isnan(k_est.flatten()))
    if valid.sum() < 30:
        return None

    model = LinearRegression()
    model.fit(k_est[valid], a_est[valid])

    ev_start = idx + 1
    ev_end   = min(idx + horizon + 1, len(anchor_ret))
    if ev_end <= ev_start:
        return None

    a_ev  = anchor_ret.iloc[ev_start:ev_end].values.reshape(-1, 1)
    k_ev  = kospi_ret.iloc[ev_start:ev_end].values.reshape(-1, 1)
    valid_ev = ~(np.isnan(a_ev.flatten()) | np.isnan(k_ev.flatten()))
    if valid_ev.sum() == 0:
        return None

    ar = a_ev[valid_ev].flatten() - model.predict(k_ev[valid_ev]).flatten()
    return float(ar.sum())


def run() -> pd.DataFrame:
    print("[06] === Dual Anchor 레이블 생성 시작 (Samsung + SK하이닉스) ===")

    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")
    returns_df = _add_hynix(returns_df)
    returns_df.to_pickle(PROCESSED / "returns_df.pkl")

    event_path = PROCESSED / "tier2_event_dates.csv"
    if not event_path.exists():
        raise FileNotFoundError("[06] tier2_event_dates.csv 없음 — 06e_tier2_event_detection.py 먼저 실행")
    event_df = pd.read_csv(event_path, parse_dates=["date"])
    print(f"[06] Tier2 이벤트: {len(event_df)}건")

    kospi_col = next((c for c in ["kospi", "kospi_semi"] if c in returns_df.columns), None)
    if kospi_col is None:
        raise ValueError("[06] returns_df에 kospi/kospi_semi 컬럼 없음")
    kospi_ret = returns_df[kospi_col]
    kospi_std = kospi_ret.rolling(LOOKBACK).std()

    _TRAIN_END = pd.Timestamp("2023-01-01")
    _train_std = kospi_std[kospi_std.index < _TRAIN_END].dropna()
    median_std = float(_train_std.median() if len(_train_std) > 0 else kospi_std.dropna().median())

    records  = []
    skip_cnt = {"samsung": 0, "hynix": 0}

    for _, ev in event_df.iterrows():
        d = ev["date"]
        for anchor_name, anchor_info in ANCHORS.items():
            ret_col = anchor_info["ret_col"]
            if ret_col not in returns_df.columns:
                skip_cnt[anchor_name] += 1
                continue
            anchor_series = returns_df[ret_col]
            if d not in anchor_series.index:
                skip_cnt[anchor_name] += 1
                continue
            pos = anchor_series.index.get_loc(d)
            if pos + HORIZON >= len(anchor_series):
                skip_cnt[anchor_name] += 1
                continue

            car60 = _compute_car(d, anchor_series, kospi_ret, HORIZON)
            if car60 is None:
                skip_cnt[anchor_name] += 1
                continue

            sigma_t = float(kospi_std.get(d, np.nan))
            if np.isnan(sigma_t) or sigma_t == 0:
                sigma_t = median_std

            records.append({
                "date":        d,
                "event_type":  ev["event_type"],
                "anchor":      anchor_name,
                "anchor_code": anchor_info["code"],
                "car":         round(car60, 6),
                "sigma_t":     round(sigma_t, 6),
            })

    df_raw = pd.DataFrame(records)
    n_sam  = int((df_raw["anchor"] == "samsung").sum())
    n_hyn  = int((df_raw["anchor"] == "hynix").sum())
    print(f"[06] CAR_60 계산 완료: {len(df_raw)}행  (Samsung: {n_sam}, Hynix: {n_hyn})")

    TARGET_PER_ANCHOR_MIN = 0.45
    TARGET_PER_ANCHOR_MAX = 0.55

    def _find_K(sub):
        abs_car = sub["car"].abs()
        sig     = sub["sigma_t"]
        in_range = []
        for K in K_CANDIDATES:
            r = float((abs_car > K * sig).mean())
            if TARGET_PER_ANCHOR_MIN <= r <= TARGET_PER_ANCHOR_MAX:
                in_range.append((K, r))
        if in_range:
            return min(in_range, key=lambda t: abs(t[1] - 0.50))
        best = min(K_CANDIDATES, key=lambda k: abs((abs_car > k * sig).mean() - 0.50))
        return best, float((abs_car > best * sig).mean())

    labels_list = []
    k_used = {}
    for anchor_name in ["samsung", "hynix"]:
        sub = df_raw[df_raw["anchor"] == anchor_name].copy()
        K_a, ratio_a = _find_K(sub)
        k_used[anchor_name] = {"K": K_a, "ratio": round(ratio_a, 4)}
        sub["spillover_label"] = (sub["car"].abs() > K_a * sub["sigma_t"]).astype(int)
        print(f"[06] {anchor_name}: K={K_a} → 양성 비율={ratio_a:.1%}")
        labels_list.append(sub)

    df_raw     = pd.concat(labels_list, ignore_index=True)
    best_ratio = float(df_raw["spillover_label"].mean())

    out_cols = ["date", "event_type", "anchor", "anchor_code", "car", "sigma_t", "spillover_label"]
    out = df_raw[out_cols].sort_values(["date", "anchor"]).reset_index(drop=True)
    out.to_csv(PROCESSED / "labels_binary_h60_dual.csv", index=False, encoding="utf-8-sig")

    dist    = out["spillover_label"].value_counts().sort_index().to_dict()
    sam_pos = float(out[out["anchor"] == "samsung"]["spillover_label"].mean())
    hyn_pos = float(out[out["anchor"] == "hynix"]["spillover_label"].mean())
    k_sam   = k_used["samsung"]["K"]
    k_hyn   = k_used["hynix"]["K"]

    print(f"\n[06] ── 최종 이중 앵커 레이블 (K_samsung={k_sam}, K_hynix={k_hyn}) ──")
    print(f"[06]   총 이벤트:    {len(out)}건  |  약 반응(0): {dist.get(0,0)}  |  강 반응(1): {dist.get(1,0)} ({best_ratio:.1%})")
    print(f"[06]   Samsung 양성: {sam_pos:.1%}  |  Hynix 양성: {hyn_pos:.1%}")

    meta = {
        "n_total": int(len(out)), "n_samsung": n_sam, "n_hynix": n_hyn,
        "K_per_anchor": k_used, "positive_ratio": float(best_ratio),
        "horizon": HORIZON, "anchors": ["samsung", "hynix"],
        "anchor_positive_ratio": {"samsung": round(sam_pos, 4), "hynix": round(hyn_pos, 4)},
    }
    with open(PROCESSED / "dual_anchor_label_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[06] labels_binary_h60_dual.csv, dual_anchor_label_meta.json 저장 완료")
    return out


if __name__ == "__main__":
    run()
    print("[06] 완료 → data/processed/labels_binary_h60_dual.csv 확인")