"""
STEP 2: 경로 단위 피처 생성 (Path Feature Construction)
복합 경로 피처 = T2_return[t - lag_T2T1] × T1_return[t - lag_T1Sam] × composite_weight

같은 T2를 경유하더라도 T1이 다르면 T1 수익률이 달라 완전 공선성을 방지한다.

출력: data/processed/path_features.pkl
      data/processed/path_features_meta.json
"""

import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# ── 설정 ──────────────────────────────────────────────────
ANCHOR        = "samsung"
SOFT_LAG_T1   = 5   # soft T1->Samsung 엣지에 적용하는 proxy lag
MIN_LAG       = 1   # 누수 방지: 최소 1 거래일 lag 강제

OUT_DIR = Path("data/processed")
# ──────────────────────────────────────────────────────────


def get_lagged_idx(trade_dates_arr, event_date, k):
    """event_date보다 k 거래일 이전 인덱스. 부족하면 -1 반환."""
    k = max(k, MIN_LAG)
    pos = np.searchsorted(trade_dates_arr, event_date, side="left")
    target = pos - k
    return target if target >= 0 else -1


def main():
    paths_df   = pd.read_csv(OUT_DIR / "paths_enumerated.csv")
    labels     = pd.read_csv(OUT_DIR / "labels_binary_h60_dual.csv", parse_dates=["date"])
    sam_labels = labels[labels["anchor"] == ANCHOR].sort_values("date").reset_index(drop=True)
    ret_df     = pickle.load(open(OUT_DIR / "returns_df.pkl", "rb"))
    ret_df.index = pd.to_datetime(ret_df.index)

    trade_dates = np.array(sorted(ret_df.index))
    event_dates = sam_labels["date"].values

    print(f"경로 수        : {len(paths_df)}")
    print(f"Samsung 이벤트 : {len(sam_labels)}")
    print(f"returns_df     : {ret_df.shape}")

    # ── soft T1->Samsung lag 보완 ──
    # lag_t1sam이 NaN인 경우 (soft 엣지) SOFT_LAG_T1로 채움
    paths_df["lag_t1sam"] = paths_df["lag_t1sam"].fillna(SOFT_LAG_T1).astype(int)
    paths_df["lag_t2t1"]  = paths_df["lag_t2t1"].astype(int)

    # ── 피처 컬럼명 ──
    path_cols = [f"{row.path_id}_{row.t2}_{row.t1}" for _, row in paths_df.iterrows()]

    # ── 피처 행렬 구성 ──
    n_events = len(sam_labels)
    n_paths  = len(paths_df)
    feat_matrix = np.full((n_events, n_paths), np.nan)

    for i, event_date in enumerate(event_dates):
        for j, path_row in paths_df.iterrows():
            # T2 지연 수익률 (t - lag_T2T1)
            t2_idx = get_lagged_idx(trade_dates, event_date, int(path_row["lag_t2t1"]))
            if t2_idx < 0:
                continue
            t2_val = ret_df.iloc[t2_idx].get(path_row["t2"], np.nan)
            if pd.isna(t2_val):
                continue

            # T1 지연 수익률 (t - lag_T1Sam)
            t1_idx = get_lagged_idx(trade_dates, event_date, int(path_row["lag_t1sam"]))
            if t1_idx < 0:
                continue
            t1_col = path_row["t1"]
            if t1_col not in ret_df.columns:
                continue
            t1_val = ret_df.iloc[t1_idx].get(t1_col, np.nan)
            if pd.isna(t1_val):
                continue

            # 복합 경로 피처 = T2_ret × T1_ret × composite_weight
            feat_matrix[i, j] = t2_val * t1_val * path_row["composite_weight"]

    feat_df = pd.DataFrame(feat_matrix, index=sam_labels["date"], columns=path_cols)
    feat_df.index.name = "date"

    # ── 결측 비율 >30% 경로 제거 ──
    nan_ratio   = feat_df.isna().mean()
    drop_cols   = nan_ratio[nan_ratio > 0.30].index.tolist()
    if drop_cols:
        print(f"결측 >30% 제거: {len(drop_cols)}개")
        feat_df = feat_df.drop(columns=drop_cols)

    print(f"최종 피처 행렬: {feat_df.shape}")
    print(f"결측 비율 평균: {feat_df.isna().mean().mean():.4f}")

    # ── 누수 체크 ──
    assert MIN_LAG >= 1, "MIN_LAG >= 1 필수 (look-ahead leakage 방지)"

    feat_df.to_pickle(OUT_DIR / "path_features.pkl")
    sam_labels.to_pickle(OUT_DIR / "path_labels.pkl")
    print("path_features.pkl / path_labels.pkl saved")

    meta = {
        "feature_definition": "T2_ret[t-lag_T2T1] * T1_ret[t-lag_T1Sam] * composite_weight",
        "anchor": ANCHOR,
        "soft_lag_t1": SOFT_LAG_T1,
        "min_lag": MIN_LAG,
        "n_events": int(len(sam_labels)),
        "n_paths_final": int(feat_df.shape[1]),
        "n_paths_initial": int(n_paths),
        "leakage_check": f"min_lag={MIN_LAG} >= 1 (PASS)",
        "nan_mean": float(feat_df.isna().mean().mean()),
    }
    with open(OUT_DIR / "path_features_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()