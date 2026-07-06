# ============================================================
# Script : 08_final_feature_set.py
# Input  : data/processed/granger_results.csv
#          data/processed/vif_results.csv
#          data/processed/feature_importance_summary.csv
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/labels.csv
# Output : data/processed/final_features.json  ✅
#          data/processed/X_train.pkl / X_val.pkl / X_test.pkl
#          data/processed/y_train.pkl / y_val.pkl / y_test.pkl
# Note   : t=0 기준 = Tier 2 Up-day / SPI 임계치 돌파
#          X는 t-1 데이터만 사용 (Data Leakage 방지)
# ============================================================

import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

# 분할 비율 (시계열 순서 보존)
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO = 0.15 (나머지)

TAU_K_DEFAULT = 1.5


# ─────────────────────────────────────────────────────────────
# 피처 선정 기준 적용
# ─────────────────────────────────────────────────────────────

def select_final_features(
    granger_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    importance_df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """
    제거 기준 (하나라도 해당):
      ① Granger p_corrected ≥ 0.05
      ② 3개 모델 모두 하위 20% → drop_flag == True
      ③ VIF > 10 (PCA 합산으로 대체된 경우 제외)

    유지 기준 (하나라도 해당):
      ① Granger 유의 + 방향성 확인
      ② 2개 이상 모델에서 중요도 상위 30%
      ③ 파생 지수 (spi, gsm, sdi_*) — 이미 VIF/Granger 처리됨
    """
    drop_set  = set()
    kept_set  = set()

    # ① Granger 탈락
    if not granger_df.empty:
        failed_granger = set(granger_df[granger_df["p_corrected"] >= 0.05]["cause"].tolist())
        drop_set.update(failed_granger)

    # ③ VIF > 10 탈락
    if not vif_df.empty:
        high_vif = set(vif_df[(vif_df["vif"] > 10) & (vif_df["group"] != "pca")]["feature"].tolist())
        drop_set.update(high_vif)

    # ② 중요도 기반
    if not importance_df.empty:
        n = len(importance_df)
        top30_cutoff = int(n * 0.30)

        def in_top30(col_name: str) -> int:
            """몇 개 모델에서 상위 30%인지"""
            count = 0
            for rank_col in ["rank_xgb_shap", "rank_lasso_coef", "rank_gat_attention"]:
                if rank_col in importance_df.columns:
                    feat_rank = importance_df.loc[col_name, rank_col] if col_name in importance_df.index else n
                    if feat_rank <= top30_cutoff:
                        count += 1
            return count

        for feat in importance_df.index:
            if importance_df.loc[feat, "drop_flag"]:
                drop_set.add(feat)
            elif in_top30(feat) >= 2:
                kept_set.add(feat)

    # 파생 지수는 무조건 유지
    for feat in importance_df.index if not importance_df.empty else []:
        if any(feat.startswith(p) for p in ("spi", "gsm", "sdi_")):
            kept_set.add(feat)
            drop_set.discard(feat)

    all_feats = set(importance_df.index.tolist()) if not importance_df.empty else set()
    final     = sorted((all_feats - drop_set) | kept_set)
    dropped   = sorted(drop_set)

    return final, dropped


# ─────────────────────────────────────────────────────────────
# X 행렬 구성 (t-1 보장)
# ─────────────────────────────────────────────────────────────

def build_X(
    feat_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    label_df: pd.DataFrame,
    final_cols: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    label_df = label_df.copy()
    label_df["date"] = pd.to_datetime(label_df["date"])

    all_feat = feat_df.join(derived_df, how="outer")
    avail_cols = [c for c in final_cols if c in all_feat.columns]

    X_rows, y_vals, dates = [], [], []
    for _, row in label_df.iterrows():
        event_date = row["date"]
        loc = all_feat.index.get_indexer([event_date], method="pad")[0]
        if loc < 1:
            continue
        t_minus1 = all_feat.index[loc - 1]          # t-1 시점 ← Data Leakage 방지
        x_row = all_feat.loc[t_minus1, avail_cols]
        X_rows.append(x_row.values)
        y_vals.append(int(row["label"]))
        dates.append(event_date)

    X = pd.DataFrame(X_rows, columns=avail_cols, index=dates)
    y = pd.Series(y_vals, index=dates, name="label")
    return X, y


# ─────────────────────────────────────────────────────────────
# 시계열 Train/Val/Test 분할
# ─────────────────────────────────────────────────────────────

def split_data(X: pd.DataFrame, y: pd.Series):
    n = len(X)
    i1 = int(n * TRAIN_RATIO)
    i2 = int(n * (TRAIN_RATIO + VAL_RATIO))

    X_train, y_train = X.iloc[:i1],    y.iloc[:i1]
    X_val,   y_val   = X.iloc[i1:i2],  y.iloc[i1:i2]
    X_test,  y_test  = X.iloc[i2:],    y.iloc[i2:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    granger_df    = pd.read_csv(PROCESSED / "granger_results.csv") \
                    if (PROCESSED / "granger_results.csv").exists() else pd.DataFrame()
    vif_df        = pd.read_csv(PROCESSED / "vif_results.csv") \
                    if (PROCESSED / "vif_results.csv").exists() else pd.DataFrame()
    importance_df = pd.read_csv(PROCESSED / "feature_importance_summary.csv", index_col=0) \
                    if (PROCESSED / "feature_importance_summary.csv").exists() else pd.DataFrame()
    feat_df       = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df    = pd.read_csv(PROCESSED / "derived_indices.csv",
                                index_col=0, parse_dates=True)
    label_df      = pd.read_csv(PROCESSED / "labels.csv", parse_dates=["date"])

    # ── 피처 선정 ─────────────────────────────────────────────
    final_cols, dropped_cols = select_final_features(granger_df, vif_df, importance_df)
    print(f"[08] 최종 선택 피처: {len(final_cols)}개")
    print(f"[08] 제거된 피처   : {len(dropped_cols)}개")

    # 피처가 없으면 features_after_vif 전체 사용 (fallback)
    if not final_cols:
        print("[08] 선정 피처 없음 → features_after_vif 전체 사용 (fallback)")
        final_cols = feat_df.select_dtypes(include=[np.number]).columns.tolist()

    # ── X 행렬 구성 ───────────────────────────────────────────
    X, y = build_X(feat_df, derived_df, label_df, final_cols)

    # [Bottom-up] leakage 차단: t=0 당일 삼성 수익률만 제거
    # samsung_return_lag1 등 _lag 접미어 컬럼은 유효 입력 피처로 허용
    LEAK_COLS = {"samsung_return", "samsung_log_return"}
    leak_found = [c for c in X.columns
                  if c in LEAK_COLS
                  or (c.startswith("samsung") and "_lag" not in c
                      and c not in {"samsung_return_lag1", "samsung_volume_lag1",
                                    "foreign_net_buy_samsung_lag1"})]
    if leak_found:
        print(f"[08] ⚠️ leakage 컬럼 제거(t=0 당일): {leak_found}")
        X = X.drop(columns=leak_found)

    avail_cols = list(X.columns)

    print(f"[08] 최종 샘플 수  : {len(X)}")
    print(f"[08] 실제 피처 수  : {len(avail_cols)}")

    if len(X) < 10:
        print("[08] 샘플 부족 — 데이터 수집 단계 확인 필요")
        return

    # ── 결측 처리 (중앙값 대체) & 정규화 ──────────────────────
    X = X.fillna(X.median())
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=avail_cols, index=X.index)

    # ── 분할 ─────────────────────────────────────────────────
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_data(X_scaled, y)

    print(f"[08] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"[08] 레이블 분포 (train): {y_train.value_counts().sort_index().to_dict()}")

    # ── 저장 ─────────────────────────────────────────────────
    X_train.to_pickle(PROCESSED / "X_train.pkl")
    X_val.to_pickle(PROCESSED   / "X_val.pkl")
    X_test.to_pickle(PROCESSED  / "X_test.pkl")
    y_train.to_pickle(PROCESSED / "y_train.pkl")
    y_val.to_pickle(PROCESSED   / "y_val.pkl")
    y_test.to_pickle(PROCESSED  / "y_test.pkl")

    # final_features.json
    final_meta = {
        "feature_list":      avail_cols,
        "node_feature_dim":  len(avail_cols),
        "edge_features":     ["revenue_dependency", "spillover_strength"],
        "label_classes":     {0: "하락", 1: "보합", 2: "상승"},
        "tau_k":             TAU_K_DEFAULT,
        "event_definition":  "tier2_upday_OR_spi_threshold",
        "train_ratio":       TRAIN_RATIO,
        "val_ratio":         VAL_RATIO,
        "n_samples":         len(X),
        "n_train":           len(X_train),
        "n_val":             len(X_val),
        "n_test":            len(X_test),
        "created_at":        datetime.now().strftime("%Y-%m-%d %H:%M"),
        "leakage_check": {
            "blocked_columns":     ["samsung_return", "samsung_log_return"],
            "allowed_lag_columns": ["samsung_return_lag1", "samsung_volume_lag1",
                                    "foreign_net_buy_samsung_lag1"],
            "change_reason":       "Bottom-up 전환으로 삼성 t-1 정보는 유효 입력 피처로 허용",
            "verified_at":         datetime.now().strftime("%Y-%m-%d %H:%M"),
        },
    }
    with open(PROCESSED / "final_features.json", "w", encoding="utf-8") as f:
        json.dump(final_meta, f, ensure_ascii=False, indent=2)

    print("\n[08] ✅ final_features.json 생성 완료")
    print(f"     피처: {avail_cols[:5]} ... ({len(avail_cols)}개)")
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    run()
    print("[08] 완료 — 이제 모델 학습 단계로 진행 가능")
