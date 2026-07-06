# ============================================================
# Script : 04_vif_check.py
# Input  : data/processed/stationary_df.pkl
#          data/processed/granger_passed_features.csv
# Output : data/processed/vif_results.csv
#          data/processed/features_after_vif.pkl
# Note   : t=0 기준 = Tier 2 Up-day / SPI 임계치 돌파
#          X는 t-1 데이터만 사용 (Data Leakage 방지)
#          VIF > 10 → 제거 or PCA 합산
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
VIF_THRESHOLD = 10.0

# MU(dram)/WDC(nand) 주가 — 피어 오염 방지: 메인 피처에서 제외.
# 예측 타겟(삼성 CAR)과 동일 정보 혼재 위험.
# → 09_robustness_check.py 에서 포함/제외 비교로 별도 검증.
PEER_PROXY_COLS: list[str] = ["dram", "nand"]


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """VIF 계산 (결측 행 제거 후)."""
    Xc = X.dropna()
    if Xc.shape[0] < Xc.shape[1] + 2:
        return pd.DataFrame({"feature": X.columns, "vif": [np.nan] * len(X.columns)})
    vif_vals = [
        variance_inflation_factor(Xc.values, i)
        for i in range(Xc.shape[1])
    ]
    return pd.DataFrame({"feature": X.columns, "vif": vif_vals})


def iterative_vif_reduction(X: pd.DataFrame, threshold: float = VIF_THRESHOLD) -> list[str]:
    """VIF > threshold 인 컬럼을 가장 높은 것부터 순차 제거."""
    cols = list(X.columns)
    while True:
        vif_df = compute_vif(X[cols])
        max_row = vif_df.loc[vif_df["vif"].idxmax()]
        if max_row["vif"] <= threshold or len(cols) <= 1:
            break
        cols.remove(max_row["feature"])
    return cols


def run():
    stationary_df = pd.read_pickle(PROCESSED / "stationary_df.pkl")
    passed_df     = pd.read_csv(PROCESSED / "granger_passed_features.csv")
    passed_cols   = passed_df["feature"].tolist()

    # stationary_df 에 있는 컬럼만 필터 + peer proxy 제외
    avail_cols = [
        c for c in passed_cols
        if c in stationary_df.columns and c not in PEER_PROXY_COLS
    ]
    excluded_proxy = [c for c in passed_cols if c in PEER_PROXY_COLS]
    X = stationary_df[avail_cols].select_dtypes(include=[np.number])

    print(f"[04] Granger 통과 피처 수  : {len(passed_cols)}")
    if excluded_proxy:
        print(f"[04] peer proxy 제외 (별도 robustness 검증): {excluded_proxy}")
    print(f"[04] VIF 분석 대상 피처 수 : {len(avail_cols)}")

    # ── 1차 VIF 계산 ─────────────────────────────────────────
    vif_before = compute_vif(X)
    high_vif   = vif_before[vif_before["vif"] > VIF_THRESHOLD]
    print(f"[04] VIF > {VIF_THRESHOLD} 피처 수  : {len(high_vif)}")

    # ── 매크로 3종 (SOX, 환율, 금리) → PCA 합산 후 제거 ────────
    macro_group = [c for c in ["sox", "usd_krw", "us_10y"] if c in X.columns]
    pca_col = None
    if len(macro_group) >= 2:
        Xm = X[macro_group].dropna()
        scaler = StandardScaler()
        pca    = PCA(n_components=1)
        gsm_vals = pca.fit_transform(scaler.fit_transform(Xm)).flatten()
        explained = pca.explained_variance_ratio_[0]
        print(f"[04] 매크로 PCA 설명분산  : {explained:.3f}")

        gsm_series = pd.Series(gsm_vals, index=Xm.index, name="gsm_pca")
        X = X.drop(columns=macro_group).join(gsm_series, how="left")
        pca_col = "gsm_pca"

    # ── 반복 VIF 제거 ─────────────────────────────────────────
    final_cols = iterative_vif_reduction(X)
    X_final    = X[final_cols]

    # ── 최종 VIF 계산 ─────────────────────────────────────────
    vif_after = compute_vif(X_final)
    vif_after["group"] = "kept"

    # 제거된 컬럼 기록
    removed = set(X.columns) - set(final_cols)
    removed_df = pd.DataFrame({
        "feature": list(removed),
        "vif":     [np.nan] * len(removed),
        "group":   ["removed"] * len(removed),
    })
    vif_summary = pd.concat([vif_after, removed_df], ignore_index=True)
    vif_summary = vif_summary.sort_values("vif", ascending=False, na_position="last")

    # ── 저장 ─────────────────────────────────────────────────
    vif_summary.to_csv(PROCESSED / "vif_results.csv", index=False, encoding="utf-8-sig")
    X_final.to_pickle(PROCESSED / "features_after_vif.pkl")

    print(f"[04] VIF 제거 후 최종 피처 수: {len(final_cols)}")
    print(f"[04] 제거된 피처 수          : {len(removed)}")
    if pca_col:
        print(f"[04] PCA 합산 추가          : {pca_col}")

    return X_final, vif_summary


if __name__ == "__main__":
    run()
    print("[04] 완료 → data/processed/features_after_vif.pkl 확인")
