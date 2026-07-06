# ============================================================
# Script : 01_preprocessing.py
# Input  : data/processed/master_df.pkl
# Output : data/processed/clean_df.pkl
#          data/processed/missing_report.csv
# Note   : t=0 기준 = Tier 2 Up-day / SPI 임계치 돌파
#          X는 t-1 데이터만 사용 (Data Leakage 방지)
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import zscore

PROCESSED = Path(__file__).parent.parent / "data" / "processed"


def handle_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    결측 처리 규칙:
      ≤ 5일  → ffill
      6~20일 → 선형 보간
      > 20일 → 플래그 후 컬럼 유지 (수동 판단)
    """
    report_rows = []

    for col in df.columns:
        series = df[col]
        total_missing = series.isna().sum()
        if total_missing == 0:
            report_rows.append({"column": col, "missing_before": 0,
                                 "action": "none", "missing_after": 0})
            continue

        # 연속 결측 구간 최대 길이 계산
        na_mask = series.isna()
        consec = na_mask.astype(int)
        consec_groups = (consec != consec.shift()).cumsum()
        max_consec = consec[na_mask].groupby(consec_groups[na_mask]).count().max() if na_mask.any() else 0

        if max_consec <= 5:
            df[col] = series.ffill(limit=5)
            action = "ffill(≤5)"
        elif max_consec <= 20:
            df[col] = series.ffill(limit=5).interpolate(method="linear", limit_direction="forward")
            action = "interpolate(6~20)"
        else:
            action = "FLAG(>20일 결측 — 수동 확인)"

        missing_after = df[col].isna().sum()
        report_rows.append({
            "column":         col,
            "missing_before": int(total_missing),
            "max_consec":     int(max_consec),
            "action":         action,
            "missing_after":  int(missing_after),
        })

    report = pd.DataFrame(report_rows)
    return df, report


def winsorize(df: pd.DataFrame, threshold: float = 4.0) -> pd.DataFrame:
    """
    |z-score| > threshold 인 값을 0.1% / 99.9% 분위수로 클리핑.
    수급 컬럼(fb_, ib_, ss_)은 이상치 범위가 넓어 별도 threshold=6 적용.
    """
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if len(s) < 10:
            continue
        th = 6.0 if any(col.startswith(p) for p in ("fb_", "ib_", "ss_")) else threshold
        z = np.abs(zscore(s, nan_policy="omit"))
        if (z > th).any():
            lo = s.quantile(0.001)
            hi = s.quantile(0.999)
            df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def run():
    master_df = pd.read_pickle(PROCESSED / "master_df.pkl")

    # ── 결측 처리 ─────────────────────────────────────────────
    clean_df, report = handle_missing(master_df.copy())

    # ── 이상치 처리 ───────────────────────────────────────────
    clean_df = winsorize(clean_df)

    # ── 저장 ─────────────────────────────────────────────────
    clean_df.to_pickle(PROCESSED / "clean_df.pkl")
    report.to_csv(PROCESSED / "missing_report.csv", index=False, encoding="utf-8-sig")

    flagged = report[report["action"].str.startswith("FLAG")]
    print(f"[01] clean_df 크기      : {clean_df.shape}")
    print(f"[01] 처리 컬럼 수       : {len(report)}")
    print(f"[01] FLAG 컬럼 (>20일)  : {len(flagged)}개")
    if not flagged.empty:
        print(flagged[["column", "missing_before", "max_consec"]].to_string(index=False))

    # ── 결측 30% 초과 컬럼 명시적 제거 (PATCH E) ──────────────────
    MISSING_THRESHOLD = 0.30
    missing_ratio = clean_df.isna().sum() / len(clean_df)
    high_missing_cols = missing_ratio[missing_ratio > MISSING_THRESHOLD].index.tolist()
    print(f"\n[01] 결측 {MISSING_THRESHOLD*100:.0f}% 초과 컬럼: {len(high_missing_cols)}개")
    for col in high_missing_cols:
        print(f"     {col}: {missing_ratio[col]*100:.1f}%")
    if high_missing_cols:
        clean_df = clean_df.drop(columns=high_missing_cols)
        print(f"[01] 제거 후 clean_df 크기: {clean_df.shape}")
    # ──────────────────────────────────────────────────────────────

    return clean_df


if __name__ == "__main__":
    run()
    print("[01] 완료 → data/processed/clean_df.pkl 확인")
