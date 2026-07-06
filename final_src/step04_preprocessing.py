# ============================================================
# Step 04 : 전처리
# Origin  : src/01_preprocessing.py
# Input   : data/processed/master_df.pkl
# Output  : data/processed/clean_df.pkl
#           data/processed/missing_report.csv
# Note    : 결측 처리 규칙 — ≤5일: ffill, 6~20일: 보간, >20일: FLAG
#           이상치 처리 — |z-score| > 4σ → 0.1%/99.9% 클리핑
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import zscore

PROCESSED = Path(__file__).parent.parent / "data" / "processed"


def handle_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    report_rows = []

    for col in df.columns:
        series = df[col]
        total_missing = series.isna().sum()
        if total_missing == 0:
            report_rows.append({"column": col, "missing_before": 0,
                                 "action": "none", "missing_after": 0})
            continue

        na_mask = series.isna()
        consec  = na_mask.astype(int)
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
    """수급 컬럼(fb_, ib_, ss_)은 이상치 범위가 넓어 threshold=6 적용."""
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

    clean_df, report = handle_missing(master_df.copy())
    clean_df = winsorize(clean_df)

    clean_df.to_pickle(PROCESSED / "clean_df.pkl")
    report.to_csv(PROCESSED / "missing_report.csv", index=False, encoding="utf-8-sig")

    flagged = report[report["action"].str.startswith("FLAG")]
    print(f"[04] clean_df 크기      : {clean_df.shape}")
    print(f"[04] 처리 컬럼 수       : {len(report)}")
    print(f"[04] FLAG 컬럼 (>20일)  : {len(flagged)}개")
    if not flagged.empty:
        print(flagged[["column", "missing_before", "max_consec"]].to_string(index=False))

    MISSING_THRESHOLD = 0.30
    missing_ratio = clean_df.isna().sum() / len(clean_df)
    high_missing_cols = missing_ratio[missing_ratio > MISSING_THRESHOLD].index.tolist()
    print(f"\n[04] 결측 {MISSING_THRESHOLD*100:.0f}% 초과 컬럼: {len(high_missing_cols)}개")
    if high_missing_cols:
        clean_df = clean_df.drop(columns=high_missing_cols)
        print(f"[04] 제거 후 clean_df 크기: {clean_df.shape}")

    return clean_df


if __name__ == "__main__":
    run()
    print("[04] 완료 → data/processed/clean_df.pkl 확인")