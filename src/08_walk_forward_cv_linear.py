# ============================================================
# Script : 08_walk_forward_cv_linear.py
# Input  : data/processed/features_linear_flat.pkl  (07i 산출)
#          data/processed/linear_model_result.json   (07j 산출, best_C 로드용)
# Output : results/walk_forward_cv_linear_results.csv
#          results/walk_forward_cv_linear_summary.json
#
# Note   : CITRAS-PIVOT-EXECUTION-PLAN Step 12
#          4-Fold Expanding Window Walk-forward CV (Logistic Regression)
#          각 Fold: 경계 Purging → StandardScaler(Train fit) → LR 학습 → Val 평가
#          best_C: linear_model_result.json 우선 로드, 없으면 C=1.0 폴백
#
#          Go/No-Go 마일스톤:
#            Metric 3: Walk-forward 4-Fold 평균 AUC ≥ 0.60
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
RESULTS   = Path(__file__).parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

PURGE_DAYS = 45  # CAR_60 윈도우 경계 ±45일 퍼지

FOLDS = [
    {"fold": 1, "train_end": "2021-01-01", "val_end": "2022-01-01"},
    {"fold": 2, "train_end": "2022-01-01", "val_end": "2023-01-01"},
    {"fold": 3, "train_end": "2023-01-01", "val_end": "2024-01-01"},
    {"fold": 4, "train_end": "2024-01-01", "val_end": "2025-01-01"},
]


# ─────────────────────────────────────────────────────────────
# 경계 Purging
# ─────────────────────────────────────────────────────────────

def _purge(index: pd.DatetimeIndex,
           train_end: pd.Timestamp,
           val_end: pd.Timestamp,
           days: int = PURGE_DAYS) -> np.ndarray:
    td = pd.Timedelta(days=days)
    near_tv = (index >= train_end - td) & (index <= train_end + td)
    near_vt = (index >= val_end   - td) & (index <= val_end   + td)
    return np.array(near_tv | near_vt)


# ─────────────────────────────────────────────────────────────
# Fold 단위 실행
# ─────────────────────────────────────────────────────────────

def _run_fold(fold_info: dict,
              df: pd.DataFrame,
              feat_cols: list[str],
              best_C: float) -> dict:
    fold      = fold_info["fold"]
    train_end = pd.Timestamp(fold_info["train_end"])
    val_end   = pd.Timestamp(fold_info["val_end"])

    print(f"\n[08L] ── Fold {fold}  "
          f"Train: 2019~{train_end.year}  Val: {train_end.year}~{val_end.year} ──")

    idx = df.index

    # 경계 Purging (각 Fold의 train_end/val_end 기준)
    purge_mask = _purge(idx, train_end, val_end)
    n_purged   = int(purge_mask.sum())
    df_f = df[~purge_mask]
    idx_f = df_f.index
    if n_purged:
        print(f"[08L] Fold{fold}: 경계 Purging {n_purged}개 제거")

    tr_m = idx_f < train_end
    va_m = (idx_f >= train_end) & (idx_f < val_end)

    X_tr = df_f.loc[tr_m, feat_cols].values.astype(float)
    y_tr = df_f.loc[tr_m, "y"].values.astype(int)
    X_va = df_f.loc[va_m, feat_cols].values.astype(float)
    y_va = df_f.loc[va_m, "y"].values.astype(int)

    n_tr, n_va = len(y_tr), len(y_va)
    print(f"[08L] Fold{fold}: n_train={n_tr}  n_val={n_va}  "
          f"val_pos={y_va.mean():.1%}")

    if n_tr < 10 or n_va < 5:
        print(f"[08L] Fold{fold}: 데이터 부족 — 스킵")
        return {"fold": fold, "val_auc": float("nan"),
                "val_mcc": float("nan"), "val_f1": float("nan"),
                "n_train": n_tr, "n_val": n_va, "error": "insufficient_data"}

    if int((y_tr == 1).sum()) < 3:
        print(f"[08L] Fold{fold}: Train 양성 샘플 부족 — 스킵")
        return {"fold": fold, "val_auc": float("nan"),
                "val_mcc": float("nan"), "val_f1": float("nan"),
                "n_train": n_tr, "n_val": n_va, "error": "insufficient_positives"}

    # 표준화 (Train fit)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    # LogisticRegression (best_C 고정 — 사전 등록 HP)
    model = LogisticRegression(
        C=best_C,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )
    model.fit(X_tr_s, y_tr)

    va_prob = model.predict_proba(X_va_s)[:, 1]

    # 임계값: 0.5 고정 (Walk-forward는 Val 기반 최적화 금지 — 데이터 스누핑 방지)
    va_pred = (va_prob >= 0.5).astype(int)

    try:
        val_auc = float(roc_auc_score(y_va, va_prob))
    except Exception:
        val_auc = float("nan")
    val_mcc = float(matthews_corrcoef(y_va, va_pred))
    val_f1  = float(f1_score(y_va, va_pred, average="binary", zero_division=0))

    print(f"[08L] Fold{fold}: Val AUC={val_auc:.4f}  MCC={val_mcc:.4f}  F1={val_f1:.4f}")

    return {
        "fold":      fold,
        "train_end": fold_info["train_end"],
        "val_end":   fold_info["val_end"],
        "n_train":   n_tr,
        "n_val":     n_va,
        "val_auc":   val_auc,
        "val_mcc":   val_mcc,
        "val_f1":    val_f1,
    }


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> dict:
    print("[08L] === Walk-forward CV (Logistic Regression) 시작 ===")

    # ── 데이터 로드 ───────────────────────────────────────────
    df = pd.read_pickle(PROCESSED / "features_linear_flat.pkl")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()
    feat_cols = [c for c in df.columns if c != "y"]

    print(f"[08L] 전체 이벤트: {len(df)}개  피처: {len(feat_cols)}D")

    # ── best_C: 07j 결과 우선 로드 ───────────────────────────
    best_C = 1.0
    lr_result_path = PROCESSED / "linear_model_result.json"
    if lr_result_path.exists():
        with open(lr_result_path, encoding="utf-8") as f:
            lr_res = json.load(f)
        best_C = float(lr_res.get("best_C", 1.0))
        print(f"[08L] best_C 로드: {best_C}  (linear_model_result.json)")
    else:
        print(f"[08L] best_C 폴백: {best_C}  (07j 미실행)")

    print(f"[08L] 고정 HP: penalty=l2  C={best_C}  class_weight=balanced")

    # ── 4-Fold 실행 ───────────────────────────────────────────
    fold_records = []
    for fold_info in FOLDS:
        rec = _run_fold(fold_info, df, feat_cols, best_C)
        fold_records.append(rec)

    # ── 집계 ─────────────────────────────────────────────────
    results_df = pd.DataFrame(fold_records)
    results_df.to_csv(
        RESULTS / "walk_forward_cv_linear_results.csv",
        index=False, encoding="utf-8-sig",
    )

    valid = results_df.dropna(subset=["val_auc", "val_mcc"])
    n_valid = len(valid)

    if n_valid == 0:
        print("[08L] 유효 Fold 없음 — 집계 불가")
        return {}

    mean_auc = float(valid["val_auc"].mean())
    std_auc  = float(valid["val_auc"].std(ddof=1)) if n_valid > 1 else 0.0
    mean_mcc = float(valid["val_mcc"].mean())
    std_mcc  = float(valid["val_mcc"].std(ddof=1)) if n_valid > 1 else 0.0

    # 95% CI = mean ± 1.96 * std / sqrt(n)
    se_auc = std_auc / (n_valid ** 0.5 + 1e-10)
    se_mcc = std_mcc / (n_valid ** 0.5 + 1e-10)

    # Go/No-Go Metric 3
    m3 = mean_auc >= 0.60

    print(f"\n[08L] == Walk-forward CV 결과 ==")
    print(f"[08L] AUC: {mean_auc:.4f} +- {std_auc:.4f}  "
          f"[95% CI: {mean_auc - 1.96*se_auc:.4f}~{mean_auc + 1.96*se_auc:.4f}]")
    print(f"[08L] MCC: {mean_mcc:.4f} +- {std_mcc:.4f}  "
          f"[95% CI: {mean_mcc - 1.96*se_mcc:.4f}~{mean_mcc + 1.96*se_mcc:.4f}]")
    print(f"[08L] Fold AUC: {valid['val_auc'].tolist()}")
    print(f"[08L] Fold MCC: {valid['val_mcc'].tolist()}")
    print(f"\n[08L] Metric 3 (WF 평균 AUC >= 0.60): "
          f"{'[PASS]' if m3 else '[FAIL]'} ({mean_auc:.4f})")

    summary = {
        "model":            "LogisticRegression",
        "n_folds":          len(FOLDS),
        "n_valid_folds":    n_valid,
        "best_C_used":      best_C,
        "mean_val_auc":     round(mean_auc, 4),
        "std_val_auc":      round(std_auc,  4),
        "ci95_auc_lo":      round(mean_auc - 1.96 * se_auc, 4),
        "ci95_auc_hi":      round(mean_auc + 1.96 * se_auc, 4),
        "mean_val_mcc":     round(mean_mcc, 4),
        "std_val_mcc":      round(std_mcc,  4),
        "ci95_mcc_lo":      round(mean_mcc - 1.96 * se_mcc, 4),
        "ci95_mcc_hi":      round(mean_mcc + 1.96 * se_mcc, 4),
        "fold_auc_list":    valid["val_auc"].round(4).tolist(),
        "fold_mcc_list":    valid["val_mcc"].round(4).tolist(),
        "milestone_3_pass": bool(m3),
    }

    out = RESULTS / "walk_forward_cv_linear_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[08L] → {out} 저장 완료")
    return summary


if __name__ == "__main__":
    run()
    print("[08L] 완료 → results/walk_forward_cv_linear_summary.json")