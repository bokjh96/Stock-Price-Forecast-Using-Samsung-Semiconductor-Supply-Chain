# ============================================================
# Step 08 : 로지스틱 회귀 모델링
# Origin  : src/07j_linear_modeling.py
# Input   : data/processed/features_linear_flat.pkl  (07 산출)
# Output  : data/processed/linear_model_result.json
#
# Note    : LogisticRegression (L1/L2) + GridSearchCV + 동적 임계값 최적화
#           Train: ~2023-01-01 / Val: 2023~2024 / Test: 2024~
#           경계 ±45일 Purging (CAR_60 윈도우 겹침 방지)
#
# Go/No-Go:
#   Metric 1: Test AUC ≥ 0.55
#   Metric 2: Test MCC ≥ 0.10
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

TRAIN_END  = pd.Timestamp("2023-01-01")
VAL_END    = pd.Timestamp("2024-01-01")
PURGE_DAYS = 45


def _purge(index, train_end, val_end, days=PURGE_DAYS):
    td      = pd.Timedelta(days=days)
    near_tv = (index >= train_end - td) & (index <= train_end + td)
    near_vt = (index >= val_end   - td) & (index <= val_end   + td)
    return np.array(near_tv | near_vt)


def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Precision-Recall curve 기반 최적 임계값 (F1 최대, 탐색 범위 [0.35, 0.65])."""
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1_thr = (2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8))
    valid_idx = np.where((thr >= 0.35) & (thr <= 0.65))[0]
    if len(valid_idx) > 0:
        return float(thr[valid_idx[int(np.argmax(f1_thr[valid_idx]))]])
    return 0.5


def _evaluate(y_true, y_prob, threshold, tag):
    y_pred = (y_prob >= threshold).astype(int)
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = float("nan")
    mcc = float(matthews_corrcoef(y_true, y_pred))
    f1  = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    pos = int(y_pred.sum())
    print(f"[08] {tag} AUC={auc:.4f}  MCC={mcc:.4f}  F1={f1:.4f}  "
          f"pred_pos={pos}/{len(y_true)}  thr={threshold:.3f}")
    return {"auc": auc, "mcc": mcc, "f1": f1, "n": len(y_true), "pred_pos": pos, "threshold": threshold}


def _yearly_breakdown(idx_te, y_te, te_prob, threshold):
    periods = {
        "2024H1": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-07-01")),
        "2024H2": (pd.Timestamp("2024-07-01"), pd.Timestamp("2025-01-01")),
        "2025"  : (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")),
    }
    print("\n[08] ── Test Set 연도별 세부 분석 ──")
    breakdown = {}
    for label, (start, end) in periods.items():
        mask = (idx_te >= start) & (idx_te < end)
        n = int(mask.sum())
        if n < 5:
            continue
        y_sub  = y_te[mask]
        p_sub  = te_prob[mask]
        y_pred = (p_sub >= threshold).astype(int)
        try:
            auc = float(roc_auc_score(y_sub, p_sub))
        except Exception:
            auc = float("nan")
        mcc = float(matthews_corrcoef(y_sub, y_pred))
        f1  = float(f1_score(y_sub, y_pred, average="binary", zero_division=0))
        pos_ratio = float(y_sub.mean())
        print(f"[08]   {label}: n={n:3d}  양성비={pos_ratio:.1%}  "
              f"AUC={auc:.4f}  MCC={mcc:.4f}  F1={f1:.4f}  pred_pos={int(y_pred.sum())}/{n}")
        breakdown[label] = {
            "n": n, "positive_ratio": round(pos_ratio, 4),
            "auc": round(auc, 4), "mcc": round(mcc, 4), "f1": round(f1, 4),
            "pred_pos": int(y_pred.sum()),
        }
    return breakdown


def run() -> dict:
    print("[08] === Logistic Regression 모델링 시작 ===")

    df = pd.read_pickle(PROCESSED / "features_linear_flat.pkl")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    feat_cols = [c for c in df.columns if c != "y"]
    X_all = df[feat_cols].values.astype(float)
    y_all = df["y"].values.astype(int)
    idx   = df.index

    print(f"[08] 전체 이벤트: {len(df)}개  피처: {len(feat_cols)}D")

    purge_mask = _purge(idx, TRAIN_END, VAL_END)
    n_purged   = int(purge_mask.sum())
    if n_purged:
        keep  = ~purge_mask
        X_all = X_all[keep]; y_all = y_all[keep]; idx = idx[keep]
        print(f"[08] 경계 Purging: {n_purged}개 제거 → 잔여 {len(y_all)}개")

    tr = idx < TRAIN_END
    va = (idx >= TRAIN_END) & (idx < VAL_END)
    te = idx >= VAL_END

    X_tr, y_tr = X_all[tr], y_all[tr]
    X_va, y_va = X_all[va], y_all[va]
    X_te, y_te = X_all[te], y_all[te]

    print(f"\n[08] Train: {len(y_tr)}개 ({y_tr.mean():.1%})  "
          f"Val: {len(y_va)}개 ({y_va.mean():.1%})  "
          f"Test: {len(y_te)}개 ({y_te.mean():.1%})")

    if len(y_tr) < 10 or len(y_va) < 5:
        raise RuntimeError("[08] 학습 데이터 부족")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    param_grid = [
        {"penalty": ["l1"], "C": [0.001, 0.01, 0.1, 1.0, 10.0], "solver": ["liblinear"]},
        {"penalty": ["l2"], "C": [0.001, 0.01, 0.1, 1.0, 10.0], "solver": ["lbfgs"]},
    ]
    base = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    tscv = TimeSeriesSplit(n_splits=3)
    gs   = GridSearchCV(base, param_grid, cv=tscv, scoring="roc_auc", n_jobs=-1, refit=True)

    print(f"\n[08] GridSearchCV 실행 중 ...")
    gs.fit(X_tr_s, y_tr)
    best = gs.best_estimator_
    print(f"[08] 최적 HP: penalty={gs.best_params_['penalty']}  "
          f"C={gs.best_params_['C']:.4f}  CV AUC={gs.best_score_:.4f}")

    va_prob = best.predict_proba(X_va_s)[:, 1]
    opt_thr = _best_threshold(y_va, va_prob)
    print(f"[08] Val 기준 최적 임계값: {opt_thr:.4f}")

    print()
    val_r   = _evaluate(y_va, va_prob, opt_thr, "Val ")
    te_prob = best.predict_proba(X_te_s)[:, 1]
    test_r  = _evaluate(y_te, te_prob, opt_thr, "Test")

    idx_te         = idx[te]
    yearly_breakdown = _yearly_breakdown(idx_te, y_te, te_prob, opt_thr)

    coefs      = pd.Series(best.coef_[0], index=feat_cols)
    importance = coefs.abs().sort_values(ascending=False)
    print(f"\n[08] ── 피처 중요도 상위 10 ──")
    for feat, val in importance.head(10).items():
        direction = "▲" if coefs[feat] > 0 else "▼"
        print(f"[08]   {direction} {feat}: {coefs[feat]:+.4f}")

    m1 = test_r["auc"] >= 0.55
    m2 = test_r["mcc"] >= 0.10
    print(f"\n[08] Metric 1 (Test AUC >= 0.55): {'[PASS]' if m1 else '[FAIL]'} ({test_r['auc']:.4f})")
    print(f"[08] Metric 2 (Test MCC >= 0.10): {'[PASS]' if m2 else '[FAIL]'} ({test_r['mcc']:.4f})")

    graph_rank = {c: int(importance.index.get_loc(c)) + 1
                  for c in feat_cols if c.startswith("graph_") and c in importance.index}

    result = {
        "model": "LogisticRegression",
        "best_params":    {k: str(v) for k, v in gs.best_params_.items()},
        "best_C":         float(gs.best_params_["C"]),
        "best_penalty":   str(gs.best_params_["penalty"]),
        "best_threshold": float(opt_thr),
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)), "n_test": int(len(y_te)),
        "val_auc":  round(val_r["auc"],  4), "val_mcc":  round(val_r["mcc"],  4),
        "test_auc": round(test_r["auc"], 4), "test_mcc": round(test_r["mcc"], 4),
        "milestone_1_pass": bool(m1), "milestone_2_pass": bool(m2),
        "feature_importance": {k: round(float(v), 6) for k, v in importance.head(15).items()},
        "graph_feature_ranks": graph_rank,
        "test_yearly_breakdown": yearly_breakdown,
    }

    out = PROCESSED / "linear_model_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[08] → {out} 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[08] 완료 → data/processed/linear_model_result.json")