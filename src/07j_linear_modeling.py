# ============================================================
# Script : 07j_linear_modeling.py
# Input  : data/processed/features_linear_flat.pkl  (07i 산출)
# Output : data/processed/linear_model_result.json
#
# Note   : CITRAS-PIVOT-EXECUTION-PLAN Step 11
#          LogisticRegression (L1/L2) + GridSearchCV + 동적 임계값 최적화
#          features_linear_flat.pkl은 이미 이벤트 날짜별 t-1 피처가 담긴 DataFrame
#          (추가 t-1 시프트 불필요 — 07i에서 완료)
#
#          Go/No-Go 마일스톤:
#            Metric 1: Test AUC ≥ 0.55
#            Metric 2: Test MCC ≥ 0.10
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

TRAIN_END = pd.Timestamp("2023-01-01")
VAL_END   = pd.Timestamp("2024-01-01")
PURGE_DAYS = 45  # 경계 ±45일 이벤트 제거 (CAR_60 윈도우 겹침 방지)


# ─────────────────────────────────────────────────────────────
# 경계 Purging
# ─────────────────────────────────────────────────────────────

def _purge(index: pd.DatetimeIndex,
           train_end: pd.Timestamp,
           val_end: pd.Timestamp,
           days: int = PURGE_DAYS) -> np.ndarray:
    """경계 ±days 캘린더일 내 이벤트 마스크 (True = 제거 대상)."""
    td = pd.Timedelta(days=days)
    near_tv = (index >= train_end - td) & (index <= train_end + td)
    near_vt = (index >= val_end   - td) & (index <= val_end   + td)
    return np.array(near_tv | near_vt)


# ─────────────────────────────────────────────────────────────
# 임계값 최적화 (Val set 기준)
# ─────────────────────────────────────────────────────────────

def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Precision-Recall curve 기반 최적 임계값 (F1 최대화, 탐색 범위 [0.35, 0.65]).

    탐색 범위 제한 이유: 극단적 임계값(< 0.35 또는 > 0.65)은
    한쪽 클래스로의 전량 예측을 유발해 MCC=0 붕괴를 일으킴.
    """
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    # prec/rec: shape (n+1,), thr: shape (n,) → f1_thr을 thr과 동일 길이로 맞춤
    f1_thr = (2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8))

    valid_idx = np.where((thr >= 0.35) & (thr <= 0.65))[0]
    if len(valid_idx) > 0:
        best_valid_idx = valid_idx[int(np.argmax(f1_thr[valid_idx]))]
        return float(thr[best_valid_idx])
    return 0.5


# ─────────────────────────────────────────────────────────────
# 평가
# ─────────────────────────────────────────────────────────────

def _evaluate(y_true: np.ndarray, y_prob: np.ndarray,
              threshold: float, tag: str) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = float("nan")
    mcc = float(matthews_corrcoef(y_true, y_pred))
    f1  = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    pos = int(y_pred.sum())
    print(f"[07j] {tag} AUC={auc:.4f}  MCC={mcc:.4f}  F1={f1:.4f}"
          f"  pred_pos={pos}/{len(y_true)}  thr={threshold:.3f}")
    return {"auc": auc, "mcc": mcc, "f1": f1,
            "n": len(y_true), "pred_pos": pos, "threshold": threshold}


# ─────────────────────────────────────────────────────────────
# Test 세부 분할 분석
# ─────────────────────────────────────────────────────────────

def _yearly_test_breakdown(
    idx_te: pd.DatetimeIndex,
    y_te: np.ndarray,
    te_prob: np.ndarray,
    threshold: float,
) -> dict:
    """Test set을 반기·연도별로 분할해 AUC/MCC/F1 산출.

    목적: 모델 붕괴 시점(2024H1인지 2025인지)을 특정하여
    체제전환(Regime Shift) 발생 시기를 진단.
    """
    periods = {
        "2024H1": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-07-01")),
        "2024H2": (pd.Timestamp("2024-07-01"), pd.Timestamp("2025-01-01")),
        "2025"  : (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")),
    }

    print("\n[07j] ── Test Set 연도별 세부 분석 ──")
    breakdown: dict = {}
    for label, (start, end) in periods.items():
        mask = (idx_te >= start) & (idx_te < end)
        n = int(mask.sum())
        if n < 5:
            print(f"[07j]   {label}: 샘플 부족 ({n}개) — 스킵")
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
        pos = int(y_pred.sum())

        pos_ratio = float(y_sub.mean())
        print(f"[07j]   {label}: n={n:3d}  양성비={pos_ratio:.1%}  "
              f"AUC={auc:.4f}  MCC={mcc:.4f}  F1={f1:.4f}  pred_pos={pos}/{n}")
        breakdown[label] = {
            "n": n,
            "positive_ratio": round(pos_ratio, 4),
            "auc": round(auc, 4),
            "mcc": round(mcc, 4),
            "f1":  round(f1,  4),
            "pred_pos": pos,
        }

    return breakdown


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> dict:
    print("[07j] === Logistic Regression 모델링 시작 ===")

    # ── 데이터 로드 ───────────────────────────────────────────
    df = pd.read_pickle(PROCESSED / "features_linear_flat.pkl")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    feat_cols = [c for c in df.columns if c != "y"]
    X_all = df[feat_cols].values.astype(float)
    y_all = df["y"].values.astype(int)
    idx   = df.index

    print(f"[07j] 전체 이벤트: {len(df)}개  피처: {len(feat_cols)}D")
    print(f"[07j] 피처 목록: {feat_cols}")

    # ── 경계 Purging ──────────────────────────────────────────
    purge_mask = _purge(idx, TRAIN_END, VAL_END)
    n_purged = int(purge_mask.sum())
    if n_purged:
        keep = ~purge_mask
        X_all = X_all[keep]; y_all = y_all[keep]; idx = idx[keep]
        print(f"[07j] 경계 Purging: {n_purged}개 제거 → 잔여 {len(y_all)}개")

    # ── Train / Val / Test 분할 ───────────────────────────────
    tr = idx < TRAIN_END
    va = (idx >= TRAIN_END) & (idx < VAL_END)
    te = idx >= VAL_END

    X_tr, y_tr = X_all[tr], y_all[tr]
    X_va, y_va = X_all[va], y_all[va]
    X_te, y_te = X_all[te], y_all[te]

    print(f"\n[07j] 데이터 분할 (Purging 후)")
    print(f"[07j]   Train: {len(y_tr)}개  양성비={y_tr.mean():.1%}")
    print(f"[07j]   Val:   {len(y_va)}개  양성비={y_va.mean():.1%}")
    print(f"[07j]   Test:  {len(y_te)}개  양성비={y_te.mean():.1%}")

    if len(y_tr) < 10 or len(y_va) < 5:
        raise RuntimeError("[07j] 학습 데이터 부족 — labels_binary_h60.csv 확인")

    # ── 표준화 (Train 기준 fit) ───────────────────────────────
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    # ── GridSearchCV (Train 내 TimeSeriesSplit) ────────────────
    # L1 + L2 모두 탐색: L1은 변수 선택, L2는 상관 변수 억제
    param_grid = [
        {"penalty": ["l1"], "C": [0.001, 0.01, 0.1, 1.0, 10.0],
         "solver": ["liblinear"]},
        {"penalty": ["l2"], "C": [0.001, 0.01, 0.1, 1.0, 10.0],
         "solver": ["lbfgs"]},
    ]
    base = LogisticRegression(class_weight="balanced",
                              max_iter=2000, random_state=42)
    tscv = TimeSeriesSplit(n_splits=3)
    gs   = GridSearchCV(base, param_grid, cv=tscv,
                        scoring="roc_auc", n_jobs=-1, refit=True)

    print(f"\n[07j] GridSearchCV 실행 중 (Train={len(y_tr)}, TSS n_splits=3) ...")
    gs.fit(X_tr_s, y_tr)
    best = gs.best_estimator_
    print(f"[07j] 최적 HP: penalty={gs.best_params_['penalty']}  "
          f"C={gs.best_params_['C']:.4f}  CV AUC={gs.best_score_:.4f}")

    # ── Val 기준 임계값 최적화 ────────────────────────────────
    va_prob = best.predict_proba(X_va_s)[:, 1]
    opt_thr = _best_threshold(y_va, va_prob)
    print(f"[07j] Val 기준 최적 임계값: {opt_thr:.4f}  (기본 0.5 대비 교정)")

    # ── 평가 ─────────────────────────────────────────────────
    print()
    val_r   = _evaluate(y_va, va_prob, opt_thr, "Val ")
    te_prob = best.predict_proba(X_te_s)[:, 1]
    test_r  = _evaluate(y_te, te_prob, opt_thr, "Test")

    # ── Test 연도별 세부 분석 ──────────────────────────────────
    idx_te = idx[te]
    yearly_breakdown = _yearly_test_breakdown(idx_te, y_te, te_prob, opt_thr)

    # ── 피처 중요도 (|계수| 기준) ─────────────────────────────
    coefs      = pd.Series(best.coef_[0], index=feat_cols)
    importance = coefs.abs().sort_values(ascending=False)
    print(f"\n[07j] ── 피처 중요도 상위 10 (절대값 기준) ──")
    for feat, val in importance.head(10).items():
        direction = "▲" if coefs[feat] > 0 else "▼"
        print(f"[07j]   {direction} {feat}: {coefs[feat]:+.4f}")

    # graph_ 피처 랭크 확인
    graph_rank = {c: int(importance.index.get_loc(c)) + 1
                  for c in feat_cols if c.startswith("graph_") and c in importance.index}
    print(f"[07j] graph_ 피처 랭크: {graph_rank}")

    # ── Go/No-Go 판정 ─────────────────────────────────────────
    m1 = test_r["auc"] >= 0.55
    m2 = test_r["mcc"] >= 0.10
    print(f"\n[07j] -- Go/No-Go ---")
    print(f"[07j]   Metric 1 (Test AUC >= 0.55): {'[PASS]' if m1 else '[FAIL]'} ({test_r['auc']:.4f})")
    print(f"[07j]   Metric 2 (Test MCC >= 0.10): {'[PASS]' if m2 else '[FAIL]'} ({test_r['mcc']:.4f})")
    if m1 and m2:
        print("[07j] [GO] 새 파이프라인 Go -- 통계적 신호 검출 성공")
    elif not m1:
        print("[07j] [NO-GO] AUC 미달 -- 샘플 부족(n=145) 또는 2024~ 패러다임 변화 가능성")
        print("[07j]   -> SK하이닉스 앵커 추가로 이벤트 300개+ 확보 고려")
    else:
        print("[07j] [NO-GO] MCC 미달 -- 임계값 추가 조정 또는 클래스 불균형 확인")

    result = {
        "model":       "LogisticRegression",
        "best_params": {k: str(v) for k, v in gs.best_params_.items()},
        "best_C":      float(gs.best_params_["C"]),
        "best_penalty": str(gs.best_params_["penalty"]),
        "best_threshold": float(opt_thr),
        "n_train":  int(len(y_tr)),
        "n_val":    int(len(y_va)),
        "n_test":   int(len(y_te)),
        "val_auc":  round(val_r["auc"],  4),
        "val_mcc":  round(val_r["mcc"],  4),
        "val_f1":   round(val_r["f1"],   4),
        "test_auc": round(test_r["auc"], 4),
        "test_mcc": round(test_r["mcc"], 4),
        "test_f1":  round(test_r["f1"],  4),
        "milestone_1_pass": bool(m1),
        "milestone_2_pass": bool(m2),
        "feature_importance": {k: round(float(v), 6)
                               for k, v in importance.head(15).items()},
        "graph_feature_ranks": graph_rank,
        "test_yearly_breakdown": yearly_breakdown,
    }

    out = PROCESSED / "linear_model_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[07j] → {out} 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[07j] 완료 → data/processed/linear_model_result.json")