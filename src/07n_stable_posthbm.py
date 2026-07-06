# ============================================================
# Script : 07n_stable_posthbm.py
# Input  : data/processed/features_linear_flat.pkl  (07i 산출)
# Output : data/processed/stable_posthbm_result.json
#
# 목적  : 07k 모델의 구조적 약점을 근본 원인에서 수정
#
# [약점 → 원인 → 개선]
#
#  약점 1 — 샘플 충분성 (Train/feat 5.5:1)
#   원인 : TOP_N_FEAT=15, Train=82 → 5.5:1 (권장 10:1 미달)
#   개선 : TOP_N_FEAT 15 → 8  → 82/8 = 10.25:1 충족
#
#  약점 2 — 모델 안정성 (반전 교정 필요)
#   원인 : class_weight='balanced' + Train 22% 양성
#          → 소수 클래스를 4.5배 오가중 → 예측 방향 반전
#   개선 : class_weight 제거 + Platt Scaling 교정
#          (Val에서 sigmoid 보정 — 분포 이동을 사후 보정)
#
#  약점 3 — C=0.0001 극단 정규화
#   원인 : logspace(-4, 1) 탐색 범위에 퇴화 영역 포함
#   개선 : logspace(-2, 2) 으로 좁혀 안정 영역만 탐색
#
#  약점 4 — Val 18개 기반 임계값 불안정
#   원인 : 18개 샘플로 PR-curve 최적화 → 노이즈 과적합
#   개선 : 고정 임계값 0.5 (Val 양성비 50%에 정합)
#
# 07k 대비 변경 요약:
#   TOP_N_FEAT       : 15 → 8
#   class_weight     : 'balanced' → None
#   C 탐색 범위     : logspace(-4,1) → logspace(-2,2,20)
#   임계값 전략     : PR-curve 최적화 → 고정 0.5
#   확률 보정       : 1-prob 반전 hack → Platt Scaling
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

TRAIN_START = pd.Timestamp("2023-07-01")
TRAIN_END   = pd.Timestamp("2024-07-01")
VAL_END     = pd.Timestamp("2025-01-01")
PURGE_DAYS  = 30
TOP_N_FEAT  = 8      # 15 → 8: Train/feat = 82/8 = 10.25:1 (권장 10:1 충족)
THRESHOLD   = 0.5    # 고정: Val 양성비 50%에 정합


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
# 피처 선택 (Train |point-biserial corr| 상위 N)
# ─────────────────────────────────────────────────────────────

def _select_features(X_tr: np.ndarray, y_tr: np.ndarray,
                     feat_cols: list[str],
                     top_n: int = TOP_N_FEAT,
                     ) -> tuple[list[int], list[str], list[float]]:
    corrs: list[float] = []
    for i in range(X_tr.shape[1]):
        try:
            r, _ = pointbiserialr(y_tr, X_tr[:, i])
            corrs.append(abs(float(r)))
        except Exception:
            corrs.append(0.0)
    corr_arr = np.array(corrs)
    n_select = min(top_n, len(feat_cols))
    top_idx  = list(np.argsort(corr_arr)[::-1][:n_select])
    selected = [feat_cols[i] for i in top_idx]
    sel_corr = [round(float(corr_arr[i]), 4) for i in top_idx]

    print(f"\n[07n] 피처 선택: {len(feat_cols)}D → {n_select}D")
    print(f"[07n] Train/feat 비율: {len(y_tr)}/{n_select} = {len(y_tr)/n_select:.1f}:1")
    for rank, (i, c) in enumerate(zip(top_idx, sel_corr), 1):
        print(f"[07n]   {rank:2d}. {feat_cols[i]} (|r|={c:.4f})")
    return top_idx, selected, sel_corr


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
    pos_ratio_true = float(y_true.mean())
    pos_ratio_pred = pos / len(y_true)
    print(f"[07n] {tag} AUC={auc:.4f}  MCC={mcc:.4f}  F1={f1:.4f}"
          f"  pred_pos={pos}/{len(y_true)} ({pos_ratio_pred:.1%})"
          f"  true_pos={pos_ratio_true:.1%}  thr={threshold:.3f}")
    return {"auc": auc, "mcc": mcc, "f1": f1,
            "n": len(y_true), "pred_pos": pos,
            "true_pos_ratio": round(pos_ratio_true, 4),
            "threshold": threshold}


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> dict:
    print("[07n] === Post-HBM 안정화 모델링 시작 (07k 개선판) ===")
    print(f"[07n] 개선 사항:")
    print(f"[07n]   1. TOP_N_FEAT 15 → 8  (Train/feat 10:1 충족)")
    print(f"[07n]   2. class_weight='balanced' 제거  (반전 원인 제거)")
    print(f"[07n]   3. C 탐색 logspace(-2,2,20)  (극단 영역 배제)")
    print(f"[07n]   4. Platt Scaling 보정  (분포 이동 사후 보정)")
    print(f"[07n]   5. 고정 임계값 0.5  (Val 18개 최적화 제거)")

    # ── 데이터 로드 ───────────────────────────────────────────
    df = pd.read_pickle(PROCESSED / "features_linear_flat.pkl")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    feat_cols = [c for c in df.columns if c != "y"]

    # Post-HBM 필터
    df_post = df[df.index >= TRAIN_START].copy()
    print(f"\n[07n] Post-HBM 전체: {len(df_post)}개 (레거시 {len(df)-len(df_post)}개 제외)")

    X_all = df_post[feat_cols].values.astype(float)
    y_all = df_post["y"].values.astype(int)
    idx   = df_post.index

    # ── 경계 Purging ──────────────────────────────────────────
    purge_mask = _purge(idx, TRAIN_END, VAL_END)
    n_purged = int(purge_mask.sum())
    if n_purged:
        keep = ~purge_mask
        X_all = X_all[keep]; y_all = y_all[keep]; idx = idx[keep]
        print(f"[07n] 경계 Purging (±{PURGE_DAYS}일): {n_purged}개 제거 → {len(y_all)}개 잔여")

    # ── Train / Val / Test 분할 ───────────────────────────────
    tr = idx < TRAIN_END
    va = (idx >= TRAIN_END) & (idx < VAL_END)
    te = idx >= VAL_END

    X_tr, y_tr = X_all[tr], y_all[tr]
    X_va, y_va = X_all[va], y_all[va]
    X_te, y_te = X_all[te], y_all[te]

    print(f"\n[07n] 데이터 분할:")
    print(f"[07n]   Train: {len(y_tr)}개  양성비={y_tr.mean():.1%}")
    print(f"[07n]   Val:   {len(y_va)}개  양성비={y_va.mean():.1%}")
    print(f"[07n]   Test:  {len(y_te)}개  양성비={y_te.mean():.1%}")

    if len(y_tr) < 5 or len(y_va) < 3:
        raise RuntimeError("[07n] 샘플 부족")

    # ── 피처 선택 (8D, 10:1 비율) ────────────────────────────
    top_idx, sel_feats, sel_corrs = _select_features(X_tr, y_tr, feat_cols, TOP_N_FEAT)
    X_tr_sel = X_tr[:, top_idx]
    X_va_sel = X_va[:, top_idx]
    X_te_sel = X_te[:, top_idx]

    # ── 표준화 (Train fit) ────────────────────────────────────
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_sel)
    X_va_s = scaler.transform(X_va_sel)
    X_te_s = scaler.transform(X_te_sel)

    # ── GridSearchCV (class_weight=None, 안정 C 범위) ────────
    # 개선 2: balanced 제거 → 자연 분포로 학습 (Platt가 분포 이동 보정)
    # 개선 3: logspace(-2, 2, 20) → C ∈ [0.01, 100], 퇴화 영역 배제
    c_vals = np.logspace(-2, 2, 20).tolist()
    param_grid = [
        {"penalty": ["l1"], "C": c_vals, "solver": ["liblinear"]},
        {"penalty": ["l2"], "C": c_vals, "solver": ["lbfgs"]},
    ]
    n_splits = min(3, max(2, len(y_tr) // 15))
    base = LogisticRegression(class_weight=None,   # 개선 2
                              max_iter=3000, random_state=42)
    gs   = GridSearchCV(base, param_grid, cv=TimeSeriesSplit(n_splits=n_splits),
                        scoring="roc_auc", n_jobs=-1, refit=True)

    print(f"\n[07n] GridSearchCV (Train={len(y_tr)}, n_splits={n_splits}, "
          f"C=[{min(c_vals):.2f}~{max(c_vals):.0f}]) ...")
    gs.fit(X_tr_s, y_tr)
    best_base = gs.best_estimator_
    print(f"[07n] 최적 HP: penalty={gs.best_params_['penalty']}"
          f"  C={gs.best_params_['C']:.4f}  CV AUC={gs.best_score_:.4f}")

    coef_norm = float(np.sum(np.abs(best_base.coef_[0])))
    print(f"[07n] 계수 L1 노름: {coef_norm:.6f}  (07k 대비 개선 여부 확인)")

    # ── Platt Scaling 보정 (Val 기반, 수동 구현) ─────────────
    # 개선 4: Val에서 sigmoid 보정 → 분포 이동 자동 흡수
    # class_weight=None으로 Train(22%)에 맞춰진 raw prob를
    # Val(50%)에 맞게 LR sigmoid 재보정 (Platt 1999 표준 방법)
    raw_va_prob = best_base.predict_proba(X_va_s)[:, 1]
    raw_te_prob = best_base.predict_proba(X_te_s)[:, 1]

    platt = LogisticRegression(penalty=None, max_iter=1000,
                               solver="lbfgs", random_state=42)
    platt.fit(raw_va_prob.reshape(-1, 1), y_va)
    cal_va_prob = platt.predict_proba(raw_va_prob.reshape(-1, 1))[:, 1]
    cal_te_prob = platt.predict_proba(raw_te_prob.reshape(-1, 1))[:, 1]
    print(f"[07n] Platt Scaling 완료 (Val n={len(y_va)})")

    # Val raw vs 보정 비교
    try:
        raw_va_auc = float(roc_auc_score(y_va, raw_va_prob))
        cal_va_auc = float(roc_auc_score(y_va, cal_va_prob))
    except Exception:
        raw_va_auc = cal_va_auc = float("nan")
    print(f"[07n]   Val AUC (raw)      : {raw_va_auc:.4f}")
    print(f"[07n]   Val AUC (보정 후)  : {cal_va_auc:.4f}")
    print(f"[07n]   반전 교정 필요 여부: {'NO (정상)' if raw_va_auc >= 0.48 else 'YES'}")

    # ── 평가 (고정 임계값 0.5) ────────────────────────────────
    print()
    val_r  = _evaluate(y_va, cal_va_prob, THRESHOLD, "Val ")
    te_prob = cal_te_prob
    test_r  = _evaluate(y_te, te_prob, THRESHOLD, "Test")

    # ── 피처 중요도 (base 모델 계수 기준) ────────────────────
    coefs      = pd.Series(best_base.coef_[0], index=sel_feats)
    importance = coefs.abs().sort_values(ascending=False)
    print(f"\n[07n] ── 선택 피처 중요도 ({len(sel_feats)}D) ──")
    for feat, val in importance.items():
        direction = "up" if coefs[feat] > 0 else "dn"
        print(f"[07n]   ({direction}) {feat}: {coefs[feat]:+.4f}")

    # ── Go/No-Go ──────────────────────────────────────────────
    m1 = test_r["auc"] >= 0.55
    m2 = test_r["mcc"] >= 0.10
    print(f"\n[07n] -- Go/No-Go ---")
    print(f"[07n]   Metric 1 (Test AUC >= 0.55): {'[PASS]' if m1 else '[FAIL]'} ({test_r['auc']:.4f})")
    print(f"[07n]   Metric 2 (Test MCC >= 0.10): {'[PASS]' if m2 else '[FAIL]'} ({test_r['mcc']:.4f})")

    # ── 07k 대비 비교 ──────────────────────────────────────────
    print(f"\n[07n] ── 07k vs 07n 비교 ──")
    print(f"[07n]   항목              07k      07n")
    print(f"[07n]   피처 수           15D      8D")
    print(f"[07n]   Train/feat 비율   5.5:1    10.3:1")
    print(f"[07n]   최적 C            0.0001   {gs.best_params_['C']:.4f}")
    print(f"[07n]   class_weight      balanced  None")
    print(f"[07n]   확률 보정         1-prob   Platt")
    print(f"[07n]   임계값 전략       PR최적화  고정0.5")
    print(f"[07n]   반전 필요 여부    YES       {'NO' if raw_va_auc >= 0.48 else 'YES'}")
    print(f"[07n]   Test AUC          0.6228   {test_r['auc']:.4f}")
    print(f"[07n]   Test MCC          0.1950   {test_r['mcc']:.4f}")

    result: dict = {
        "model":           "LogisticRegression_PostHBM_Stable",
        "vs_07k":          "개선판: 피처 8D, class_weight=None, Platt Scaling, C안정, 고정임계값",
        "train_start":     str(TRAIN_START.date()),
        "train_end":       str(TRAIN_END.date()),
        "val_end":         str(VAL_END.date()),
        "best_params": {
            "penalty": str(gs.best_params_["penalty"]),
            "C":       float(gs.best_params_["C"]),
            "solver":  str(gs.best_params_["solver"]),
        },
        "best_C":          float(gs.best_params_["C"]),
        "best_penalty":    str(gs.best_params_["penalty"]),
        "coef_l1_norm":    round(coef_norm, 6),
        "class_weight":    "None",
        "calibration":     "Platt (sigmoid, Val prefit)",
        "threshold":       THRESHOLD,
        "n_train":         int(len(y_tr)),
        "n_val":           int(len(y_va)),
        "n_test":          int(len(y_te)),
        "n_feat_input":    len(feat_cols),
        "n_feat_selected": len(sel_feats),
        "train_feat_ratio": round(len(y_tr) / len(sel_feats), 2),
        "selected_features": sel_feats,
        "feature_corr":    dict(zip(sel_feats, sel_corrs)),
        "val_auc_raw":     round(raw_va_auc, 4),
        "val_auc_calibrated": round(cal_va_auc, 4),
        "val_auc":         round(val_r["auc"],  4),
        "val_mcc":         round(val_r["mcc"],  4),
        "val_f1":          round(val_r["f1"],   4),
        "test_auc":        round(test_r["auc"], 4),
        "test_mcc":        round(test_r["mcc"], 4),
        "test_f1":         round(test_r["f1"],  4),
        "milestone_1_pass": bool(m1),
        "milestone_2_pass": bool(m2),
        "inversion_applied": False,
        "feature_importance": {
            k: {"abs_coef": round(float(v), 6), "coef": round(float(coefs[k]), 6)}
            for k, v in importance.items()
        },
        "comparison_07k": {
            "07k_test_auc": 0.6228, "07k_test_mcc": 0.1950,
            "07k_top_n_feat": 15, "07k_best_C": 0.0001,
            "07k_inversion": True, "07k_class_weight": "balanced",
            "07n_test_auc": round(test_r["auc"], 4),
            "07n_test_mcc": round(test_r["mcc"], 4),
            "07n_top_n_feat": TOP_N_FEAT, "07n_best_C": float(gs.best_params_["C"]),
            "07n_inversion": False, "07n_class_weight": "None",
        },
    }

    out = PROCESSED / "stable_posthbm_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[07n] → {out} 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[07n] 완료 → data/processed/stable_posthbm_result.json")