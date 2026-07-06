# ============================================================
# Script : 07k_posthbm_modeling.py
# Input  : data/processed/features_linear_flat.pkl  (07i 산출)
# Output : data/processed/posthbm_model_result.json
#
# Note   : CITRAS-PIVOT-FINAL-POST-HBM
#          HBM/AI 체제 전환(2023.07~) 이후 데이터만으로 재구축한 모델
#
#          데이터 분할:
#            Train : 2023-07-01 ~ 2024-06-30  (약 12개월)
#            Val   : 2024-07-01 ~ 2024-12-31  (약  6개월)
#            Test  : 2025-01-01 ~              (약  5개월)
#
#          소형 샘플 대응 전략:
#            1. 레거시(2019~2023H1) 완전 배제 — 이질 패턴 오염 차단
#            2. 피처 사전 선택: Train |corr| 상위 TOP_N_FEAT 개
#            3. C 탐색 강화 규제: logspace(-4, 0)
#            4. L2 비중 확대 (계수 0화 억제)
#            5. 퇴화 감지 시 L2 C=0.01 Ridge 강제 전환
#            6. PURGE_DAYS 30일 (45일에서 축소)
#
#          Milestone: Test AUC >= 0.55  /  Test MCC >= 0.10
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

TRAIN_START = pd.Timestamp("2023-07-01")  # 레거시 데이터 차단 시작점
TRAIN_END   = pd.Timestamp("2024-07-01")  # Val 시작 (Val_Start = 2024-07-01)
VAL_END     = pd.Timestamp("2025-01-01")  # Test 시작 (Test_Start = 2025-01-01)
PURGE_DAYS  = 30                          # 45 -> 30 (소형 샘플 보존)
TOP_N_FEAT  = 15                          # 피처 사전 선택 수
RIDGE_FALLBACK_C = 0.01                   # 퇴화 시 Ridge 강제 C


# ─────────────────────────────────────────────────────────────
# 경계 Purging (Train/Val 경계, Val/Test 경계만 적용)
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
# 피처 사전 선택 (Train set 기반 |point-biserial corr| 상위 N)
# ─────────────────────────────────────────────────────────────

def _select_features(X_tr: np.ndarray, y_tr: np.ndarray,
                     feat_cols: list[str],
                     top_n: int = TOP_N_FEAT,
                     ) -> tuple[list[int], list[str]]:
    """Train set의 |point-biserial corr| 기준 상위 top_n 피처 반환."""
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

    print(f"\n[07k] 피처 사전 선택: {len(feat_cols)}D -> {n_select}D (|corr| 기준)")
    print("[07k] 선택 피처 상위 10 (|r| 내림차순):")
    for rank, i in enumerate(top_idx[:10], 1):
        print(f"[07k]   {rank:2d}. {feat_cols[i]}: |r|={corr_arr[i]:.4f}")
    if len(top_idx) > 10:
        print(f"[07k]   ... 외 {len(top_idx)-10}개")
    return top_idx, selected


# ─────────────────────────────────────────────────────────────
# 임계값 최적화 (Val 기준, [0.35, 0.65] 제한)
# ─────────────────────────────────────────────────────────────

def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1_thr = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
    valid_idx = np.where((thr >= 0.35) & (thr <= 0.65))[0]
    if len(valid_idx) > 0:
        best = valid_idx[int(np.argmax(f1_thr[valid_idx]))]
        return float(thr[best])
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
    print(f"[07k] {tag} AUC={auc:.4f}  MCC={mcc:.4f}  F1={f1:.4f}"
          f"  pred_pos={pos}/{len(y_true)}  thr={threshold:.3f}")
    return {"auc": auc, "mcc": mcc, "f1": f1,
            "n": len(y_true), "pred_pos": pos, "threshold": threshold}


# ─────────────────────────────────────────────────────────────
# AI 피처 랭크 확인 (Task 3)
# ─────────────────────────────────────────────────────────────

_AI_KEYWORDS = ["aig_", "khbm_", "k_hbm", "cloud_big4", "spread_ai", "spread_nvda"]


def _check_ai_features(importance: pd.Series, coefs: pd.Series) -> dict:
    top5 = list(importance.head(5).index)
    ai_ranks: dict = {}

    for feat in importance.index:
        if any(kw in feat for kw in _AI_KEYWORDS):
            rank = int(importance.index.get_loc(feat)) + 1
            ai_ranks[feat] = {
                "rank": rank,
                "coef": round(float(coefs[feat]), 6),
            }

    top5_ai = [f for f in top5 if any(kw in f for kw in _AI_KEYWORDS)]

    print("\n[07k] ── AI 피처 랭크 (Task 3 체크) ──")
    if ai_ranks:
        for feat, info in sorted(ai_ranks.items(), key=lambda x: x[1]["rank"]):
            d = "up" if info["coef"] > 0 else "dn"
            print(f"[07k]   [{info['rank']:2d}위] ({d}) {feat}: {info['coef']:+.4f}")
    else:
        print("[07k]   AI 피처가 선택된 피처 내에 없음")

    if top5_ai:
        print(f"[07k] Task 3 PASS: AI 피처 상위 5위 진입 -> {top5_ai}")
    else:
        print("[07k] Task 3 WARN: AI 피처 상위 5위 미진입 -> 레거시 피처 우세")

    return ai_ranks


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> dict:
    print("[07k] === Post-HBM 모델링 시작 ===")
    print(f"[07k] Train : {TRAIN_START.date()} ~ {TRAIN_END.date()}")
    print(f"[07k] Val   : {TRAIN_END.date()} ~ {VAL_END.date()}")
    print(f"[07k] Test  : {VAL_END.date()} ~ 현재")

    # ── 데이터 로드 ───────────────────────────────────────────
    df = pd.read_pickle(PROCESSED / "features_linear_flat.pkl")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    feat_cols = [c for c in df.columns if c != "y"]
    print(f"\n[07k] 전체 이벤트: {len(df)}개  피처: {len(feat_cols)}D")
    print(f"[07k] 피처 목록: {feat_cols}")

    # ── Post-HBM 필터: TRAIN_START 이전 레거시 데이터 완전 배제 ──
    df_post = df[df.index >= TRAIN_START].copy()
    n_excluded = len(df) - len(df_post)
    print(f"\n[07k] 레거시 배제: {n_excluded}개 제거 (< {TRAIN_START.date()})")
    print(f"[07k] Post-HBM 이벤트: {len(df_post)}개")

    X_all = df_post[feat_cols].values.astype(float)
    y_all = df_post["y"].values.astype(int)
    idx   = df_post.index

    # ── 경계 Purging (±30일) ──────────────────────────────────
    purge_mask = _purge(idx, TRAIN_END, VAL_END)
    n_purged = int(purge_mask.sum())
    if n_purged:
        keep = ~purge_mask
        X_all = X_all[keep]; y_all = y_all[keep]; idx = idx[keep]
        print(f"[07k] 경계 Purging (±{PURGE_DAYS}일): {n_purged}개 제거 -> 잔여 {len(y_all)}개")

    # ── Train / Val / Test 분할 ───────────────────────────────
    tr = idx < TRAIN_END
    va = (idx >= TRAIN_END) & (idx < VAL_END)
    te = idx >= VAL_END

    X_tr, y_tr = X_all[tr], y_all[tr]
    X_va, y_va = X_all[va], y_all[va]
    X_te, y_te = X_all[te], y_all[te]

    print(f"\n[07k] 분할 결과 (Post-HBM, Purging 후)")
    print(f"[07k]   Train: {len(y_tr):3d}개  양성비={y_tr.mean():.1%}")
    print(f"[07k]   Val:   {len(y_va):3d}개  양성비={y_va.mean():.1%}")
    print(f"[07k]   Test:  {len(y_te):3d}개  양성비={y_te.mean():.1%}" if len(y_te) > 0
          else "[07k]   Test:    0개  (2025년 이벤트 없음)")

    if len(y_tr) < 5:
        raise RuntimeError("[07k] Train 샘플 부족 (< 5)")
    if len(y_va) < 3:
        raise RuntimeError("[07k] Val 샘플 부족 (< 3)")

    # ── 피처 사전 선택 (Train |corr| 상위 TOP_N_FEAT) ─────────
    top_idx, sel_feat_cols = _select_features(X_tr, y_tr, feat_cols, TOP_N_FEAT)
    X_tr_sel = X_tr[:, top_idx]
    X_va_sel = X_va[:, top_idx]
    X_te_sel = X_te[:, top_idx] if len(y_te) > 0 else np.empty((0, len(top_idx)))

    # ── 표준화 (Train 기준 fit) ───────────────────────────────
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_sel)
    X_va_s = scaler.transform(X_va_sel)
    X_te_s = scaler.transform(X_te_sel) if len(y_te) > 0 else X_te_sel

    # ── GridSearchCV ──────────────────────────────────────────
    # L1: 강화 규제 (logspace -4 ~ 0, 10단계)
    # L2: 넓은 범위 (logspace -4 ~ 1, 15단계) — 소형 샘플 안정성
    c_l1 = np.logspace(-4, 0, 10).tolist()
    c_l2 = np.logspace(-4, 1, 15).tolist()
    param_grid = [
        {"penalty": ["l1"], "C": c_l1, "solver": ["liblinear"]},
        {"penalty": ["l2"], "C": c_l2, "solver": ["lbfgs"]},
    ]

    # TimeSeriesSplit: 샘플 수에 따라 n_splits 자동 조정
    n_splits = min(3, max(2, len(y_tr) // 15))
    base = LogisticRegression(class_weight="balanced",
                              max_iter=3000, random_state=42)
    gs   = GridSearchCV(base, param_grid, cv=TimeSeriesSplit(n_splits=n_splits),
                        scoring="roc_auc", n_jobs=-1, refit=True)

    print(f"\n[07k] GridSearchCV 실행 중 (Train={len(y_tr)}, TSS n_splits={n_splits}) ...")
    gs.fit(X_tr_s, y_tr)
    best = gs.best_estimator_
    print(f"[07k] 최적 HP: penalty={gs.best_params_['penalty']}  "
          f"C={gs.best_params_['C']:.6f}  CV AUC={gs.best_score_:.4f}")

    # ── 퇴화 감지 및 Ridge 강제 전환 ─────────────────────────
    coef_l1_norm = float(np.sum(np.abs(best.coef_[0])))
    is_degenerate = coef_l1_norm < 1e-6
    fallback_used = False
    if is_degenerate:
        print(f"[07k] [경고] 계수 전부 0 (|coef|={coef_l1_norm:.2e}) -> Ridge 강제 전환")
        ridge = LogisticRegression(
            penalty="l2", C=RIDGE_FALLBACK_C,
            class_weight="balanced", max_iter=3000,
            random_state=42, solver="lbfgs",
        )
        ridge.fit(X_tr_s, y_tr)
        best = ridge
        fallback_used = True
        coef_l1_norm = float(np.sum(np.abs(best.coef_[0])))
        print(f"[07k] Ridge(C={RIDGE_FALLBACK_C}) 적용 후 |coef|={coef_l1_norm:.4f}")

    # ── Val 기준 임계값 최적화 ────────────────────────────────
    va_prob = best.predict_proba(X_va_s)[:, 1]
    opt_thr = _best_threshold(y_va, va_prob)
    print(f"[07k] Val 기준 최적 임계값: {opt_thr:.4f}")

    # ── 반전(Inversion) 감지 ─────────────────────────────────
    # Train 양성비 << Val 양성비: 체제 전환 시 모델이 방향을 반대로 학습할 수 있음.
    # AUC < 0.5 → 예측 방향 반전 → 1-prob로 교정.
    try:
        from sklearn.metrics import roc_auc_score as _auc
        va_auc_raw = float(_auc(y_va, va_prob))
    except Exception:
        va_auc_raw = 0.5

    inversion_applied = False
    if va_auc_raw < 0.48:  # AUC < 0.5에 근접: 반전 의심
        va_auc_inv = float(_auc(y_va, 1 - va_prob))
        if va_auc_inv > va_auc_raw:
            print(f"\n[07k] [반전 감지] Val AUC_raw={va_auc_raw:.4f} < AUC_inv={va_auc_inv:.4f}")
            print("[07k] -> 예측 방향 반전 적용 (1 - prob). 체제 전환 레이블 이동 원인.")
            va_prob    = 1.0 - va_prob
            inversion_applied = True
            opt_thr = _best_threshold(y_va, va_prob)
        else:
            print(f"[07k] Val AUC={va_auc_raw:.4f} (반전 불필요)")

    # ── 평가 ─────────────────────────────────────────────────
    print()
    val_r = _evaluate(y_va, va_prob, opt_thr, "Val ")

    if len(y_te) > 0:
        te_prob = best.predict_proba(X_te_s)[:, 1]
        if inversion_applied:
            te_prob = 1.0 - te_prob
        test_r  = _evaluate(y_te, te_prob, opt_thr, "Test")
    else:
        print("[07k] Test 샘플 0 -> Test 평가 생략")
        te_prob = np.array([])
        test_r  = {"auc": float("nan"), "mcc": float("nan"), "f1": float("nan"),
                   "n": 0, "pred_pos": 0, "threshold": opt_thr}

    # ── 피처 중요도 ────────────────────────────────────────────
    coefs      = pd.Series(best.coef_[0], index=sel_feat_cols)
    importance = coefs.abs().sort_values(ascending=False)
    print(f"\n[07k] ── 선택 피처 중요도 ({len(sel_feat_cols)}D) ──")
    for feat, val in importance.items():
        direction = "up" if coefs[feat] > 0 else "dn"
        print(f"[07k]   ({direction}) {feat}: {coefs[feat]:+.4f}")

    # ── AI 피처 랭크 확인 (Task 3) ───────────────────────────
    ai_ranks = _check_ai_features(importance, coefs)

    # ── Go/No-Go ──────────────────────────────────────────────
    m1 = (not np.isnan(test_r["auc"])) and (test_r["auc"] >= 0.55)
    m2 = (not np.isnan(test_r["mcc"])) and (test_r["mcc"] >= 0.10)
    print(f"\n[07k] -- Go/No-Go (Post-HBM) ---")
    print(f"[07k]   Metric 1 (Test AUC >= 0.55): {'[PASS]' if m1 else '[FAIL]'}"
          f" ({test_r['auc']:.4f})")
    print(f"[07k]   Metric 2 (Test MCC >= 0.10): {'[PASS]' if m2 else '[FAIL]'}"
          f" ({test_r['mcc']:.4f})")
    if m1 and m2:
        print("[07k] [GO] Post-HBM 모델 성공 -- AI/HBM 체제 신호 검출 확인")
    elif m1 and not m2:
        print("[07k] [PARTIAL-GO] AUC PASS / MCC 미달 -- 임계값 조정 검토")
    elif not m1 and len(y_te) < 10:
        print("[07k] [NO-GO] Test 샘플 부족 -- 2025년 데이터 누적 후 재평가 필요")
    else:
        print("[07k] [NO-GO] AUC 미달 -- AI/HBM 신호 미검출 또는 추가 피처 검토")

    result: dict = {
        "model":             "LogisticRegression_PostHBM",
        "train_start":       str(TRAIN_START.date()),
        "train_end":         str(TRAIN_END.date()),
        "val_end":           str(VAL_END.date()),
        "best_params":       {k: str(v) for k, v in gs.best_params_.items()},
        "best_C":            float(gs.best_params_["C"]),
        "best_penalty":      str(gs.best_params_["penalty"]),
        "is_degenerate":     bool(is_degenerate),
        "ridge_fallback":    bool(fallback_used),
        "inversion_applied": bool(inversion_applied),
        "best_threshold":    float(opt_thr),
        "n_train":           int(len(y_tr)),
        "n_val":             int(len(y_va)),
        "n_test":            int(len(y_te)),
        "n_feat_input":      len(feat_cols),
        "n_feat_selected":   len(sel_feat_cols),
        "selected_features": sel_feat_cols,
        "purge_days":        PURGE_DAYS,
        "n_splits_cv":       n_splits,
        "val_auc":           round(val_r["auc"],  4),
        "val_mcc":           round(val_r["mcc"],  4),
        "val_f1":            round(val_r["f1"],   4),
        "test_auc":          round(test_r["auc"], 4) if not np.isnan(test_r["auc"]) else None,
        "test_mcc":          round(test_r["mcc"], 4) if not np.isnan(test_r["mcc"]) else None,
        "test_f1":           round(test_r["f1"],  4) if not np.isnan(test_r["f1"])  else None,
        "milestone_1_pass":  bool(m1),
        "milestone_2_pass":  bool(m2),
        "feature_importance": {
            k: {"abs_coef": round(float(v), 6), "coef": round(float(coefs[k]), 6)}
            for k, v in importance.items()
        },
        "ai_feature_ranks":  ai_ranks,
    }

    out = PROCESSED / "posthbm_model_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[07k] -> {out} 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[07k] 완료 -> data/processed/posthbm_model_result.json")