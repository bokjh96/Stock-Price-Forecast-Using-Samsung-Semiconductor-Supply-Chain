# ============================================================
# Script : 07m_temporal_validation.py
# Input  : data/processed/features_linear_flat.pkl
# Output : results/temporal_validation_result.json
#
# 목적 : Post-HBM 모델(07k)의 시계열 일반화 가능성 검증
#
#   검증 1 — Post-HBM 2-Fold Walk-forward CV
#     Fold 1 : Train 2023-07-01~2024-06-30  /  Val 2024-07-01~2024-12-31
#     Fold 2 : Train 2023-07-01~2024-12-31  /  Val 2025-01-01~
#     → 두 독립 기간 모두 AUC > 0.5인지 확인
#
#   검증 2 — Bootstrap 95% CI (Test 세트, 2000회)
#     → AUC의 신뢰구간 하한이 0.5를 초과하는지 확인
#
#   검증 3 — Permutation Test (2000회)
#     → 레이블 셔플 기반 경험적 p-value
#
#   검증 4 — Hanley-McNeil SE
#     → 해석 참고용 분석적 신뢰구간
#
# 참고 : 07k와 동일한 파이프라인(피처 선택, 스케일링,
#        GridSearchCV, 반전 교정)을 각 Fold에 독립 적용.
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
RESULTS   = Path(__file__).parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

# Post-HBM 기간 공통 설정
TRAIN_START = pd.Timestamp("2023-07-01")
PURGE_DAYS  = 30
TOP_N_FEAT  = 15
N_BOOTSTRAP = 2000
N_PERM      = 2000
RANDOM_SEED = 42

# Walk-forward Fold 경계
WF_FOLDS = [
    {
        "name":      "Fold1_2024H2",
        "train_end": pd.Timestamp("2024-07-01"),
        "val_end":   pd.Timestamp("2025-01-01"),
    },
    {
        "name":      "Fold2_2025",
        "train_end": pd.Timestamp("2025-01-01"),
        "val_end":   pd.Timestamp("2099-01-01"),  # 현재까지 전부
    },
]


# ─────────────────────────────────────────────────────────────
# 공통 유틸
# ─────────────────────────────────────────────────────────────

def _purge(index: pd.DatetimeIndex,
           train_end: pd.Timestamp,
           val_end: pd.Timestamp,
           days: int = PURGE_DAYS) -> np.ndarray:
    td = pd.Timedelta(days=days)
    near_tv = (index >= train_end - td) & (index <= train_end + td)
    near_vt = (index >= val_end   - td) & (index <= val_end   + td)
    return np.array(near_tv | near_vt)


def _select_features(X_tr: np.ndarray, y_tr: np.ndarray,
                     feat_cols: list[str],
                     top_n: int = TOP_N_FEAT) -> tuple[list[int], list[str]]:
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
    return top_idx, selected


def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1_thr = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
    valid_idx = np.where((thr >= 0.35) & (thr <= 0.65))[0]
    if len(valid_idx) > 0:
        best = valid_idx[int(np.argmax(f1_thr[valid_idx]))]
        return float(thr[best])
    return 0.5


def _fit_predict(X_tr_s: np.ndarray, y_tr: np.ndarray,
                 X_va_s: np.ndarray, y_va: np.ndarray,
                 X_eval_s: np.ndarray,
                 ) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """GridSearchCV 학습 → Val 반전 감지 → (va_prob, eval_prob, threshold, inversion)."""
    c_l1 = np.logspace(-4, 0, 10).tolist()
    c_l2 = np.logspace(-4, 1, 15).tolist()
    param_grid = [
        {"penalty": ["l1"], "C": c_l1, "solver": ["liblinear"]},
        {"penalty": ["l2"], "C": c_l2, "solver": ["lbfgs"]},
    ]
    n_splits = min(3, max(2, len(y_tr) // 15))
    base = LogisticRegression(class_weight="balanced",
                              max_iter=3000, random_state=RANDOM_SEED)
    gs   = GridSearchCV(base, param_grid, cv=TimeSeriesSplit(n_splits=n_splits),
                        scoring="roc_auc", n_jobs=-1, refit=True)
    gs.fit(X_tr_s, y_tr)
    best = gs.best_estimator_

    # 퇴화 감지 → Ridge 강제 전환
    if float(np.sum(np.abs(best.coef_[0]))) < 1e-6:
        ridge = LogisticRegression(penalty="l2", C=0.01,
                                   class_weight="balanced", max_iter=3000,
                                   random_state=RANDOM_SEED, solver="lbfgs")
        ridge.fit(X_tr_s, y_tr)
        best = ridge

    va_prob   = best.predict_proba(X_va_s)[:, 1]
    eval_prob = best.predict_proba(X_eval_s)[:, 1]

    # 반전 감지
    inversion = False
    try:
        va_auc_raw = float(roc_auc_score(y_va, va_prob))
    except Exception:
        va_auc_raw = 0.5
    if va_auc_raw < 0.48:
        va_auc_inv = float(roc_auc_score(y_va, 1 - va_prob))
        if va_auc_inv > va_auc_raw:
            va_prob   = 1.0 - va_prob
            eval_prob = 1.0 - eval_prob
            inversion = True

    opt_thr = _best_threshold(y_va, va_prob)
    return va_prob, eval_prob, opt_thr, inversion


# ─────────────────────────────────────────────────────────────
# 검증 1 — Post-HBM 2-Fold Walk-forward CV
# ─────────────────────────────────────────────────────────────

def run_wf_cv(df_post: pd.DataFrame,
              feat_cols: list[str]) -> list[dict]:
    print("\n" + "="*60)
    print("[07m] 검증 1: Post-HBM 2-Fold Walk-forward CV")
    print("="*60)

    fold_results: list[dict] = []

    for fold in WF_FOLDS:
        name      = fold["name"]
        train_end = fold["train_end"]
        val_end   = fold["val_end"]

        print(f"\n[07m] ── {name} ──")
        print(f"[07m]   Train: {TRAIN_START.date()} ~ {train_end.date()}")
        print(f"[07m]   Val  : {train_end.date()} ~ {min(val_end, pd.Timestamp('2099-01-01')).date()}")

        X_all = df_post[feat_cols].values.astype(float)
        y_all = df_post["y"].values.astype(int)
        idx   = df_post.index

        # Purging
        purge = _purge(idx, train_end, val_end)
        keep  = ~purge
        X_all = X_all[keep]; y_all = y_all[keep]; idx = idx[keep]

        tr = idx < train_end
        va = (idx >= train_end) & (idx < val_end)

        X_tr, y_tr = X_all[tr], y_all[tr]
        X_va, y_va = X_all[va], y_all[va]

        print(f"[07m]   Train: {len(y_tr)}개  양성비={y_tr.mean():.1%}")
        print(f"[07m]   Val  : {len(y_va)}개  양성비={y_va.mean():.1%}")

        if len(y_tr) < 5 or len(y_va) < 5:
            print(f"[07m]   샘플 부족 — 스킵")
            continue

        # 피처 선택 (Train 기준)
        top_idx, sel_feats = _select_features(X_tr, y_tr, feat_cols, TOP_N_FEAT)
        X_tr_s_raw = X_tr[:, top_idx]
        X_va_s_raw = X_va[:, top_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_s_raw)
        X_va_s = scaler.transform(X_va_s_raw)

        va_prob, _, opt_thr, inv = _fit_predict(
            X_tr_s, y_tr, X_va_s, y_va, X_va_s)

        # 평가
        try:
            auc = float(roc_auc_score(y_va, va_prob))
        except Exception:
            auc = float("nan")
        y_pred = (va_prob >= opt_thr).astype(int)
        mcc = float(matthews_corrcoef(y_va, y_pred))
        f1  = float(f1_score(y_va, y_pred, average="binary", zero_division=0))

        status = "PASS" if auc >= 0.55 else ("MARGINAL" if auc >= 0.50 else "FAIL")
        print(f"[07m]   AUC={auc:.4f} [{status}]  MCC={mcc:.4f}  F1={f1:.4f}"
              f"  inversion={'Y' if inv else 'N'}")

        fold_results.append({
            "fold": name,
            "n_train": int(len(y_tr)),
            "n_val":   int(len(y_va)),
            "train_pos_ratio": round(float(y_tr.mean()), 4),
            "val_pos_ratio":   round(float(y_va.mean()), 4),
            "auc":  round(auc, 4),
            "mcc":  round(mcc, 4),
            "f1":   round(f1,  4),
            "inversion_applied": bool(inv),
            "status": status,
        })

    # 요약
    valid_aucs = [r["auc"] for r in fold_results if not np.isnan(r["auc"])]
    if valid_aucs:
        mean_auc = float(np.mean(valid_aucs))
        std_auc  = float(np.std(valid_aucs))
        print(f"\n[07m] WF CV 요약: Mean AUC={mean_auc:.4f}  Std={std_auc:.4f}")
        print(f"[07m]   Fold AUC 목록: {[round(a,4) for a in valid_aucs]}")
        all_above_half = all(a > 0.50 for a in valid_aucs)
        print(f"[07m]   모든 Fold AUC > 0.50: {'YES → 방향 일관성 확인' if all_above_half else 'NO → 일관성 부족'}")

    return fold_results


# ─────────────────────────────────────────────────────────────
# 검증 2 — Bootstrap 95% CI (Test set)
# ─────────────────────────────────────────────────────────────

def run_bootstrap(y_te: np.ndarray,
                  te_prob: np.ndarray,
                  obs_auc: float,
                  n_boot: int = N_BOOTSTRAP) -> dict:
    print("\n" + "="*60)
    print(f"[07m] 검증 2: Bootstrap 95% CI ({n_boot}회, Test n={len(y_te)})")
    print("="*60)

    rng  = np.random.default_rng(RANDOM_SEED)
    aucs: list[float] = []
    for _ in range(n_boot):
        idx  = rng.integers(0, len(y_te), size=len(y_te))
        y_b  = y_te[idx]
        p_b  = te_prob[idx]
        if len(np.unique(y_b)) < 2:
            continue
        try:
            aucs.append(float(roc_auc_score(y_b, p_b)))
        except Exception:
            pass

    aucs_arr = np.array(aucs)
    ci_lo = float(np.percentile(aucs_arr, 2.5))
    ci_hi = float(np.percentile(aucs_arr, 97.5))
    mean  = float(np.mean(aucs_arr))
    se    = float(np.std(aucs_arr))

    above_half = float((aucs_arr > 0.5).mean())
    above_055  = float((aucs_arr >= 0.55).mean())

    print(f"[07m]   관측 AUC      : {obs_auc:.4f}")
    print(f"[07m]   Bootstrap 평균: {mean:.4f}  SE={se:.4f}")
    print(f"[07m]   95% CI        : [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"[07m]   CI 하한 > 0.5 : {'YES → AUC 통계적 유의' if ci_lo > 0.5 else 'NO → AUC 0.5 포함'}")
    print(f"[07m]   P(AUC > 0.50) : {above_half:.3f}")
    print(f"[07m]   P(AUC >= 0.55): {above_055:.3f}")

    return {
        "n_bootstrap": len(aucs),
        "obs_auc":  round(obs_auc, 4),
        "boot_mean": round(mean, 4),
        "boot_se":   round(se, 4),
        "ci95_lo":  round(ci_lo, 4),
        "ci95_hi":  round(ci_hi, 4),
        "ci_lower_above_half": bool(ci_lo > 0.5),
        "prob_auc_above_half":  round(above_half, 4),
        "prob_auc_above_055":   round(above_055, 4),
    }


# ─────────────────────────────────────────────────────────────
# 검증 3 — Permutation Test
# ─────────────────────────────────────────────────────────────

def run_permutation(y_te: np.ndarray,
                    te_prob: np.ndarray,
                    obs_auc: float,
                    n_perm: int = N_PERM) -> dict:
    print("\n" + "="*60)
    print(f"[07m] 검증 3: Permutation Test ({n_perm}회)")
    print("="*60)

    rng  = np.random.default_rng(RANDOM_SEED + 1)
    null_aucs: list[float] = []
    for _ in range(n_perm):
        y_shuf = rng.permutation(y_te)
        try:
            null_aucs.append(float(roc_auc_score(y_shuf, te_prob)))
        except Exception:
            pass

    null_arr = np.array(null_aucs)
    p_val    = float((null_arr >= obs_auc).mean())
    null_mean = float(np.mean(null_arr))
    null_std  = float(np.std(null_arr))

    print(f"[07m]   관측 AUC      : {obs_auc:.4f}")
    print(f"[07m]   귀무 분포 평균: {null_mean:.4f}  std={null_std:.4f}")
    print(f"[07m]   p-value       : {p_val:.4f}")
    if p_val < 0.01:
        sig = "p < 0.01 (매우 유의, 1% 수준)"
    elif p_val < 0.05:
        sig = "p < 0.05 (유의, 5% 수준)"
    elif p_val < 0.10:
        sig = "p < 0.10 (약한 유의, 10% 수준)"
    else:
        sig = "p >= 0.10 (유의하지 않음)"
    print(f"[07m]   판정: {sig}")

    return {
        "n_permutations": len(null_aucs),
        "obs_auc":    round(obs_auc, 4),
        "null_mean":  round(null_mean, 4),
        "null_std":   round(null_std,  4),
        "p_value":    round(p_val, 4),
        "significance": sig,
    }


# ─────────────────────────────────────────────────────────────
# 검증 4 — Hanley-McNeil SE (분석적 참고)
# ─────────────────────────────────────────────────────────────

def hanley_mcneil_ci(auc: float, n_pos: int, n_neg: int) -> dict:
    print("\n" + "="*60)
    print(f"[07m] 검증 4: Hanley-McNeil 분석적 95% CI")
    print(f"[07m]   AUC={auc:.4f}  n_pos={n_pos}  n_neg={n_neg}")
    print("="*60)

    Q1 = auc / (2 - auc) - auc ** 2
    Q2 = 2 * auc ** 2 / (1 + auc) - auc ** 2
    Q0 = auc * (1 - auc)

    denom = n_pos * n_neg
    if denom == 0:
        return {}

    var  = (Q0 + n_pos * Q1 + n_neg * Q2) / denom
    se   = float(np.sqrt(max(var, 0.0)))
    ci_lo = auc - 1.96 * se
    ci_hi = auc + 1.96 * se
    z     = (auc - 0.5) / se if se > 0 else float("inf")

    import math
    p_one = float(1 - 0.5 * (1 + math.erf(z / math.sqrt(2))))   # 단측
    p_two = 2 * p_one                                             # 양측

    print(f"[07m]   SE(AUC)  : {se:.4f}")
    print(f"[07m]   95% CI   : [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"[07m]   z-score  : {z:.3f}")
    print(f"[07m]   p (단측) : {p_one:.4f}")
    print(f"[07m]   p (양측) : {p_two:.4f}")
    print(f"[07m]   CI 하한 > 0.5: {'YES' if ci_lo > 0.5 else 'NO'}")

    return {
        "auc": round(auc, 4),
        "n_pos": n_pos, "n_neg": n_neg,
        "se":    round(se,    4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "z_score": round(z, 3),
        "p_one_tailed": round(p_one, 4),
        "p_two_tailed": round(p_two, 4),
        "ci_lower_above_half": bool(ci_lo > 0.5),
    }


# ─────────────────────────────────────────────────────────────
# Test set 확률 재현 (07k와 동일 파이프라인)
# ─────────────────────────────────────────────────────────────

def _reconstruct_test_probs(df_post: pd.DataFrame,
                             feat_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """07k Fold2(Train<2025, Val=2025+) 파이프라인으로 te_prob 재현."""
    X_all = df_post[feat_cols].values.astype(float)
    y_all = df_post["y"].values.astype(int)
    idx   = df_post.index

    train_end = pd.Timestamp("2025-01-01")
    val_end   = pd.Timestamp("2099-01-01")

    purge = _purge(idx, train_end, val_end)
    keep  = ~purge
    X_all = X_all[keep]; y_all = y_all[keep]; idx = idx[keep]

    tr = idx < train_end
    va = idx >= train_end

    X_tr, y_tr = X_all[tr], y_all[tr]
    X_va, y_va = X_all[va], y_all[va]

    top_idx, _ = _select_features(X_tr, y_tr, feat_cols, TOP_N_FEAT)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr[:, top_idx])
    X_va_s = scaler.transform(X_va[:, top_idx])

    _, va_prob, _, inv = _fit_predict(X_tr_s, y_tr, X_va_s, y_va, X_va_s)

    return y_va, va_prob


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> dict:
    print("[07m] === 시계열 일반화 가능성 검증 시작 ===")

    # 데이터 로드
    df = pd.read_pickle(PROCESSED / "features_linear_flat.pkl")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    feat_cols = [c for c in df.columns if c != "y"]

    # Post-HBM 필터
    df_post = df[df.index >= TRAIN_START].copy()
    print(f"[07m] Post-HBM 전체 이벤트: {len(df_post)}개")

    # ── 검증 1: Walk-forward CV ──────────────────────────────
    fold_results = run_wf_cv(df_post, feat_cols)

    # ── Test set 확률 재현 (Fold 2 = 2025+ val) ──────────────
    print("\n[07m] Test 확률 재현 중 (Train<2025, Val=2025+) ...")
    y_te, te_prob = _reconstruct_test_probs(df_post, feat_cols)

    try:
        obs_auc = float(roc_auc_score(y_te, te_prob))
    except Exception:
        obs_auc = float("nan")
    print(f"[07m] 재현 Test AUC: {obs_auc:.4f}  (07k 원본: 0.6228)")

    n_pos = int(y_te.sum())
    n_neg = int(len(y_te) - n_pos)
    print(f"[07m] Test 양성={n_pos}  음성={n_neg}  합계={len(y_te)}")

    # ── 검증 2: Bootstrap CI ─────────────────────────────────
    boot_result = run_bootstrap(y_te, te_prob, obs_auc)

    # ── 검증 3: Permutation Test ─────────────────────────────
    perm_result = run_permutation(y_te, te_prob, obs_auc)

    # ── 검증 4: Hanley-McNeil SE ─────────────────────────────
    hm_result = hanley_mcneil_ci(obs_auc, n_pos, n_neg)

    # ── 종합 판정 ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("[07m] 종합 판정")
    print("="*60)

    valid_fold_aucs = [r["auc"] for r in fold_results if not np.isnan(r["auc"])]
    all_folds_above_half = all(a > 0.50 for a in valid_fold_aucs)
    boot_ci_above_half   = boot_result.get("ci_lower_above_half", False)
    perm_p               = perm_result.get("p_value", 1.0)
    perm_sig             = perm_p < 0.05

    criteria = {
        "WF_CV_all_folds_above_0.5":       all_folds_above_half,
        "Bootstrap_CI_lower_above_0.5":    boot_ci_above_half,
        "Permutation_p_lt_0.05":           perm_sig,
    }

    n_pass = sum(criteria.values())
    print(f"\n[07m] 기준별 통과 ({n_pass}/3):")
    for k, v in criteria.items():
        print(f"[07m]   {'✓' if v else '✗'} {k}")

    if n_pass == 3:
        verdict = "STRONG — 세 기준 모두 충족. 시계열 일반화 가능성 통계적으로 지지됨."
    elif n_pass == 2:
        verdict = "MODERATE — 두 기준 충족. 제한적 일반화 가능성. 샘플 확보 후 재검증 권장."
    elif n_pass == 1:
        verdict = "WEAK — 한 기준만 충족. 탐색적 증거 수준. 결론 주장 약화 필요."
    else:
        verdict = "FAIL — 시계열 일반화 통계적 증거 없음."

    print(f"\n[07m] 최종 판정: {verdict}")

    result = {
        "wf_cv_folds":        fold_results,
        "wf_cv_mean_auc":     round(float(np.mean(valid_fold_aucs)), 4) if valid_fold_aucs else None,
        "bootstrap":          boot_result,
        "permutation":        perm_result,
        "hanley_mcneil":      hm_result,
        "criteria_pass":      criteria,
        "n_criteria_pass":    n_pass,
        "verdict":            verdict,
    }

    out = RESULTS / "temporal_validation_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[07m] -> {out} 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[07m] 완료 -> results/temporal_validation_result.json")