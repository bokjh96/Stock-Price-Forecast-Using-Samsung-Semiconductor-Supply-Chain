# ============================================================
# Script : 07o_shortban_ablation.py
# Input  : data/processed/features_linear_flat.pkl
#          data/processed/stable_posthbm_result.json  (07n 기준)
# Output : data/processed/shortban_ablation_result.json
#
# 목적  : mac_short_ban 제외 ablation + C 민감도 분석
#
# [검증 질문]
#   1. mac_short_ban 제외 후 AUC가 유지되는가?
#      - AUC >= 0.57 유지 → 공급망 신호가 실질 기여자 (Case A)
#      - AUC < 0.57 하락 → 정책 변수 의존성 확인 (Case B)
#
#   2. C=37.9 선택이 안정적인가?
#      - C=10 / 37.9 / 100 에서 AUC 변동 <= 0.02 → 안정 (Case X)
#      - 변동 > 0.02 → Val n=18 기반 선택이 불안정 (Case Y)
#
# 07n과 완전히 동일한 파이프라인, 단 하나의 차이:
#   feat_cols에서 "mac_short_ban" 제거
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

PROCESSED  = Path(__file__).parent.parent / "data" / "processed"
RESULTS    = Path(__file__).parent.parent / "results"

TRAIN_START = pd.Timestamp("2023-07-01")
TRAIN_END   = pd.Timestamp("2024-07-01")
VAL_END     = pd.Timestamp("2025-01-01")
PURGE_DAYS  = 30
TOP_N_FEAT  = 8
THRESHOLD   = 0.5

# 공매도 금지 기간 (금융위원회 기준)
BAN_START = pd.Timestamp("2023-11-06")
BAN_END   = pd.Timestamp("2024-06-30")

EXCLUDE_FEATURES = ["mac_short_ban"]   # ablation 대상

# C 민감도 분석용 고정 C 목록
C_SENSITIVITY = [10.0, 37.926901907, 100.0]   # 07n 최적 C 포함


def _purge(index, train_end, val_end, days=PURGE_DAYS):
    td = pd.Timedelta(days=days)
    return np.array(
        ((index >= train_end - td) & (index <= train_end + td)) |
        ((index >= val_end   - td) & (index <= val_end   + td))
    )


def _select_features(X_tr, y_tr, feat_cols, top_n=TOP_N_FEAT):
    corrs = []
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
    print(f"\n[07o] 피처 선택 ({top_n}D, short_ban 제외):")
    for rank, (i, c) in enumerate(zip(top_idx, sel_corr), 1):
        print(f"[07o]   {rank:2d}. {feat_cols[i]} (|r|={c:.4f})")
    return top_idx, selected, sel_corr


def _evaluate(y_true, y_prob, threshold, tag):
    y_pred = (y_prob >= threshold).astype(int)
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = float("nan")
    mcc = float(matthews_corrcoef(y_true, y_pred))
    f1  = float(f1_score(y_true, y_pred, average="binary", zero_division=0))
    pos = int(y_pred.sum())
    print(f"[07o] {tag} AUC={auc:.4f}  MCC={mcc:.4f}  F1={f1:.4f}"
          f"  pred_pos={pos}/{len(y_true)} ({pos/len(y_true):.1%})"
          f"  true_pos={float(y_true.mean()):.1%}")
    return {"auc": auc, "mcc": mcc, "f1": f1, "n": len(y_true), "pred_pos": pos}


def _run_with_fixed_c(X_tr_s, y_tr, X_va_s, y_va, X_te_s, y_te,
                      fixed_c, penalty="l1"):
    """고정 C로 학습 후 평가 — C 민감도 분석용."""
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    model  = LogisticRegression(
        penalty=penalty, C=fixed_c, solver=solver,
        class_weight=None, max_iter=3000, random_state=42
    )
    model.fit(X_tr_s, y_tr)

    raw_va = model.predict_proba(X_va_s)[:, 1]
    raw_te = model.predict_proba(X_te_s)[:, 1]

    platt = LogisticRegression(penalty=None, max_iter=1000, solver="lbfgs", random_state=42)
    platt.fit(raw_va.reshape(-1, 1), y_va)
    cal_va = platt.predict_proba(raw_va.reshape(-1, 1))[:, 1]
    cal_te = platt.predict_proba(raw_te.reshape(-1, 1))[:, 1]

    try:
        va_auc = float(roc_auc_score(y_va, cal_va))
    except Exception:
        va_auc = float("nan")
    try:
        te_auc = float(roc_auc_score(y_te, cal_te))
    except Exception:
        te_auc = float("nan")
    te_mcc = float(matthews_corrcoef(y_te, (cal_te >= THRESHOLD).astype(int)))
    return {"C": fixed_c, "penalty": penalty, "val_auc": round(va_auc, 4), "test_auc": round(te_auc, 4), "test_mcc": round(te_mcc, 4)}


# ── 기간 분리 분석 헬퍼 (Experiment 2) ──────────────────────

def _period_split(dates: pd.DatetimeIndex, y: np.ndarray,
                  probs: np.ndarray | None,
                  ban_start: pd.Timestamp, ban_end: pd.Timestamp,
                  tag: str = "Test") -> dict:
    """
    기간을 공매도 금지(ban) / 정상(normal)으로 분리하여
    양성 비율과 AUC를 비교한다.
    probs=None이면 AUC 계산 없이 양성 비율만 반환.
    """
    ban_mask   = (dates >= ban_start) & (dates <= ban_end)
    norm_mask  = ~ban_mask
    n_ban      = int(ban_mask.sum())
    n_normal   = int(norm_mask.sum())

    def safe_auc(yt, yp):
        if yp is None or len(yt) < 10 or len(np.unique(yt)) < 2:
            return None
        try:
            return round(float(roc_auc_score(yt, yp)), 4)
        except Exception:
            return None

    pos_ban    = round(float(y[ban_mask].mean()), 4) if n_ban > 0 else None
    pos_normal = round(float(y[norm_mask].mean()), 4) if n_normal > 0 else None
    auc_ban    = safe_auc(y[ban_mask], probs[ban_mask] if probs is not None else None)
    auc_normal = safe_auc(y[norm_mask], probs[norm_mask] if probs is not None else None)

    print(f"[07o] {tag} 금지기간 : n={n_ban:3d}, 양성={pos_ban}   AUC={auc_ban}")
    print(f"[07o] {tag} 정상기간 : n={n_normal:3d}, 양성={pos_normal}  AUC={auc_normal}")

    return {
        "n_ban": n_ban, "n_normal": n_normal,
        "pos_rate_ban": pos_ban, "pos_rate_normal": pos_normal,
        "auc_ban": auc_ban, "auc_normal": auc_normal,
    }


def main():
    print("[07o] === mac_short_ban Ablation + 기간 분리 분석 ===")
    print(f"[07o] 제외 피처: {EXCLUDE_FEATURES}")
    print(f"[07o] 공매도 금지 기간: {BAN_START.date()} ~ {BAN_END.date()}")

    # 07n 기준값 로드
    with open(PROCESSED / "stable_posthbm_result.json", encoding="utf-8") as f:
        baseline = json.load(f)
    baseline_auc = baseline["test_auc"]
    baseline_mcc = baseline["test_mcc"]
    print(f"[07o] 07n 기준: Test AUC={baseline_auc}, MCC={baseline_mcc}")

    # ── 데이터 로드 ───────────────────────────────────────────
    df = pd.read_pickle(PROCESSED / "features_linear_flat.pkl")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    # mac_short_ban 제외
    feat_cols = [c for c in df.columns if c != "y" and c not in EXCLUDE_FEATURES]
    print(f"[07o] 피처: {len(df.columns)-1}D → {len(feat_cols)}D (short_ban 제외)")

    df_post = df[df.index >= TRAIN_START].copy()
    X_all = df_post[feat_cols].values.astype(float)
    y_all = df_post["y"].values.astype(int)
    idx   = df_post.index

    purge_mask = _purge(idx, TRAIN_END, VAL_END)
    keep = ~purge_mask
    X_all = X_all[keep]; y_all = y_all[keep]; idx = idx[keep]
    print(f"[07o] Purging 후: {len(y_all)}개 잔여")

    tr = idx < TRAIN_END
    va = (idx >= TRAIN_END) & (idx < VAL_END)
    te = idx >= VAL_END

    X_tr, y_tr = X_all[tr], y_all[tr]
    X_va, y_va = X_all[va], y_all[va]
    X_te, y_te = X_all[te], y_all[te]

    print(f"[07o] Train={len(y_tr)} ({y_tr.mean():.1%}) / Val={len(y_va)} ({y_va.mean():.1%}) / Test={len(y_te)} ({y_te.mean():.1%})")

    # ── 피처 선택 ─────────────────────────────────────────────
    top_idx, sel_feats, sel_corrs = _select_features(X_tr, y_tr, feat_cols, TOP_N_FEAT)
    X_tr_sel = X_tr[:, top_idx]
    X_va_sel = X_va[:, top_idx]
    X_te_sel = X_te[:, top_idx]

    scaler   = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_tr_sel)
    X_va_s   = scaler.transform(X_va_sel)
    X_te_s   = scaler.transform(X_te_sel)

    # ── GridSearchCV (07n 동일 설정) ──────────────────────────
    c_vals = np.logspace(-2, 2, 20).tolist()
    param_grid = [
        {"penalty": ["l1"], "C": c_vals, "solver": ["liblinear"]},
        {"penalty": ["l2"], "C": c_vals, "solver": ["lbfgs"]},
    ]
    n_splits = min(3, max(2, len(y_tr) // 15))
    gs = GridSearchCV(
        LogisticRegression(class_weight=None, max_iter=3000, random_state=42),
        param_grid, cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="roc_auc", n_jobs=-1, refit=True
    )
    print(f"\n[07o] GridSearchCV (n_splits={n_splits}) ...")
    gs.fit(X_tr_s, y_tr)
    best_base = gs.best_estimator_
    print(f"[07o] 최적 HP: penalty={gs.best_params_['penalty']}  C={gs.best_params_['C']:.4f}  CV AUC={gs.best_score_:.4f}")

    # ── Platt Scaling ─────────────────────────────────────────
    raw_va = best_base.predict_proba(X_va_s)[:, 1]
    raw_te = best_base.predict_proba(X_te_s)[:, 1]
    platt  = LogisticRegression(penalty=None, max_iter=1000, solver="lbfgs", random_state=42)
    platt.fit(raw_va.reshape(-1, 1), y_va)
    cal_va = platt.predict_proba(raw_va.reshape(-1, 1))[:, 1]
    cal_te = platt.predict_proba(raw_te.reshape(-1, 1))[:, 1]

    print()
    val_r  = _evaluate(y_va, cal_va, THRESHOLD, "Val ")
    test_r = _evaluate(y_te, cal_te, THRESHOLD, "Test")

    auc_delta = test_r["auc"] - baseline_auc
    mcc_delta = test_r["mcc"] - baseline_mcc

    # ── Experiment 2: 기간 분리 분석 ─────────────────────────
    print(f"\n[07o] === Experiment 2: 기간 분리 분석 ===")
    train_dates = idx[tr]
    test_dates  = idx[te]

    print("[07o] [Train 기간 - 레이블 분포만, AUC 없음]")
    train_split = _period_split(train_dates, y_tr, None, BAN_START, BAN_END, "Train")

    # Test 전체가 2025-01-01 이후 → 공매도 금지 해제 상태 (ban_mask = 전부 False 예상)
    print("[07o] [Test 기간 - AUC 포함]")
    test_split = _period_split(test_dates, y_te, cal_te, BAN_START, BAN_END, "Test ")
    if test_split["n_ban"] == 0:
        print("[07o] Test 기간은 공매도 금지 해제 후 → 전체 정상 기간으로 처리")

    # ── C 민감도 분석 ─────────────────────────────────────────
    print(f"\n[07o] === C 민감도 분석 (short_ban 제외 상태) ===")
    best_penalty = gs.best_params_["penalty"]
    sensitivity_rows = []
    for c in C_SENSITIVITY:
        row = _run_with_fixed_c(X_tr_s, y_tr, X_va_s, y_va, X_te_s, y_te,
                                c, best_penalty)
        sensitivity_rows.append(row)
        label = "(07n 최적)" if abs(c - 37.926901907) < 0.01 else ""
        print(f"[07o]   C={c:7.2f}: Val AUC={row['val_auc']:.4f}  Test AUC={row['test_auc']:.4f}  MCC={row['test_mcc']:.4f} {label}")

    c_aucs = [r["test_auc"] for r in sensitivity_rows]
    c_range = max(c_aucs) - min(c_aucs)
    c_stable = c_range <= 0.02
    print(f"[07o]   AUC 변동 범위: {c_range:.4f}  {'[안정]' if c_stable else '[불안정]'} (기준 0.02)")

    # ── 판정 ─────────────────────────────────────────────────
    print(f"\n[07o] ===== 최종 판정 =====")
    print(f"[07o]   07n (with short_ban):    Test AUC={baseline_auc:.4f}  MCC={baseline_mcc:.4f}")
    print(f"[07o]   07o (without short_ban): Test AUC={test_r['auc']:.4f}  MCC={test_r['mcc']:.4f}")
    print(f"[07o]   AUC 변화: {auc_delta:+.4f}  MCC 변화: {mcc_delta:+.4f}")
    print()

    if test_r["auc"] >= 0.57:
        verdict = "Case A"
        verdict_msg = "AUC >= 0.57 유지 → 공급망 신호가 실질 기여자. short_ban은 보조 피처."
    else:
        verdict = "Case B"
        verdict_msg = "AUC < 0.57 하락 → 모델이 정책 변수를 주로 학습. 결론 수정 필요."

    c_verdict = "Case X (안정)" if c_stable else "Case Y (불안정)"

    print(f"[07o]   [검증 1] {verdict}: {verdict_msg}")
    print(f"[07o]   [검증 2] {c_verdict}: C 민감도 AUC 변동={c_range:.4f}")

    # ── 저장 ─────────────────────────────────────────────────
    result = {
        "ablation_target":      EXCLUDE_FEATURES,
        "baseline_07n": {
            "test_auc": baseline_auc,
            "test_mcc": baseline_mcc,
            "selected_features": baseline["selected_features"],
        },
        "ablation_07o": {
            "test_auc":          round(test_r["auc"], 4),
            "test_mcc":          round(test_r["mcc"], 4),
            "test_f1":           round(test_r["f1"],  4),
            "val_auc":           round(val_r["auc"],  4),
            "best_C":            float(gs.best_params_["C"]),
            "best_penalty":      str(gs.best_params_["penalty"]),
            "selected_features": sel_feats,
            "feature_corr":      dict(zip(sel_feats, sel_corrs)),
        },
        "delta": {
            "auc": round(auc_delta, 4),
            "mcc": round(mcc_delta, 4),
        },
        "verdict_1":     verdict,
        "verdict_1_msg": verdict_msg,
        "c_sensitivity": {
            "rows":      sensitivity_rows,
            "auc_range": round(c_range, 4),
            "stable":    c_stable,
        },
        "verdict_2": c_verdict,
    }

    result["experiment_2_period_split"] = {
        "ban_start": str(BAN_START.date()),
        "ban_end":   str(BAN_END.date()),
        "train": train_split,
        "test":  test_split,
        "note": (
            "Train 기간 중 금지 구간 비중: 약 67%(8/12개월). "
            "Test(2025-01-01~)는 금지 해제 후이므로 ban_mask=전부False."
        ),
    }

    out_proc = PROCESSED / "shortban_ablation_result.json"
    with open(out_proc, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    RESULTS.mkdir(exist_ok=True)
    out_res = RESULTS / "07o_shortban_ablation.json"
    with open(out_res, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n[07o] → {out_proc}")
    print(f"[07o] → {out_res}")
    return result


if __name__ == "__main__":
    main()