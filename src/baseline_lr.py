# ============================================================
# Script : baseline_lr.py
# Input  : data/processed/labels_binary_h60.csv
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/returns_df.pkl
#          data/processed/meta_df.pkl
#          data/processed/all_edges_combined.json
# Output : data/processed/baseline_lr_result.json
#
# Note   : Phase 2 — 그래프 없는 선형 베이스라인
#          Macro 피처 + 삼성전자 노드 피처만으로 Logistic Regression
#          목적: GAT의 그래프 기여 검증
#            - GAT Val MCC > LR Val MCC → 그래프가 실제 기여
#            - GAT Val MCC ≤ LR Val MCC → 그래프가 불필요하거나 Macro에 의존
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
SRC       = Path(__file__).parent


def _load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run():
    gat_mod  = _load_module("gat_fixed",  SRC / "07f_gat_fixed.py")
    mac23    = _load_module("macro23",     SRC / "23_gat_with_macro_context.py")

    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    _, _, companies = gat_mod.build_graph(edge_data, meta_df, edge_filter="hard")

    h60_path = PROCESSED / "labels_binary_h60.csv"
    if not h60_path.exists():
        raise FileNotFoundError("[LR] labels_binary_h60.csv 없음 — 먼저 07h 실행")

    H_all, mac_all, y_all, n_train, n_val, n_test = mac23.build_dataset_with_macro(
        h60_path, feat_df, derived_df, companies, returns_df,
    )

    # 삼성전자 노드(0번) 피처 + Macro — 그래프 구조 없음
    samsung_feats = H_all[:, 0, :]                               # (T, node_dim)
    X = np.concatenate([samsung_feats, mac_all], axis=1)         # (T, node_dim+mac_dim)

    X_tr, y_tr = X[:n_train],            y_all[:n_train]
    X_va, y_va = X[n_train:n_train+n_val], y_all[n_train:n_train+n_val]
    X_te, y_te = X[n_train+n_val:],       y_all[n_train+n_val:]

    print(f"\n[LR] === Logistic Regression 베이스라인 (그래프 없음) ===")
    print(f"[LR] 피처: 삼성 노드 {samsung_feats.shape[1]}D + Macro {mac_all.shape[1]}D = {X.shape[1]}D")
    print(f"[LR] 데이터: Train={len(X_tr)}  Val={len(X_va)}  Test={len(X_te)}")

    # Train 기준 표준화
    scaler   = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_tr)
    X_va_s   = scaler.transform(X_va)
    X_te_s   = scaler.transform(X_te)

    # Logistic Regression (클래스 불균형 보정 포함)
    pos_ratio = float((y_tr == 1).sum()) / max(len(y_tr), 1)
    pos_weight = (1 - pos_ratio) / max(pos_ratio, 1e-6)
    model = LogisticRegression(
        class_weight={0: 1.0, 1: pos_weight},
        max_iter=2000,
        random_state=42,
        C=1.0,
        solver="lbfgs",
    )
    model.fit(X_tr_s, y_tr)

    # 검증셋 평가
    y_va_prob = model.predict_proba(X_va_s)[:, 1]
    y_va_pred = (y_va_prob > 0.5).astype(int)
    try:
        val_auc = float(roc_auc_score(y_va, y_va_prob))
    except Exception:
        val_auc = float("nan")
    val_mcc = float(matthews_corrcoef(y_va, y_va_pred))
    val_f1  = float(f1_score(y_va, y_va_pred, average="binary", zero_division=0))

    # 테스트셋 평가
    y_te_prob = model.predict_proba(X_te_s)[:, 1]
    y_te_pred = (y_te_prob > 0.5).astype(int)
    try:
        test_auc = float(roc_auc_score(y_te, y_te_prob))
    except Exception:
        test_auc = float("nan")
    test_mcc = float(matthews_corrcoef(y_te, y_te_pred))
    test_f1  = float(f1_score(y_te, y_te_pred, average="binary", zero_division=0))

    print(f"[LR] Val  AUC={val_auc:.4f}  MCC={val_mcc:.4f}  F1={val_f1:.4f}")
    print(f"[LR] Test AUC={test_auc:.4f}  MCC={test_mcc:.4f}  F1={test_f1:.4f}")

    result = {
        "model":        "LogisticRegression",
        "note":         "그래프 없음 — Samsung 노드 피처 + Macro만 사용",
        "feat_dim":     int(X.shape[1]),
        "node_feat_dim": int(samsung_feats.shape[1]),
        "macro_dim":    int(mac_all.shape[1]),
        "n_train":      int(len(X_tr)),
        "n_val":        int(len(X_va)),
        "n_test":       int(len(X_te)),
        "val_auc":      round(val_auc,  4),
        "val_mcc":      round(val_mcc,  4),
        "val_f1":       round(val_f1,   4),
        "test_auc":     round(test_auc, 4),
        "test_mcc":     round(test_mcc, 4),
        "test_f1":      round(test_f1,  4),
    }

    out = PROCESSED / "baseline_lr_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[LR] baseline_lr_result.json 저장 완료")
    print(f"[LR] 비교 기준: GAT Val MCC > {val_mcc:.4f} 이면 그래프 기여 확인됨")
    return result


if __name__ == "__main__":
    run()
    print("[LR] 완료 -> data/processed/baseline_lr_result.json 확인")