# ============================================================
# Script : 07d_xgb_with_embedding.py
# Input  : data/processed/X_train.pkl, X_val.pkl
#          data/processed/labels_binary.csv
#          data/processed/gat_embeddings.npy
#          data/processed/gat_embeddings_meta.json
# Output : data/processed/stage_separated_result.json
# Note   : PATCH v5 STEP 3-2
#          Stage 분리 실험:
#            Stage 1: GNN → 노드 임베딩 (07c 결과)
#            Stage 2: 이벤트별 임베딩 피처 생성 후 XGBoost 예측
#          이벤트별 임베딩 = SDI 가중 합산 (공급망 컨텍스트)
# ============================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score

PROCESSED = Path(__file__).parent.parent / "data" / "processed"


# ─────────────────────────────────────────────────────────────
# 이벤트별 임베딩 생성 (SDI 가중 합산)
# ─────────────────────────────────────────────────────────────

def build_event_embeddings(X: pd.DataFrame, embeddings: np.ndarray,
                           meta: dict) -> np.ndarray:
    """
    각 이벤트의 공급망 컨텍스트 임베딩 (event-specific).
    event_emb[i] = Σ_j |sdi_j[i]| × emb_j
    이벤트마다 SDI 가중치가 다르므로 이벤트 특이적 표현이 됨.
    """
    node_to_idx: dict = meta["node_to_idx"]
    emb_dim = embeddings.shape[1]
    n_samples = len(X)
    event_embs = np.zeros((n_samples, emb_dim), dtype=np.float32)

    # 노드 → X_train 컬럼 매핑
    node_col_map: dict[str, str] = {}
    for node, idx in node_to_idx.items():
        if node.startswith("t2_"):
            code = node[3:]
            col = f"sdi_{code}"
            if col in X.columns:
                node_col_map[node] = col
        elif node.startswith("t1_"):
            code = node[3:]
            # Tier1: t1_XXXXXX 컬럼 우선, 없으면 sdi_XXXXXX
            col_t1  = f"t1_{code}"
            col_sdi = f"sdi_{code}"
            if col_t1 in X.columns:
                node_col_map[node] = col_t1
            elif col_sdi in X.columns:
                node_col_map[node] = col_sdi

    print(f"[07d] 노드-컬럼 매핑: {len(node_col_map)}/{len(node_to_idx)}개")

    for node, col in node_col_map.items():
        idx = node_to_idx[node]
        w = X[col].values.astype(np.float32)          # (n_samples,)
        w_abs = np.abs(w)                              # 강도 기준 가중치
        event_embs += np.outer(w_abs, embeddings[idx]) # (n,) × (d,) → (n, d)

    # L2 정규화
    norms = np.linalg.norm(event_embs, axis=1, keepdims=True).clip(min=1e-8)
    event_embs /= norms

    return event_embs


# ─────────────────────────────────────────────────────────────
# 레이블 정렬
# ─────────────────────────────────────────────────────────────

def align_binary_labels(labels_bin: pd.DataFrame, n_train: int, n_val: int):
    y_all = labels_bin["spillover_label"].values
    return y_all[:n_train], y_all[n_train:n_train + n_val]


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    X_train = pd.read_pickle(PROCESSED / "X_train.pkl")
    X_val   = pd.read_pickle(PROCESSED / "X_val.pkl")

    labels_bin = pd.read_csv(PROCESSED / "labels_binary.csv")
    embeddings = np.load(PROCESSED / "gat_embeddings.npy")
    meta       = json.loads((PROCESSED / "gat_embeddings_meta.json").read_text("utf-8"))

    n_train, n_val = len(X_train), len(X_val)
    y_train, y_val = align_binary_labels(labels_bin, n_train, n_val)

    print(f"[07d] Train: {n_train}  Val: {n_val}")
    print(f"[07d] y_train 분포: {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"[07d] y_val   분포: {dict(zip(*np.unique(y_val,   return_counts=True)))}")

    # ── 이벤트별 임베딩 생성 ──────────────────────────────────
    emb_train = build_event_embeddings(X_train, embeddings, meta)
    emb_val   = build_event_embeddings(X_val,   embeddings, meta)

    X_train_orig = X_train.values.astype(np.float32)
    X_val_orig   = X_val.values.astype(np.float32)

    X_train_aug = np.hstack([X_train_orig, emb_train])
    X_val_aug   = np.hstack([X_val_orig,   emb_val])

    results: dict = {}

    # XGBoost 공통 파라미터
    xgb_params = dict(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
    )

    # ── 실험 1: XGBoost baseline (임베딩 없음) ───────────────
    clf_base = xgb.XGBClassifier(**xgb_params)
    clf_base.fit(X_train_orig, y_train,
                 eval_set=[(X_val_orig, y_val)], verbose=False)
    pred_base  = clf_base.predict(X_val_orig)
    proba_base = clf_base.predict_proba(X_val_orig)[:, 1]

    results["xgb_baseline"] = {
        "f1_binary": round(float(f1_score(y_val, pred_base)), 4),
        "auc":       round(float(roc_auc_score(y_val, proba_base)), 4),
    }

    # ── 실험 2: XGBoost + GAT 임베딩 ─────────────────────────
    clf_aug = xgb.XGBClassifier(**xgb_params)
    clf_aug.fit(X_train_aug, y_train,
                eval_set=[(X_val_aug, y_val)], verbose=False)
    pred_aug  = clf_aug.predict(X_val_aug)
    proba_aug = clf_aug.predict_proba(X_val_aug)[:, 1]

    results["xgb_with_embedding"] = {
        "f1_binary": round(float(f1_score(y_val, pred_aug)), 4),
        "auc":       round(float(roc_auc_score(y_val, proba_aug)), 4),
    }

    delta_auc = results["xgb_with_embedding"]["auc"] - results["xgb_baseline"]["auc"]
    delta_f1  = results["xgb_with_embedding"]["f1_binary"] - results["xgb_baseline"]["f1_binary"]

    # ── SHAP top-20 임베딩 기여 분석 ─────────────────────────
    n_shap = min(200, len(X_val_aug))
    explainer   = shap.TreeExplainer(clf_aug)
    shap_vals   = explainer.shap_values(X_val_aug[:n_shap])

    # binary: shap_values가 (n, f) 또는 list[(n,f)] 형태
    if isinstance(shap_vals, list):
        shap_mat = np.abs(shap_vals[1])   # 클래스 1
    else:
        shap_mat = np.abs(shap_vals)

    mean_shap   = shap_mat.mean(axis=0)   # (n_features,)
    n_orig      = X_train_orig.shape[1]
    top20_idx   = np.argsort(mean_shap)[-20:]
    emb_in_top20 = int(sum(1 for i in top20_idx if i >= n_orig))

    results["embedding_contribution"] = {
        "auc_improvement":           round(float(delta_auc), 4),
        "f1_improvement":            round(float(delta_f1),  4),
        "shap_top20_embedding_count": emb_in_top20,
    }

    # ── 출력 ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("[07d] Stage 분리 실험 결과 (이진 분류)")
    print("=" * 60)
    b = results["xgb_baseline"]
    a = results["xgb_with_embedding"]
    ec = results["embedding_contribution"]
    print(f"  XGB baseline       : F1={b['f1_binary']:.4f}, AUC={b['auc']:.4f}")
    print(f"  XGB + GAT 임베딩   : F1={a['f1_binary']:.4f}, AUC={a['auc']:.4f}")
    print(f"  임베딩 기여 (ΔAUC) : {ec['auc_improvement']:+.4f}")
    print(f"  임베딩 기여 (ΔF1)  : {ec['f1_improvement']:+.4f}")
    print(f"  SHAP top-20 임베딩 : {emb_in_top20}/20개")

    # 판정
    if a["auc"] >= 0.60 and emb_in_top20 >= 3:
        verdict = "✅ Stage 분리 성공 — Path A 가능"
    elif a["auc"] >= 0.55 or emb_in_top20 >= 2:
        verdict = "⚠️ 부분 성공 — Path C+ 권장"
    else:
        verdict = "❌ 임베딩 기여 불충분 — Path B 권장"
    print(f"\n  판정: {verdict}")

    results["verdict"] = verdict

    with open(PROCESSED / "stage_separated_result.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("[07d] stage_separated_result.json 저장 완료")
    return results


if __name__ == "__main__":
    run()
    print("[07d] 완료 → data/processed/stage_separated_result.json 확인")
