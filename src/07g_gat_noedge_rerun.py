# ============================================================
# Script : 07g_gat_noedge_rerun.py
# Input  : data/processed/gat_fixed_result.json   (07f best_hp)
#          data/processed/labels_binary_v2.csv
#          data/processed/all_edges_combined.json
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/meta_df.pkl
# Output : data/processed/ablation_binary_result.json
# Note   : PATCH v6 STEP 4
#          07f와 동일 HP·데이터, edge_attr=None으로 비교
#          → Δ MCC 부호로 엣지 기여 공정 인정
# ============================================================

from __future__ import annotations

import io
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

warnings.filterwarnings("ignore")

PROCESSED      = Path(__file__).parent.parent / "data" / "processed"
SRC            = Path(__file__).parent

# 07f의 build_model_and_run 재사용
import importlib.util
_spec = importlib.util.spec_from_file_location("gat_fixed", SRC / "07f_gat_fixed.py")
_gf   = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gf)

build_graph         = _gf.build_graph
build_dataset       = _gf.build_dataset
build_model_and_run = _gf.build_model_and_run
SAMSUNG_NODE_IDX    = _gf.SAMSUNG_NODE_IDX   # Bottom-up: 삼성전자 노드 인덱스


def run():
    # ── 07f 결과 로드 ─────────────────────────────────────────
    gat_path = PROCESSED / "gat_fixed_result.json"
    if not gat_path.exists():
        raise FileNotFoundError("[07g] gat_fixed_result.json 없음 — 먼저 07f 실행")

    with open(gat_path, encoding="utf-8") as f:
        gat_result = json.load(f)

    best_hp   = gat_result["best_hp"]
    gat_mcc   = gat_result["val_mcc"]
    gat_auc   = gat_result["val_auc"]
    gat_f1    = gat_result["val_f1"]
    print(f"[07g] 07f best_hp: {best_hp}")
    print(f"[07g] GAT-fixed: AUC={gat_auc}  F1={gat_f1}  MCC={gat_mcc}")

    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    # 07f와 동일 설정 (hard 엣지 + 4D 노드 피처)
    A, E, companies = build_graph(edge_data, meta_df, edge_filter="hard")
    H_all, mac_all, y_all, n_train, n_val = build_dataset(
        PROCESSED / "labels_binary_v2.csv", feat_df, derived_df, companies,
        returns_df=returns_df,
    )

    # ── GAT-NoEdge: 동일 HP, edge_attr=None ──────────────────
    print("\n[07g] GAT-NoEdge 실행 (edge_attr=None, 동일 HP)...")
    r_noedge = build_model_and_run(
        H_all, mac_all, y_all, A, E,
        n_train, n_val,
        hp=best_hp,
        epochs=100,
        use_edge=False,
        tag="NoEdge",
    )

    noedge_mcc = r_noedge["mcc"]
    noedge_auc = r_noedge["auc"]
    noedge_f1  = r_noedge["f1"]

    delta_mcc = round(float(gat_mcc) - float(noedge_mcc), 4)
    delta_auc = round(float(gat_auc) - float(noedge_auc), 4)
    delta_f1  = round(float(gat_f1)  - float(noedge_f1),  4)
    contrib   = "positive" if delta_mcc > 0 else "negative"

    print(f"\n[07g] ── Ablation 결과 ──")
    print(f"[07g] GAT-fixed : MCC={gat_mcc}  AUC={gat_auc}  F1={gat_f1}")
    print(f"[07g] GAT-NoEdge: MCC={noedge_mcc}  AUC={noedge_auc}  F1={noedge_f1}")
    print(f"[07g] Δ MCC={delta_mcc:+.4f}  Δ AUC={delta_auc:+.4f}  Δ F1={delta_f1:+.4f}")
    print(f"[07g] 엣지 기여: {contrib} ({'✅ 공정 인정' if contrib=='positive' else '❌ 부정적'})")

    result = {
        "val_auc_noedge":   noedge_auc,
        "val_f1_noedge":    noedge_f1,
        "val_mcc_noedge":   noedge_mcc,
        "val_auc_fixed":    gat_auc,
        "val_f1_fixed":     gat_f1,
        "val_mcc_fixed":    gat_mcc,
        "delta_auc":        delta_auc,
        "delta_f1":         delta_f1,
        "delta_mcc":        delta_mcc,
        "edge_contribution": contrib,
    }

    out = PROCESSED / "ablation_binary_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[07g] ablation_binary_result.json 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[07g] 완료 → data/processed/ablation_binary_result.json 확인")
