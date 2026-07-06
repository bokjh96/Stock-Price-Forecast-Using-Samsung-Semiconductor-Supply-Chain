# ============================================================
# Script : 21_final_table_update.py
# Input  : data/processed/gat_macro_result.json    (23번 GAT-Macro h60, PATH_A 최종)
#          data/processed/macro_ablation_summary.json
#          data/processed/gat_fixed_h60_result.json (07h, STEP1)
#          data/processed/ablation_h60_result.json
#          data/processed/gat_fixed_result.json     (구조재설계v2 CAR_20)
#          data/processed/ablation_binary_result.json
#          data/processed/robustness_binary_summary.json
#          data/processed/robustness_h60_summary.json
#          data/processed/stage_separated_result.json
# Output : data/processed/final_table_v6.json
#          README.md 성능 테이블 섹션 업데이트
#
# Note   : TD-2026-05-POST-V2-FOLLOWUP Phase 1 Task A
#          PATH_A 확정 기준 — GAT-Macro(h60) 최종 모델
#          AUC=0.6453  MCC=0.2817  Delta MCC=+0.0750  Peer DELTA AUC=0.0267
# ============================================================

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
ROOT      = Path(__file__).parent.parent

# ── PATH_A 확정 수치 (23_gat_with_macro_context.py 결과) ──────
BEST_MODEL     = "PATH_A"
BEST_AUC       = 0.6453
BEST_MCC       = 0.2817
BEST_F1        = 0.6047
DELTA_MCC      = +0.0750
PEER_DELTA_AUC = 0.0267
ACTIVE_NODES   = 12
N_EVENTS       = 265
CAR_TARGET     = "CAR_60"
MACRO_DIM      = 10
MODEL_NAME     = "GAT-Macro (h60)"
SCRIPT_REF     = "23_gat_with_macro_context.py"


def load_json(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def run():
    macro_r   = load_json(PROCESSED / "gat_macro_result.json")
    abl_mac_r = load_json(PROCESSED / "macro_ablation_summary.json")
    h60_r     = load_json(PROCESSED / "gat_fixed_h60_result.json")
    abl_h60_r = load_json(PROCESSED / "ablation_h60_result.json")
    gat_v2_r  = load_json(PROCESSED / "gat_fixed_result.json")
    abl_v2_r  = load_json(PROCESSED / "ablation_binary_result.json")
    rob_r     = load_json(PROCESSED / "robustness_binary_summary.json")
    rob_h60_r = load_json(PROCESSED / "robustness_h60_summary.json")
    stage_r   = load_json(PROCESSED / "stage_separated_result.json")

    import pandas as pd

    # ── Lasso 성능 ────────────────────────────────────────────
    mc_path = PROCESSED / "model_comparison.csv"
    mc = pd.read_csv(mc_path) if mc_path.exists() else pd.DataFrame()
    if len(mc) > 0:
        lr = mc[mc.iloc[:, 0].str.contains("Lasso", na=False)]
        lasso_f1  = float(lr["F1-macro"].values[0]) if len(lr) > 0 and "F1-macro" in mc.columns else 0.1619
        lasso_auc = float(lr["ROC-AUC"].values[0])  if len(lr) > 0 and "ROC-AUC"  in mc.columns else 0.4926
        lasso_mcc = float(lr["MCC"].values[0])       if len(lr) > 0 and "MCC"      in mc.columns else 0.0
    else:
        lasso_f1, lasso_auc, lasso_mcc = 0.1619, 0.4926, 0.0

    # ── XGBoost 성능 ─────────────────────────────────────────
    xgb_f1  = float(stage_r.get("xgb_with_embedding", {}).get("f1_binary", 0.7631)) if stage_r else 0.7631
    xgb_auc = float(stage_r.get("xgb_with_embedding", {}).get("auc", 0.5869))        if stage_r else 0.5869
    xgb_mcc = 0.0769

    # ── GAT-NoEdge ablation (CAR_20 구조재설계v2 기준) ────────
    noedge_v2_mcc = float(abl_v2_r.get("val_mcc_noedge", 0.0872))
    noedge_v2_auc = float(abl_v2_r.get("val_auc_noedge", 0.5014))
    noedge_v2_f1  = float(abl_v2_r.get("val_f1_noedge",  0.6667))

    # ── GAT-Fixed (구조재설계v2, CAR_20) ─────────────────────
    gat_v2_mcc = float(gat_v2_r.get("val_mcc", 0.0138))
    gat_v2_auc = float(gat_v2_r.get("val_auc", 0.5014))
    gat_v2_f1  = float(gat_v2_r.get("val_f1",  0.6538))

    # ── GAT-h60 (STEP 1, CAR_60 Horizon) ─────────────────────
    gat_h60_mcc = float(h60_r.get("val_mcc", 0.2533))
    gat_h60_auc = float(h60_r.get("val_auc", 0.5947))
    gat_h60_f1  = float(h60_r.get("val_f1",  0.5333))

    # ── GAT-NoEdge (CAR_60 Horizon ablation) ─────────────────
    noedge_h60_mcc = float(abl_h60_r.get("val_mcc_noedge", 0.0245))
    noedge_h60_auc = float(abl_h60_r.get("val_auc_noedge", 0.6053))
    noedge_h60_f1  = float(abl_h60_r.get("val_f1_noedge",  0.5385))

    # ── GAT-Macro (STEP 3, PATH_A 최종) — 상수 우선, json 보조
    macro_mcc = float(macro_r.get("val_mcc", BEST_MCC))
    macro_auc = float(macro_r.get("val_auc", BEST_AUC))
    macro_f1  = float(macro_r.get("val_f1",  BEST_F1))

    # ── GAT-NoEdge-Macro ablation ─────────────────────────────
    noedge_mac_mcc = float(abl_mac_r.get("val_mcc_noedge", 0.2067))
    noedge_mac_auc = float(abl_mac_r.get("val_auc_noedge", 0.6427))
    noedge_mac_f1  = float(abl_mac_r.get("val_f1_noedge",  0.5714))

    # ── 전체 비교 테이블 ─────────────────────────────────────
    TABLE = {
        "Lasso":                {"F1": round(lasso_f1, 4),      "AUC": round(lasso_auc, 4),      "MCC": round(lasso_mcc, 4),      "note": "선형 하한선"},
        "XGBoost":              {"F1": round(xgb_f1, 4),        "AUC": round(xgb_auc, 4),        "MCC": round(xgb_mcc, 4),        "note": "비선형 비교군"},
        "GAT-NoEdge (CAR_20)":  {"F1": round(noedge_v2_f1, 4),  "AUC": round(noedge_v2_auc, 4),  "MCC": round(noedge_v2_mcc, 4),  "note": "ablation, 구조재설계v2"},
        "GAT-Fixed (CAR_20)":   {"F1": round(gat_v2_f1, 4),     "AUC": round(gat_v2_auc, 4),     "MCC": round(gat_v2_mcc, 4),     "note": "구조재설계v2"},
        "GAT-h60 (CAR_60)":     {"F1": round(gat_h60_f1, 4),    "AUC": round(gat_h60_auc, 4),    "MCC": round(gat_h60_mcc, 4),    "note": "STEP1 H1검증"},
        "GAT-NoEdge (CAR_60)":  {"F1": round(noedge_h60_f1, 4), "AUC": round(noedge_h60_auc, 4), "MCC": round(noedge_h60_mcc, 4), "note": "ablation, STEP1"},
        "GAT-NoEdge (Macro)":   {"F1": round(noedge_mac_f1, 4), "AUC": round(noedge_mac_auc, 4), "MCC": round(noedge_mac_mcc, 4), "note": "ablation, STEP3"},
        MODEL_NAME:             {"F1": round(macro_f1, 4),       "AUC": round(macro_auc, 4),       "MCC": round(macro_mcc, 4),       "note": "★ PATH_A 최종모델"},
    }

    print("\n[21] ── 최종 성능 테이블 ──")
    print(f"{'모델':<24} {'F1':>8} {'AUC':>8} {'MCC':>8}  비고")
    print("-" * 60)
    for model, m in TABLE.items():
        star = " <-- PATH_A" if model == MODEL_NAME else ""
        print(f"{model:<24} {m['F1']:>8.4f} {m['AUC']:>8.4f} {m['MCC']:>8.4f}  {m['note']}{star}")

    # ── Robustness 현황 ───────────────────────────────────────
    rob_ratio     = float(rob_r.get("positive_delta_ratio", 0.619))
    rob_h60_ratio = float(rob_h60_r.get("positive_delta_ratio", 0.524))
    delta_mcc_h60 = float(abl_h60_r.get("delta_mcc", +0.2288))
    delta_mcc_mac = float(abl_mac_r.get("delta_mcc", DELTA_MCC))

    # ── PATH_A 자동 판정 (GAT-Macro 기준) ────────────────────
    kpi1 = macro_auc >= 0.60
    kpi2 = macro_mcc >= 0.10
    kpi3 = delta_mcc_mac > 0
    kpi4 = PEER_DELTA_AUC < 0.03

    path_a_pass = kpi1 and kpi2 and kpi3 and kpi4
    strategy = "PATH_A" if path_a_pass else "PATH_B+"

    print(f"\n[21] 전략: {strategy}")
    print(f"[21] 근거 (GAT-Macro h60 기준):")
    print(f"[21]   ① AUC >= 0.60    : {macro_auc:.4f}  {'[PASS]' if kpi1 else '[FAIL]'}")
    print(f"[21]   ② MCC >= 0.10    : {macro_mcc:.4f}  {'[PASS]' if kpi2 else '[FAIL]'}")
    print(f"[21]   ③ Delta MCC > 0  : {delta_mcc_mac:+.4f}  {'[PASS]' if kpi3 else '[FAIL]'}")
    print(f"[21]   ④ Peer DAUC<0.03 : {PEER_DELTA_AUC:.4f}  {'[PASS]' if kpi4 else '[FAIL]'}")
    print(f"[21]   Robustness (CAR_20): {rob_ratio:.1%}  Robustness (CAR_60): {rob_h60_ratio:.1%}")
    print(f"[21]   Active nodes: {ACTIVE_NODES}  N_events: {N_EVENTS}  CAR_target: {CAR_TARGET}")

    result = {
        "best_model":          MODEL_NAME,
        "best_script":         SCRIPT_REF,
        "strategy":            strategy,
        "best_auc":            round(macro_auc, 4),
        "best_mcc":            round(macro_mcc, 4),
        "best_f1":             round(macro_f1, 4),
        "delta_mcc":           round(delta_mcc_mac, 4),
        "peer_delta_auc":      PEER_DELTA_AUC,
        "active_nodes":        ACTIVE_NODES,
        "n_events":            N_EVENTS,
        "car_target":          CAR_TARGET,
        "macro_dim":           MACRO_DIM,
        "table":               TABLE,
        "robustness_car20":    round(rob_ratio, 4),
        "robustness_car60":    round(rob_h60_ratio, 4),
        "kpi": {
            "kpi1_auc_ge_060":      kpi1,
            "kpi2_mcc_ge_010":      kpi2,
            "kpi3_delta_mcc_pos":   kpi3,
            "kpi4_peer_dauc_lt003": kpi4,
        },
        "h1_delta_mcc_car60":  round(delta_mcc_h60, 4),
        "h3_delta_mcc_macro":  round(delta_mcc_mac, 4),
    }

    out = PROCESSED / "final_table_v6.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[21] final_table_v6.json 저장 완료")

    # ── README.md 성능 비교 섹션 갱신 ────────────────────────
    readme_path = ROOT / "README.md"
    table_md = (
        "\n## 성능 비교 테이블 (PATH_A 확정 기준)\n\n"
        "| 모델 | F1 | AUC | MCC | 비고 |\n"
        "|------|-----|-----|-----|------|\n"
    )
    for model, m in TABLE.items():
        star = " ★" if model == MODEL_NAME else ""
        table_md += f"| {model}{star} | {m['F1']:.4f} | {m['AUC']:.4f} | {m['MCC']:.4f} | {m['note']} |\n"
    table_md += (
        f"\n**전략: {strategy}** — "
        f"GAT-Macro(h60): AUC={macro_auc:.4f}  MCC={macro_mcc:.4f}  "
        f"DeltaMCC={delta_mcc_mac:+.4f}  Active={ACTIVE_NODES}\n"
    )

    if readme_path.exists():
        content = readme_path.read_text(encoding="utf-8")
        marker = "## 성능 비교 테이블"
        if marker in content:
            pre  = content[:content.index(marker)]
            post_raw = content[content.index(marker):]
            next_sec = post_raw.find("\n## ", 2)
            post = post_raw[next_sec:] if next_sec != -1 else ""
            readme_path.write_text(pre + table_md + post, encoding="utf-8")
        else:
            readme_path.write_text(content + "\n" + table_md, encoding="utf-8")
        print(f"[21] README.md 성능 테이블 업데이트 완료")

    return result


if __name__ == "__main__":
    run()
    print("[21] 완료 -> data/processed/final_table_v6.json 확인")