# ============================================================
# Script : 24_attention_top5_validation.py
# Input  : data/processed/gat_macro_result.json    (best_hp)
#          data/processed/labels_binary_h60.csv
#          data/processed/all_edges_combined.json
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/returns_df.pkl
#          data/processed/meta_df.pkl
# Output : data/processed/attention_top5_validation.csv
#          data/processed/attention_weights_macro.json
#
# Note   : TD-2026-05-POST-V2-FOLLOWUP Phase 1 Task B
#          KPI⑤ — Samsung 수신 Attention Top-5 교차 검증
#          GAT-Macro(h60) 최종 모델 기준 attention weight 추출
#          Samsung 노드(idx=0) 수신 가중치 상위 5개 기업 식별
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
SRC       = Path(__file__).parent

import importlib.util

# stdout 래핑은 07f가 처음 로드될 때 한 번만 수행 — 이 스크립트에서 중복 래핑 금지
def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_gf  = _load_module("gat_fixed", SRC / "07f_gat_fixed.py")
_m23 = _load_module("gat_macro",  SRC / "23_gat_with_macro_context.py")

build_graph              = _gf.build_graph
build_model_and_run      = _gf.build_model_and_run
SAMSUNG_NODE_IDX         = _gf.SAMSUNG_NODE_IDX
build_dataset_with_macro = _m23.build_dataset_with_macro


def run():
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    A, E, companies = build_graph(edge_data, meta_df, edge_filter="hard")

    # best_hp 로드
    macro_result = json.load(open(PROCESSED / "gat_macro_result.json", encoding="utf-8"))
    best_hp = macro_result["best_hp"]
    print(f"[24] best_hp: {best_hp}")

    # h60 레이블 + 10D Macro 데이터셋
    h60_path = PROCESSED / "labels_binary_h60.csv"
    H_all, mac_all, y_all, n_train, n_val = build_dataset_with_macro(
        h60_path, feat_df, derived_df, companies, returns_df,
    )

    # ── Attention Weight 추출 ─────────────────────────────────
    print("\n[24] GAT-Macro 재실행 (attention 추출용)...")
    r = build_model_and_run(
        H_all, mac_all, y_all, A, E,
        n_train, n_val,
        hp=best_hp, epochs=100,
        use_edge=True, tag="Attn_Extract",
    )
    alpha_mean = r["alpha_mean"]   # shape: (N, N)
    print(f"[24] AUC={r['auc']:.4f}  MCC={r['mcc']:.4f}  Active={r['active_nodes']}")

    # ── Samsung 수신 Attention (열 방향) ──────────────────────
    # alpha[i, j] = i가 j에게 보내는 attention → Samsung 열(j=0)이 Samsung 수신
    samsung_col = alpha_mean[:, SAMSUNG_NODE_IDX]   # (N,) — 각 노드 → Samsung

    # 정규화
    a_norm = samsung_col / (samsung_col.sum() + 1e-10)
    active_nodes = int((a_norm > 0.03).sum())
    print(f"\n[24] Samsung 수신 Attention (정규화):")
    print(f"[24] active_nodes (>3%): {active_nodes}")

    # ── Top-5 추출 ────────────────────────────────────────────
    top5_idx = a_norm.argsort()[-5:][::-1]

    records = []
    print(f"\n[24] ── Attention Top-5 Samsung 수신 경로 ──")
    for rank, idx in enumerate(top5_idx):
        company = companies.iloc[idx]
        code    = company["종목코드"]
        # 회사명 칼럼 탐색
        name_col = next((c for c in company.index if "명" in str(c) or "name" in str(c).lower()), None)
        name     = company[name_col] if name_col else "unknown"
        tier     = company["tier"]
        weight   = float(a_norm[idx])
        raw_w    = float(samsung_col[idx])
        tier_str = {0: "Samsung", 1: "Tier1", 2: "Tier2"}.get(int(tier), "Unknown")

        print(f"[24] Rank {rank+1}: {name}({code})  tier={tier_str}  "
              f"attention={weight:.4f} (raw={raw_w:.4f})")

        records.append({
            "rank":             rank + 1,
            "company_code":     code,
            "company_name":     name,
            "tier":             tier_str,
            "attention_weight": round(weight, 4),
            "raw_attention":    round(raw_w, 4),
            # KPI⑤ 교차 검증 항목 (사람이 채워야 함)
            "dart_samsung_revenue_pct": None,   # DART 조회 필요
            "dart_mentioned":           None,   # 사업보고서 명시 여부
            "granger_edge_to_samsung":  int(A[idx, SAMSUNG_NODE_IDX] > 0),
            "kpi5_match":               None,   # 검증 후 기재
        })

    df_out = pd.DataFrame(records)
    out_csv = PROCESSED / "attention_top5_validation.csv"
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[24] attention_top5_validation.csv 저장 완료")

    # ── Attention 전체 저장 (해석용) ─────────────────────────
    # 전체 attention matrix (N × N) → 삼성전자 열만 저장
    samsung_attn_dict = {}
    for idx in range(len(companies)):
        company = companies.iloc[idx]
        code    = company["종목코드"]
        name_col = next((c for c in company.index if "명" in str(c) or "name" in str(c).lower()), None)
        name     = company[name_col] if name_col else code
        samsung_attn_dict[f"{code}_{name}"] = {
            "attention_norm": round(float(a_norm[idx]), 6),
            "attention_raw":  round(float(samsung_col[idx]), 6),
            "tier":           int(company["tier"]),
            "granger_edge":   int(A[idx, SAMSUNG_NODE_IDX] > 0),
        }

    attn_out = {
        "model":          "GAT-Macro (h60)",
        "script":         "23_gat_with_macro_context.py",
        "auc":            round(r["auc"], 4),
        "mcc":            round(r["mcc"], 4),
        "active_nodes":   active_nodes,
        "samsung_attention": samsung_attn_dict,
        "top5": [
            {
                "rank": rec["rank"],
                "code": rec["company_code"],
                "name": rec["company_name"],
                "tier": rec["tier"],
                "weight": rec["attention_weight"],
            }
            for rec in records
        ],
        "kpi5_note": (
            "dart_samsung_revenue_pct, dart_mentioned, kpi5_match 칼럼은 "
            "DART 사업보고서 수동 검색 후 attention_top5_validation.csv에 기재"
        ),
    }

    attn_json = PROCESSED / "attention_weights_macro.json"
    with open(attn_json, "w", encoding="utf-8") as f:
        json.dump(attn_out, f, indent=2, ensure_ascii=False)
    print(f"[24] attention_weights_macro.json 저장 완료")

    # ── Granger 엣지 보유 비율 ────────────────────────────────
    granger_count = sum(r["granger_edge_to_samsung"] for r in records)
    print(f"\n[24] Top-5 중 Granger 엣지 보유: {granger_count}/5개")
    print(f"[24] KPI⑤ 수동 검증 항목:")
    print(f"[24]   attention_top5_validation.csv 열기")
    print(f"[24]   각 기업 DART 조회 후 dart_samsung_revenue_pct, dart_mentioned 기재")
    print(f"[24]   3개 이상 일치 시 KPI⑤ PASS")

    return attn_out


if __name__ == "__main__":
    run()
    print("[24] 완료 -> data/processed/attention_top5_validation.csv 확인")