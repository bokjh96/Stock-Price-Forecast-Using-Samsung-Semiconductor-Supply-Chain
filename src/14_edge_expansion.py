# ============================================================
# Script : 03b_edge_expansion.py
# Input  : data/processed/granger_edge_weights.json
# Output : data/processed/granger_edges_expanded.json
# Note   : PATCH v5 STEP 1
#          기존 granger_edge_weights.json (BH α=0.10) 에서
#          edges_loose (p≤0.10) / edges_strict (p≤0.05) 분리 후
#          2-hop 경로 (Tier2→Tier1→Samsung) 가중치 엣지 생성
#          목표: Samsung 방향 엣지 ≥ 8 (Active attention 가능 조건)
# ============================================================

import json
from pathlib import Path

import networkx as nx

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

ALPHA_LOOSE  = 0.10   # 탐색용 (discovery)
ALPHA_STRICT = 0.05   # 보고용 (confirmed)
DECAY        = 0.7    # 2-hop 가중치 감쇠


def _parse_edges(gew: dict, alpha: float) -> list[dict]:
    """granger_edge_weights.json (dict 형식) → edge list 변환."""
    edges = []
    for key, val in gew.items():
        if val["p_corrected"] > alpha:
            continue
        src, tgt = [s.strip() for s in key.split("→")]
        edges.append({
            "source":      src,
            "target":      tgt,
            "weight":      float(val["weight"]),
            "lag":         int(val["lag"]),
            "p_corrected": float(val["p_corrected"]),
        })
    return edges


def run():
    gew = json.loads((PROCESSED / "granger_edge_weights.json").read_text(encoding="utf-8"))

    edges_loose  = _parse_edges(gew, ALPHA_LOOSE)
    edges_strict = _parse_edges(gew, ALPHA_STRICT)

    print(f"[03b] BH-FDR α={ALPHA_LOOSE} (loose)  : {len(edges_loose)} 엣지")
    print(f"[03b] BH-FDR α={ALPHA_STRICT} (strict) : {len(edges_strict)} 엣지")

    # ── 2-hop 확장 (loose 기준 사용 → 더 많은 후보) ───────────
    G = nx.DiGraph()
    for e in edges_loose:
        G.add_edge(e["source"], e["target"],
                   weight=e["weight"], lag=e["lag"])

    SAMSUNG = "samsung"
    edges_2hop: list[dict] = []

    for t2 in [n for n in G.nodes if n.startswith("t2_")]:
        for t1 in G.successors(t2):
            if not t1.startswith("t1_"):
                continue
            if not G.has_edge(t1, SAMSUNG):
                continue
            w_t2t1 = G[t2][t1]["weight"]
            w_t1s  = G[t1][SAMSUNG]["weight"]
            w_2hop = w_t2t1 * w_t1s * DECAY
            edges_2hop.append({
                "source":  t2,
                "target":  SAMSUNG,
                "weight":  round(float(w_2hop), 4),
                "hop":     2,
                "path":    f"{t2}→{t1}→{SAMSUNG}",
                "via_t1":  t1,
            })

    print(f"[03b] 1-hop 엣지 : {len(edges_loose)}")
    print(f"[03b] 2-hop 엣지 : {len(edges_2hop)}")
    print(f"[03b] 합계       : {len(edges_loose) + len(edges_2hop)}")

    n_to_samsung = sum(
        1 for e in edges_loose + edges_2hop if e["target"] == SAMSUNG
    )
    print(f"[03b] Samsung 방향 엣지: {n_to_samsung}")

    if n_to_samsung >= 8:
        verdict = "✅ 활성 엣지 충분 → STEP 3 진행"
    elif n_to_samsung >= 4:
        verdict = "⚠️ 활성 엣지 부족 → STEP 5 (Soft Edge) 추가 필요"
    else:
        verdict = "❌ 활성 엣지 매우 부족 → 그래프 구조 자체 문제"

    print(f"[03b] 판정: {verdict}")

    print("\n[03b] 2-hop 경로 상세:")
    for e in sorted(edges_2hop, key=lambda x: -x["weight"]):
        print(f"  {e['path']}  w={e['weight']:.2f}")

    output = {
        "edges_loose":     edges_loose,
        "edges_strict":    edges_strict,
        "edges_2hop":      edges_2hop,
        "edges_1hop":      edges_loose,
        "total_edges":     len(edges_loose) + len(edges_2hop),
        "n_to_samsung":    n_to_samsung,
        "alpha_loose":     ALPHA_LOOSE,
        "alpha_strict":    ALPHA_STRICT,
        "decay_factor":    DECAY,
        "verdict":         verdict,
    }

    out_path = PROCESSED / "granger_edges_expanded.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n[03b] granger_edges_expanded.json 저장 완료")
    return output


if __name__ == "__main__":
    run()
    print("[03b] 완료 → data/processed/granger_edges_expanded.json 확인")
