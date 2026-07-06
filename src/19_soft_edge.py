# ============================================================
# Script : 03c_soft_edge.py
# Input  : data/processed/returns_df.pkl
#          data/processed/granger_edges_expanded.json
# Output : data/processed/all_edges_combined.json
# Note   : PATCH v5 STEP 5
#          주가 수익률 상관계수 기반 soft edge 생성
#          hard edge(Granger)와 중복 쌍 제외 후 통합
#          edge_type: 'hard'(Granger) / 'soft'(correlation)
# ============================================================

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

SOFT_THRESHOLD = 0.30  # 절대 상관계수 임계치


def _load_nodes(edge_exp: dict) -> list[str]:
    all_edges = edge_exp["edges_1hop"] + edge_exp["edges_2hop"]
    nodes = sorted(set(
        [e["source"] for e in all_edges] + [e["target"] for e in all_edges]
    ))
    return nodes


def build_soft_edges(
    returns: pd.DataFrame,
    nodes: list[str],
    hard_pairs: set[tuple],
    threshold: float,
) -> list[dict]:
    available = [n for n in nodes if n in returns.columns]
    missing = set(nodes) - set(available)
    if missing:
        print(f"[03c] returns_df에 없는 노드 {len(missing)}개 건너뜀: {sorted(missing)}")

    corr = returns[available].corr().abs()

    soft_edges = []
    for i, n1 in enumerate(available):
        for n2 in available[i + 1:]:
            if (n1, n2) in hard_pairs or (n2, n1) in hard_pairs:
                continue
            c = corr.loc[n1, n2]
            if np.isnan(c) or c <= threshold:
                continue
            for src, tgt in [(n1, n2), (n2, n1)]:
                soft_edges.append({
                    "source"   : src,
                    "target"   : tgt,
                    "weight"   : float(c),
                    "edge_type": "soft",
                })

    return soft_edges


def run():
    returns = pd.read_pickle(PROCESSED / "returns_df.pkl")

    with open(PROCESSED / "granger_edges_expanded.json", encoding="utf-8") as f:
        edge_exp = json.load(f)

    nodes = _load_nodes(edge_exp)
    hard_edges = edge_exp["edges_1hop"] + edge_exp["edges_2hop"]

    # hard edge는 edge_type 필드 추가
    for e in hard_edges:
        e.setdefault("edge_type", "hard")

    hard_pairs = {(e["source"], e["target"]) for e in hard_edges}

    soft_edges = build_soft_edges(returns, nodes, hard_pairs, SOFT_THRESHOLD)

    print(f"[03c] Hard edges : {len(hard_edges)}개")
    print(f"[03c] Soft edges : {len(soft_edges)}개  (|corr| > {SOFT_THRESHOLD})")
    print(f"[03c] 총 엣지    : {len(hard_edges) + len(soft_edges)}개")

    # Samsung으로 들어오는 soft edge 수
    n_soft_to_samsung = sum(1 for e in soft_edges if e["target"] == "samsung")
    print(f"[03c] Samsung 방향 soft edge: {n_soft_to_samsung}개")

    output = {
        "edges"         : hard_edges + soft_edges,
        "n_hard"        : len(hard_edges),
        "n_soft"        : len(soft_edges),
        "soft_threshold": SOFT_THRESHOLD,
        "n_soft_to_samsung": n_soft_to_samsung,
    }

    out_path = PROCESSED / "all_edges_combined.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"[03c] {out_path.name} 저장 완료")


if __name__ == "__main__":
    run()