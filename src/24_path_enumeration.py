"""
STEP 1: 공급망 경로 열거 (Path Enumeration)
Granger 인과성 기반 T2->T1->Samsung 경로 목록 산출.

출력: data/processed/paths_enumerated.csv
      data/processed/path_enumeration_summary.json
"""

import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path

# ── 설정 ──────────────────────────────────────────────────
P_THRESH_T2T1 = 0.10   # T2->T1 Granger 유의 기준
P_THRESH_T1SAM_HARD = 0.10   # T1->Samsung hard edge 기준
P_THRESH_T1SAM_RELAX = 0.15  # 완화 기준 (경로 수 확보용)

OUT_DIR = Path("data/processed")
# ──────────────────────────────────────────────────────────


def load_granger(gr_path="data/processed/granger_results.csv"):
    gr = pd.read_csv(gr_path)
    return gr


def get_best_lag_row(gr, cause, effect):
    """cause->effect 엣지에서 p_pair_min 행 반환 (F-stat 추출용)."""
    sub = gr[(gr["cause"] == cause) & (gr["effect"] == effect)]
    if sub.empty:
        return None
    return sub.loc[sub["p_pair_min"].idxmin()]


def main():
    gr = load_granger()

    # ── T2->T1 유의 엣지 (unique pairs, p_pair_min 기준) ──
    t2t1_all = (
        gr[gr["cause"].str.startswith("t2_") & gr["effect"].str.startswith("t1_")]
        [["cause", "effect", "p_pair_min", "f_stat", "lag"]]
        .copy()
    )
    # 각 (cause, effect) 쌍의 best lag 행 추출
    t2t1_best = (
        t2t1_all.sort_values("p_pair_min")
        .drop_duplicates(subset=["cause", "effect"])
        .reset_index(drop=True)
    )
    t2t1_sig = t2t1_best[t2t1_best["p_pair_min"] < P_THRESH_T2T1].copy()
    t2t1_sig = t2t1_sig.rename(columns={
        "cause": "t2", "effect": "t1",
        "p_pair_min": "p_t2t1", "f_stat": "fstat_t2t1", "lag": "lag_t2t1"
    })

    # ── T1->Samsung 엣지 (hard Granger 우선, 완화 fallback) ──
    t1sam_all = (
        gr[gr["effect"] == "samsung"][["cause", "p_pair_min", "f_stat", "lag"]]
        .copy()
    )
    t1sam_best = (
        t1sam_all.sort_values("p_pair_min")
        .drop_duplicates(subset=["cause"])
        .reset_index(drop=True)
    )
    t1sam_best = t1sam_best.rename(columns={
        "cause": "t1", "p_pair_min": "p_t1sam",
        "f_stat": "fstat_t1sam", "lag": "lag_t1sam"
    })

    # hard / relaxed 분류
    t1sam_best["t1sam_type"] = np.where(
        t1sam_best["p_t1sam"] < P_THRESH_T1SAM_HARD, "hard",
        np.where(t1sam_best["p_t1sam"] < P_THRESH_T1SAM_RELAX, "relaxed", "none")
    )
    t1sam_filtered = t1sam_best[t1sam_best["t1sam_type"] != "none"].copy()

    # soft 연결 (correlation-based) T1 기업 — Granger에 없는 T1 보완
    with open("data/processed/all_edges_combined.json", encoding="utf-8") as f:
        ec = json.load(f)
    soft_t1sam = {
        e["source"]: e["weight"]
        for e in ec["edges"]
        if e.get("target") == "samsung"
        and e["source"].startswith("t1_")
        and e.get("edge_type") == "soft"
    }
    # soft T1 중 Granger 결과에 없는 T1 추가 (proxy F-stat 부여)
    median_fstat_t1sam = t1sam_filtered["fstat_t1sam"].median() if not t1sam_filtered.empty else 1.0
    existing_t1_in_granger = set(t1sam_filtered["t1"].tolist())
    soft_rows = []
    for t1_code, corr_w in soft_t1sam.items():
        if t1_code not in existing_t1_in_granger:
            soft_rows.append({
                "t1": t1_code, "p_t1sam": 0.20,  # soft 에 임의 p
                "fstat_t1sam": median_fstat_t1sam * corr_w,  # proxy
                "lag_t1sam": 5, "t1sam_type": "soft"
            })
    if soft_rows:
        t1sam_filtered = pd.concat(
            [t1sam_filtered, pd.DataFrame(soft_rows)], ignore_index=True
        )

    # ── 경로 열거: T2->T1 sig × T1->Samsung (any type) ──
    paths_df = t2t1_sig.merge(t1sam_filtered, on="t1", how="inner")
    paths_df["path_id"] = [f"P{i+1:03d}" for i in range(len(paths_df))]
    paths_df["path_label"] = (
        paths_df["t2"] + " -> " + paths_df["t1"] + " -> samsung"
    )

    # ── 복합 가중치 계산 ──
    # 두 엣지 F-stat의 기하평균으로 경로 강도 정의
    paths_df["composite_weight_raw"] = np.sqrt(
        paths_df["fstat_t2t1"] * paths_df["fstat_t1sam"].clip(lower=0.01)
    )
    # 0~1 정규화
    w_max = paths_df["composite_weight_raw"].max()
    paths_df["composite_weight"] = paths_df["composite_weight_raw"] / w_max

    # ── 경로 유형 분류 ──
    paths_df["path_type"] = paths_df["t1sam_type"].map({
        "hard": "hard_hard",    # 양쪽 모두 hard Granger
        "relaxed": "hard_relax", # T2->T1 hard, T1->Sam relaxed
        "soft": "hard_soft"     # T2->T1 hard, T1->Sam soft
    })

    # 출력 컬럼 정렬
    out_cols = [
        "path_id", "path_label", "t2", "t1",
        "p_t2t1", "fstat_t2t1", "lag_t2t1",
        "p_t1sam", "fstat_t1sam", "lag_t1sam",
        "composite_weight", "path_type"
    ]
    paths_df = paths_df[out_cols].sort_values("composite_weight", ascending=False)

    paths_df.to_csv(OUT_DIR / "paths_enumerated.csv", index=False, encoding="utf-8")
    print(f"paths_enumerated.csv saved: {len(paths_df)} paths")

    # ── 요약 ──
    type_counts = paths_df["path_type"].value_counts().to_dict()
    summary = {
        "n_paths_total": len(paths_df),
        "n_t2_unique": int(paths_df["t2"].nunique()),
        "n_t1_unique": int(paths_df["t1"].nunique()),
        "n_hard_hard": int(type_counts.get("hard_hard", 0)),
        "n_hard_relax": int(type_counts.get("hard_relax", 0)),
        "n_hard_soft": int(type_counts.get("hard_soft", 0)),
        "p_thresh_t2t1": P_THRESH_T2T1,
        "p_thresh_t1sam_hard": P_THRESH_T1SAM_HARD,
        "p_thresh_t1sam_relax": P_THRESH_T1SAM_RELAX,
        "top5_paths": paths_df.head(5)[["path_id", "path_label", "composite_weight"]].to_dict("records"),
    }
    with open(OUT_DIR / "path_enumeration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[경로 열거 결과]")
    print(f"  총 경로 수    : {summary['n_paths_total']}")
    print(f"  unique T2     : {summary['n_t2_unique']}")
    print(f"  unique T1     : {summary['n_t1_unique']}")
    print(f"  hard-hard     : {summary['n_hard_hard']}")
    print(f"  hard-relaxed  : {summary['n_hard_relax']}")
    print(f"  hard-soft     : {summary['n_hard_soft']}")
    print(f"\n상위 5 경로:")
    for row in summary["top5_paths"]:
        print(f"  [{row['path_id']}] {row['path_label']}  weight={row['composite_weight']:.4f}")


if __name__ == "__main__":
    main()