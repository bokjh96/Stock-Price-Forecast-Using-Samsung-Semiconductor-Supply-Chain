# ============================================================
# Script : 10c_robustness_binary.py
# Input  : data/processed/gat_macro_result.json   (best_hp)
#          data/processed/car_values.csv           (CAR_60 기준)
#          data/processed/all_edges_combined.json
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/meta_df.pkl
#          data/processed/returns_df.pkl
# Output : data/processed/robustness_binary.csv
#          data/processed/robustness_binary_summary.json
#
# Note   : TD-2026-05-POST-V2-FOLLOWUP Phase 1 Task C
#          GAT-Macro(h60) 기준 동기화:
#            - CAR_60 타겟 (K 범위 상향: 1.5~4.5)
#            - 4D 노드 피처 (ret, vol, vol_std, SDI)
#            - 10D Macro Context (gsm+spi+sox+kospi_semi+dram+nand+vix+usd_krw+copper+short_ban)
#          positive_delta_ratio >= 50% 목표
# ============================================================

from __future__ import annotations

import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
SRC       = Path(__file__).parent

import importlib.util
_spec = importlib.util.spec_from_file_location("gat_fixed", SRC / "07f_gat_fixed.py")
_gf   = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gf)

build_graph         = _gf.build_graph
build_model_and_run = _gf.build_model_and_run

# CAR_60 기준 K 범위 (GAT-Macro와 동일)
K_LIST = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
SPLITS = [(0.60, 0.20), (0.70, 0.15), (0.75, 0.125)]

# Macro 피처 (23_gat_with_macro_context.py와 동기화)
# Phase 1.2: sox, kospi_semi 제거 (Peer Proxy 오염 차단)
MACRO_FROM_DERIVED = ["gsm", "spi"]
MACRO_FROM_RETURNS = ["dram", "nand", "usd_krw", "vix", "copper", "short_ban"]
MA_WINDOW  = 5
VOL_WINDOW = 20


def _preprocess_macro(series: pd.Series) -> pd.Series:
    # Phase 1.1: expanding window 실시간 정규화 (미래 참조 차단)
    s  = series.fillna(0).rolling(MA_WINDOW, min_periods=1).mean()
    mu  = s.expanding(min_periods=30).mean()
    sig = s.expanding(min_periods=30).std()
    return (s - mu).div(sig + 1e-8).fillna(0)


def build_dataset_with_split(
    car_path: Path,
    feat_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    companies: pd.DataFrame,
    returns_df: pd.DataFrame,
    K: float,
    train_ratio: float,
    val_ratio: float,
) -> tuple:
    """GAT-Macro 기준: 4D 노드 피처 + 10D Macro Context + CAR_60 레이블"""
    car = pd.read_csv(car_path, parse_dates=["date"])
    car60_abs = car["CAR_60"].abs()
    sigma_t   = car["sigma_t"]
    car["spillover_label"] = (car60_abs > K * sigma_t).astype(int)

    # Macro 전처리
    derived_macro = {c: _preprocess_macro(derived_df[c])
                     for c in MACRO_FROM_DERIVED if c in derived_df.columns}
    returns_macro = {c: _preprocess_macro(returns_df[c])
                     for c in MACRO_FROM_RETURNS if c in returns_df.columns}
    all_macro_cols = ([c for c in MACRO_FROM_DERIVED if c in derived_macro] +
                      [c for c in MACRO_FROM_RETURNS  if c in returns_macro])
    mac_dim = len(all_macro_cols)

    # rolling std 사전 계산
    roll_std_cache: dict[str, pd.Series] = {}
    for _, company in companies.iterrows():
        code = company["종목코드"]
        tier = company["tier"]
        col  = ("samsung"    if tier == 0
                else f"t1_{code}" if tier == 1
                else f"t2_{code}")
        if col in returns_df.columns:
            roll_std_cache[code] = returns_df[col].rolling(VOL_WINDOW).std().fillna(0)

    NODE_FEAT_DIM = 4
    H_list, mac_list, y_list = [], [], []

    for _, row in car.iterrows():
        d = row["date"]
        if d not in feat_df.index:
            continue
        pos = feat_df.index.get_loc(d)
        if pos == 0:
            continue
        prev = feat_df.index[pos - 1]

        H = np.zeros((len(companies), NODE_FEAT_DIM), dtype=np.float32)
        for idx, company in companies.iterrows():
            code    = company["종목코드"]
            tier    = company["tier"]
            ret_col = ("samsung"    if tier == 0
                       else f"t1_{code}" if tier == 1
                       else f"t2_{code}")
            vol_col = f"vol_{code}"
            sdi_col = f"sdi_{code}"

            if ret_col in feat_df.columns and prev in feat_df.index:
                v = feat_df.loc[prev, ret_col]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    H[idx, 0] = float(v)
            if vol_col in returns_df.columns:
                v = returns_df[vol_col].get(prev)
                if v is not None and not np.isnan(float(v)):
                    H[idx, 1] = float(v)
            if code in roll_std_cache and prev in roll_std_cache[code].index:
                H[idx, 2] = float(roll_std_cache[code].loc[prev])
            if tier != 0 and sdi_col in derived_df.columns and prev in derived_df.index:
                v = derived_df.loc[prev, sdi_col]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    H[idx, 3] = float(v)

        macro = np.zeros(mac_dim, dtype=np.float32)
        for mi, col in enumerate(all_macro_cols):
            src = derived_macro if col in derived_macro else returns_macro
            if col in src and prev in src[col].index:
                v = src[col].loc[prev]
                if not (np.isnan(v) if isinstance(v, float) else False):
                    macro[mi] = float(v)

        H_list.append(H)
        mac_list.append(macro)
        y_list.append(int(row["spillover_label"]))

    H_all   = np.stack(H_list)
    mac_all = np.stack(mac_list)
    y_all   = np.array(y_list)
    n       = len(y_all)
    n_train = int(n * train_ratio)
    n_val   = max(int(n * val_ratio), 5)
    n_train = min(n_train, n - n_val)
    return H_all, mac_all, y_all, n_train, n_val


def run():
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")
    car_path   = PROCESSED / "car_values.csv"

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    # GAT-Macro와 동일 그래프 (hard 엣지)
    A, E, companies = build_graph(edge_data, meta_df, edge_filter="hard")

    # best_hp: gat_macro_result.json 우선, 없으면 gat_fixed_result.json
    default_hp = {"hidden_dim": 32, "num_heads": 4, "dropout": 0.2,
                  "entropy_reg_weight": 0.001, "lr": 0.005}
    for hp_file in ["gat_macro_result.json", "gat_fixed_h60_result.json",
                    "gat_fixed_result.json"]:
        hp_path = PROCESSED / hp_file
        if hp_path.exists():
            data = json.load(open(hp_path, encoding="utf-8"))
            best_hp = data.get("best_hp", default_hp)
            print(f"[10c] HP 로드: {hp_file}")
            break
    else:
        best_hp = default_hp
    print(f"[10c] HP: {best_hp}")
    print(f"[10c] 기준: CAR_60  노드피처=4D  Macro={len(MACRO_FROM_DERIVED)+len(MACRO_FROM_RETURNS)}D")

    records = []

    for K in K_LIST:
        # K별 양성 비율 확인
        car_df = pd.read_csv(car_path)
        pos_ratio = (car_df["CAR_60"].abs() > K * car_df["sigma_t"]).mean()

        for tr_r, va_r in SPLITS:
            cfg_tag = f"K={K:.2f}_split=({tr_r:.2f},{va_r:.2f})"
            print(f"\n[10c] {cfg_tag}  양(1)={pos_ratio:.1%}")

            H_all, mac_all, y_all, n_train, n_val = build_dataset_with_split(
                car_path, feat_df, derived_df, companies, returns_df,
                K, tr_r, va_r,
            )

            if n_train < 10 or n_val < 5:
                print(f"[10c] 데이터 부족 스킵")
                continue
            if int((y_all[:n_train] == 1).sum()) < 3:
                print(f"[10c] train 양성 샘플 부족 스킵")
                continue

            r_fixed = build_model_and_run(
                H_all, mac_all, y_all, A, E,
                n_train, n_val, hp=best_hp, epochs=50,
                use_edge=True, tag=f"fixed_{cfg_tag}",
            )
            r_noedge = build_model_and_run(
                H_all, mac_all, y_all, A, E,
                n_train, n_val, hp=best_hp, epochs=50,
                use_edge=False, tag=f"noedge_{cfg_tag}",
            )

            delta_mcc = round(float(r_fixed["mcc"]) - float(r_noedge["mcc"]), 4)
            active    = r_fixed.get("active_nodes", 0)
            check     = "[+]" if delta_mcc > 0 else "[-]"
            print(f"[10c] Delta MCC={delta_mcc:+.4f}  {check}  Active={active}")

            records.append({
                "K":          K,
                "train_ratio": tr_r,
                "val_ratio":   va_r,
                "pos_ratio":   round(float(pos_ratio), 4),
                "gat_mcc":     r_fixed["mcc"],
                "gat_auc":     r_fixed["auc"],
                "noedge_mcc":  r_noedge["mcc"],
                "noedge_auc":  r_noedge["auc"],
                "delta_mcc":   delta_mcc,
                "active_nodes": active,
                "positive":    int(delta_mcc > 0),
            })

    df = pd.DataFrame(records)
    df.to_csv(PROCESSED / "robustness_binary.csv", index=False, encoding="utf-8-sig")

    n_pos   = int(df["positive"].sum())  if len(df) > 0 else 0
    n_total = len(df)
    pos_ratio_final = n_pos / n_total if n_total > 0 else 0.0
    mean_delta = float(df["delta_mcc"].mean()) if len(df) > 0 else 0.0
    std_delta  = float(df["delta_mcc"].std())  if len(df) > 0 else 0.0
    mean_active = float(df["active_nodes"].mean()) if len(df) > 0 else 0.0

    k_sensitivity = {}
    for K in K_LIST:
        sub = df[df["K"] == K]
        if len(sub) > 0:
            k_sensitivity[str(K)] = round(float(sub["delta_mcc"].mean()), 4)

    split_sensitivity = {}
    for tr_r, va_r in SPLITS:
        key = f"({tr_r},{va_r})"
        sub = df[(df["train_ratio"] == tr_r) & (df["val_ratio"] == va_r)]
        if len(sub) > 0:
            split_sensitivity[key] = round(float(sub["delta_mcc"].mean()), 4)

    kpi6_pass = mean_active >= 10

    # ── TASK 04: Wilcoxon 단측 검정 (엣지 기여 유의성) ──────────
    import importlib.util as _ilu
    _s  = _ilu.spec_from_file_location("utils_stats", SRC / "utils_stats.py")
    _u  = _ilu.module_from_spec(_s); _s.loader.exec_module(_u)
    wilcoxon_result = _u.wilcoxon_test(df["delta_mcc"].tolist())
    print(f"\n[10c] ── TASK04 Wilcoxon 검정 결과 ──")
    print(f"[10c] H0: median(delta_mcc) <= 0  H1: > 0")
    print(f"[10c] median={wilcoxon_result['median_delta']:.4f}  "
          f"p={wilcoxon_result['p_value']:.4f}  "
          f"{'[유의]' if wilcoxon_result['significant'] else '[비유의]'}  "
          f"n={wilcoxon_result['n_samples']}")

    summary = {
        "reference_model":      "GAT-Macro (h60)",
        "reference_script":     "23_gat_with_macro_context.py",
        "car_horizon":          "CAR_60",
        "node_feat_dim":        4,
        "macro_dim":            len(MACRO_FROM_DERIVED) + len(MACRO_FROM_RETURNS),
        "positive_delta_ratio": round(pos_ratio_final, 4),
        "n_positive":           n_pos,
        "n_total":              n_total,
        "mean_delta_mcc":       round(mean_delta, 4),
        "std_delta_mcc":        round(std_delta,  4),
        "mean_active_nodes":    round(mean_active, 2),
        "kpi6_active_ge10":     kpi6_pass,
        "k_sensitivity":        k_sensitivity,
        "split_sensitivity":    split_sensitivity,
        # TASK 04: 통계 유의성
        "wilcoxon": {
            "statistic":     wilcoxon_result["statistic"],
            "p_value":       wilcoxon_result["p_value"],
            "significant":   wilcoxon_result["significant"],
            "median_delta":  wilcoxon_result["median_delta"],
            "note":          wilcoxon_result["note"],
        },
    }

    print(f"\n[10c] ── Robustness 요약 (GAT-Macro h60 기준) ──")
    print(f"[10c] positive_delta_ratio = {pos_ratio_final:.1%}  ({n_pos}/{n_total})")
    print(f"[10c] mean Delta MCC = {mean_delta:.4f}  std = {std_delta:.4f}")
    print(f"[10c] Wilcoxon p = {wilcoxon_result['p_value']:.4f}  "
          f"{'★ 유의 (엣지 기여 확인)' if wilcoxon_result['significant'] else '비유의 (엣지 기여 불명확)'}")
    print(f"[10c] mean active_nodes = {mean_active:.1f}  "
          f"KPI⑥ {'[PASS]' if kpi6_pass else '[FAIL]'}")

    with open(PROCESSED / "robustness_binary_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[10c] robustness_binary.csv, robustness_binary_summary.json 저장 완료")
    return summary


if __name__ == "__main__":
    run()
    print("[10c] 완료 -> data/processed/robustness_binary_summary.json 확인")