# ============================================================
# Script : 07h_gat_h60.py
# Input  : data/processed/car_values.csv       (CAR_60 사용)
#          data/processed/all_edges_combined.json
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/meta_df.pkl
#          data/processed/returns_df.pkl
# Output : data/processed/gat_fixed_h60_result.json
#          data/processed/ablation_h60_result.json
#          data/processed/robustness_h60_summary.json
#
# Note   : TD-2026-05-POST-V2 STEP 1 (H1 Horizon 가설 검증)
#          CAR_20 -> CAR_60 전환: 공급망 반응 시차(~60일) 정렬
#          07f 동일 구조 (hard 엣지 95개, 4D 노드 피처, sigmoid attention)
#          엣지 기여 양수 회복 여부 확인 -> PATH_A 전환 조건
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
build_dataset       = _gf.build_dataset
build_model_and_run = _gf.build_model_and_run
hp_search           = _gf.hp_search
measure_entropy     = _gf.measure_entropy
TRAIN_END_DATE      = _gf.TRAIN_END_DATE
VAL_END_DATE        = _gf.VAL_END_DATE
BATCH_SIZE          = _gf.BATCH_SIZE

# h60 robustness K 범위 (CAR_60은 절대값이 커서 K 상향 필요)
K_LIST_H60 = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
SPLITS     = [(0.60, 0.20), (0.70, 0.15), (0.75, 0.125)]


# ─────────────────────────────────────────────────────────────
# H1: CAR_60 이진 레이블 생성
# ─────────────────────────────────────────────────────────────

def make_h60_labels(
    car_path: Path,
    target_ratio_min: float = 0.38,
    target_ratio_max: float = 0.62,
) -> pd.DataFrame:
    """CAR_60 기반 이진 레이블 (K 자동 탐색, 38~62% 균형)"""
    car = pd.read_csv(car_path, parse_dates=["date"])
    if "CAR_60" not in car.columns:
        raise ValueError("[07h] car_values.csv에 CAR_60 칼럼 없음")

    car60_abs = car["CAR_60"].abs()
    sigma_t   = car["sigma_t"]

    # CAR_60은 CAR_20보다 절대값이 크므로 K 범위 상향
    K_CANDIDATES = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    best_K = None
    best_score = float("inf")

    for k in K_CANDIDATES:
        label = (car60_abs > k * sigma_t)
        ratio = label.mean()
        score = abs(ratio - 0.50)
        tag = " [갱신]" if (target_ratio_min <= ratio <= target_ratio_max and score < best_score) else ""
        print(f"[07h] CAR_60 K={k:.1f} -> 강(1)={ratio:.1%}  score={score:.4f}{tag}")
        if target_ratio_min <= ratio <= target_ratio_max and score < best_score:
            best_K = k
            best_score = score

    if best_K is None:
        best_K = min(K_CANDIDATES, key=lambda k: abs((car60_abs > k * sigma_t).mean() - 0.50))
        print(f"[07h] 38~62% 범위 없음 -> K={best_K} (최근접 50%) 사용")

    labels = car.copy()
    labels["spillover_label"] = (car60_abs > best_K * sigma_t).astype(int)
    labels["car"] = labels["CAR_60"]

    dist = labels["spillover_label"].value_counts().sort_index()
    pos_ratio = labels["spillover_label"].mean()
    print(f"[07h] 최적 K={best_K}: 약(0)={dist.get(0,0)}건({1-pos_ratio:.1%}) "
          f"강(1)={dist.get(1,0)}건({pos_ratio:.1%})")

    out_cols = ["date", "event_type", "car", "sigma_t", "spillover_label"]
    out_cols = [c for c in out_cols if c in labels.columns]
    out = PROCESSED / "labels_binary_h60.csv"
    labels[out_cols].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[07h] labels_binary_h60.csv 저장 완료 ({len(labels)}건)")
    return labels, best_K


# ─────────────────────────────────────────────────────────────
# H60 Robustness: 4D 피처 + K×Split 21조합
# ─────────────────────────────────────────────────────────────

def build_h60_dataset_with_split(
    car_path: Path,
    feat_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    companies: pd.DataFrame,
    returns_df: pd.DataFrame,
    K: float,
    train_ratio: float,
    val_ratio: float,
) -> tuple:
    """robustness용: K별 h60 레이블 + 4D 피처 + 커스텀 split"""
    car = pd.read_csv(car_path, parse_dates=["date"])
    car60_abs = car["CAR_60"].abs()
    sigma_t   = car["sigma_t"]
    car["spillover_label"] = (car60_abs > K * sigma_t).astype(int)
    car["car"] = car["CAR_60"]

    MACRO_PRIORITY = ["gsm", "gsm_1", "gsm_2", "spi", "vix_chg",
                      "usd_krw_chg", "us10y_chg", "copper_ret", "short_ban"]
    macro_cols = [c for c in MACRO_PRIORITY if c in derived_df.columns]

    VOL_WINDOW = 20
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
        d = pd.Timestamp(row["date"])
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
            if returns_df is not None and vol_col in returns_df.columns:
                v = returns_df[vol_col].get(prev)
                if v is not None and not np.isnan(float(v)):
                    H[idx, 1] = float(v)
            if code in roll_std_cache and prev in roll_std_cache[code].index:
                H[idx, 2] = float(roll_std_cache[code].loc[prev])
            if tier != 0 and sdi_col in derived_df.columns and prev in derived_df.index:
                v = derived_df.loc[prev, sdi_col]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    H[idx, 3] = float(v)

        macro = np.zeros(len(macro_cols), dtype=np.float32)
        for mi, mc in enumerate(macro_cols):
            if mc in derived_df.columns and prev in derived_df.index:
                v = derived_df.loc[prev, mc]
                if not (v is None or (isinstance(v, float) and np.isnan(v))):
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


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    # ── 데이터 로드 ──────────────────────────────────────────
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    # ── 그래프 (07f와 동일: hard 엣지 95개) ──────────────────
    A, E, companies = build_graph(edge_data, meta_df, edge_filter="hard")

    # ── H1: CAR_60 레이블 생성 ────────────────────────────────
    print("\n[07h] === H1 Horizon 가설 검증: CAR_20 -> CAR_60 ===")
    car_path = PROCESSED / "car_values.csv"
    labels_h60, best_K_h60 = make_h60_labels(car_path)

    # ── labels_binary_h60.csv 기반 build_dataset ────────────
    H_all, mac_all, y_all, n_train, n_val = build_dataset(
        PROCESSED / "labels_binary_h60.csv",
        feat_df, derived_df, companies,
        returns_df=returns_df,
    )

    # ── HP 탐색 (30 epoch 빠른 스캔 -> Top 5 -> 100 epoch) ──
    print("\n[07h] HP 탐색 (h60 레이블)...")
    best_hp, best_r = hp_search(H_all, mac_all, y_all, A, E, n_train, n_val)

    gat_mcc = best_r["mcc"]
    gat_auc = best_r["auc"]
    gat_f1  = best_r["f1"]
    active  = best_r["active_nodes"]

    # Entropy 측정
    dummy_hp = {"hidden_dim": 32, "num_heads": 2, "dropout": 0.2,
                "entropy_reg_weight": 0.0, "lr": 0.001}
    r_base = build_model_and_run(
        H_all, mac_all, y_all, A, E, n_train, n_val,
        hp=dummy_hp, epochs=30, tag="BASE_H60"
    )
    entropy_before = measure_entropy(r_base["alpha_mean"])
    entropy_after  = measure_entropy(best_r["alpha_mean"])

    result_h60 = {
        "best_hp":        best_hp,
        "val_mcc":        gat_mcc,
        "val_auc":        gat_auc,
        "val_f1":         gat_f1,
        "active_nodes":   active,
        "entropy_before": round(entropy_before, 4),
        "entropy_after":  round(entropy_after,  4),
        "horizon":        "CAR_60",
        "best_K_label":   best_K_h60,
        "n_events":       len(y_all),
    }
    out_gat = PROCESSED / "gat_fixed_h60_result.json"
    with open(out_gat, "w", encoding="utf-8") as f:
        json.dump(result_h60, f, indent=2, ensure_ascii=False)
    print(f"\n[07h] GAT-h60: AUC={gat_auc}  F1={gat_f1}  MCC={gat_mcc}  Active={active}")
    print(f"[07h] gat_fixed_h60_result.json 저장 완료")

    # ── NoEdge Ablation ──────────────────────────────────────
    print("\n[07h] GAT-NoEdge (h60) 실행...")
    r_noedge = build_model_and_run(
        H_all, mac_all, y_all, A, E,
        n_train, n_val,
        hp=best_hp, epochs=100,
        use_edge=False, tag="NoEdge_H60",
    )
    noedge_mcc = r_noedge["mcc"]
    noedge_auc = r_noedge["auc"]
    noedge_f1  = r_noedge["f1"]

    delta_mcc = round(float(gat_mcc) - float(noedge_mcc), 4)
    delta_auc = round(float(gat_auc) - float(noedge_auc), 4)
    delta_f1  = round(float(gat_f1)  - float(noedge_f1),  4)
    contrib   = "positive" if delta_mcc > 0 else "negative"

    print(f"\n[07h] === Ablation 결과 (h60) ===")
    print(f"[07h] GAT-h60   : MCC={gat_mcc}  AUC={gat_auc}  F1={gat_f1}")
    print(f"[07h] GAT-NoEdge: MCC={noedge_mcc}  AUC={noedge_auc}  F1={noedge_f1}")
    print(f"[07h] Delta MCC={delta_mcc:+.4f}  Delta AUC={delta_auc:+.4f}  Delta F1={delta_f1:+.4f}")
    print(f"[07h] Edge contribution: {contrib}")

    ablation_h60 = {
        "val_mcc_fixed":    gat_mcc,
        "val_auc_fixed":    gat_auc,
        "val_f1_fixed":     gat_f1,
        "val_mcc_noedge":   noedge_mcc,
        "val_auc_noedge":   noedge_auc,
        "val_f1_noedge":    noedge_f1,
        "delta_mcc":        delta_mcc,
        "delta_auc":        delta_auc,
        "delta_f1":         delta_f1,
        "edge_contribution": contrib,
        "horizon":           "CAR_60",
    }
    out_abl = PROCESSED / "ablation_h60_result.json"
    with open(out_abl, "w", encoding="utf-8") as f:
        json.dump(ablation_h60, f, indent=2, ensure_ascii=False)
    print(f"[07h] ablation_h60_result.json 저장 완료")

    # ── H60 Robustness: K×Split 21조합 ──────────────────────
    print(f"\n[07h] === Robustness 검증 ({len(K_LIST_H60)}K x {len(SPLITS)}Split = "
          f"{len(K_LIST_H60)*len(SPLITS)}조합) ===")

    records = []
    for K in K_LIST_H60:
        pos_ratio = (pd.read_csv(car_path)["CAR_60"].abs() >
                     K * pd.read_csv(car_path)["sigma_t"]).mean()

        for tr_r, va_r in SPLITS:
            cfg_tag = f"K={K:.2f}_split=({tr_r:.2f},{va_r:.2f})"
            print(f"\n[07h] {cfg_tag}  양(1)={pos_ratio:.1%}")

            Hk, mk, yk, ntr, nva = build_h60_dataset_with_split(
                car_path, feat_df, derived_df, companies, returns_df,
                K, tr_r, va_r,
            )
            r_f = build_model_and_run(
                Hk, mk, yk, A, E, ntr, nva,
                hp=best_hp, epochs=100,
                use_edge=True,
                tag=f"fixed_{cfg_tag}",
            )
            r_n = build_model_and_run(
                Hk, mk, yk, A, E, ntr, nva,
                hp=best_hp, epochs=100,
                use_edge=False,
                tag=f"noedge_{cfg_tag}",
            )
            dm = round(float(r_f["mcc"]) - float(r_n["mcc"]), 4)
            sign = "+" if dm > 0 else ""
            check = "[+]" if dm > 0 else "[-]"
            print(f"[07h] Delta MCC={sign}{dm:.4f}  {check}")
            records.append({
                "config": cfg_tag, "K": K,
                "train_ratio": tr_r, "val_ratio": va_r,
                "pos_ratio": round(pos_ratio, 4),
                "mcc_fixed":  r_f["mcc"], "auc_fixed":  r_f["auc"],
                "mcc_noedge": r_n["mcc"], "auc_noedge": r_n["auc"],
                "delta_mcc":  dm,
                "positive":   dm > 0,
            })

    positive_cnt   = sum(r["positive"] for r in records)
    total_cnt      = len(records)
    positive_ratio = positive_cnt / total_cnt
    mean_delta     = float(np.mean([r["delta_mcc"] for r in records]))
    std_delta      = float(np.std([r["delta_mcc"]  for r in records]))

    print(f"\n[07h] === Robustness 요약 (h60) ===")
    print(f"[07h] positive_delta_ratio = {positive_ratio:.1%}  ({positive_cnt}/{total_cnt})")
    print(f"[07h] mean Delta MCC = {mean_delta:.4f}  std = {std_delta:.4f}")

    rob_summary = {
        "horizon":              "CAR_60",
        "positive_delta_ratio": round(positive_ratio, 4),
        "positive_count":       positive_cnt,
        "total_count":          total_cnt,
        "mean_delta_mcc":       round(mean_delta, 4),
        "std_delta_mcc":        round(std_delta,  4),
        "records":              records,
    }
    out_rob = PROCESSED / "robustness_h60_summary.json"
    with open(out_rob, "w", encoding="utf-8") as f:
        json.dump(rob_summary, f, indent=2, ensure_ascii=False)
    print(f"[07h] robustness_h60_summary.json 저장 완료")

    # ── 최종 판정 ────────────────────────────────────────────
    print(f"\n[07h] ========== H1 가설 검증 최종 판정 ==========")
    kpi_edge   = delta_mcc > 0
    kpi_robust = positive_ratio >= 0.50
    kpi_auc    = gat_auc >= 0.60
    kpi_mcc    = gat_mcc >= 0.10

    print(f"[07h] ① AUC >= 0.60    : {gat_auc:.4f}  {'[PASS]' if kpi_auc else '[FAIL]'}")
    print(f"[07h] ② MCC >= 0.10    : {gat_mcc:.4f}  {'[PASS]' if kpi_mcc else '[FAIL]'}")
    print(f"[07h] ③ Delta MCC > 0  : {delta_mcc:+.4f}  {'[PASS]' if kpi_edge else '[FAIL]'}")
    print(f"[07h] ④ Robustness>=50%: {positive_ratio:.1%}  {'[PASS]' if kpi_robust else '[FAIL]'}")

    if kpi_edge and kpi_robust and kpi_auc and kpi_mcc:
        verdict = "PATH_A (전환 가능)"
    elif kpi_edge and kpi_robust:
        verdict = "PATH_B+ (엣지 기여 회복, AUC/MCC 미충족)"
    else:
        verdict = "PATH_B (엣지 기여 미회복 — 신호 정보량 한계 실증)"

    print(f"[07h] 최종 판정: {verdict}")
    return {**result_h60, **ablation_h60, "robustness": rob_summary, "verdict": verdict}


if __name__ == "__main__":
    run()
    print("[07h] 완료 -> data/processed/ h60 결과 파일 확인")