# ============================================================
# Script : 23_gat_with_macro_context.py
# Input  : data/processed/labels_binary_h60.csv   (07h 산출, CAR_60)
#          data/processed/all_edges_combined.json
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/returns_df.pkl
#          data/processed/meta_df.pkl
# Output : data/processed/gat_macro_result.json
#          data/processed/macro_ablation_summary.json
#
# Note   : TD-2026-05-POST-V2 STEP 3 (H3 거시 신호 통합)
#          h60 레이블 + 확장 Macro Context (10 features)
#          Option A: 거시 피처를 글로벌 컨텍스트 벡터에 broadcast
#          현재 모델: gsm + spi (2D) → 10D (+ sox/kospi_semi/dram/nand/vix/usd_krw/copper/short_ban)
#          목표: AUC >= 0.60 AND Delta MCC > 0 (PATH_A 전환)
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
hp_search           = _gf.hp_search
measure_entropy     = _gf.measure_entropy
TRAIN_END_DATE      = _gf.TRAIN_END_DATE
VAL_END_DATE        = _gf.VAL_END_DATE
TEST_END_DATE       = _gf.TEST_END_DATE     # TASK 01: 테스트셋 상한
ATTN_TEMP_DEFAULT   = _gf.ATTN_TEMP_DEFAULT  # TASK 06

# returns_df의 거시 피처 칼럼 (이미 수익률/변화율로 계산된 값)
# Phase 1.2: sox, kospi_semi 제거 — 삼성전자 주가와 직접 상관(Peer Proxy 오염) 차단
MACRO_FROM_RETURNS = ["dram", "nand", "usd_krw", "vix", "copper", "short_ban"]
# derived_df의 거시 피처
MACRO_FROM_DERIVED = ["gsm", "spi"]
MA_WINDOW = 5   # 5일 이동평균 평활화


def build_dataset_with_macro(
    label_path: Path,
    feat_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    companies: pd.DataFrame,
    returns_df: pd.DataFrame,
    train_end: str | None = None,
    val_end:   str | None = None,
) -> tuple:
    """
    노드 피처 4D + 확장 Macro Context 10D
    Macro = gsm + spi + sox + kospi_semi + dram + nand + vix + usd_krw + copper + short_ban
    각 거시 피처: 5일 이동평균 + z-score 정규화

    Parameters
    ----------
    train_end, val_end : str | None
        TASK 02 Walk-forward fold별 날짜 오버라이드.
        None이면 전역 TRAIN_END_DATE / VAL_END_DATE 사용.
    """
    # TASK 01/02: fold별 날짜 파라미터 우선 적용
    _train_end = pd.Timestamp(train_end) if train_end else TRAIN_END_DATE
    _val_end   = pd.Timestamp(val_end)   if val_end   else VAL_END_DATE
    labels = pd.read_csv(label_path)
    labels["date"] = pd.to_datetime(labels["date"])

    # 거시 피처 실시간 정규화: expanding window (Phase 1.1 — 미래 참조 차단)
    # 전체 구간 mu/sig를 사용하면 훈련 데이터에 미래 통계가 포함되는 look-ahead bias 발생
    def preprocess_macro(series: pd.Series) -> pd.Series:
        s = series.fillna(0)
        s_ma = s.rolling(MA_WINDOW, min_periods=1).mean()
        mu  = s_ma.expanding(min_periods=30).mean()
        sig = s_ma.expanding(min_periods=30).std()
        normalized = (s_ma - mu) / (sig + 1e-8)
        return normalized.fillna(0)  # 초기 30일 미만 구간은 0으로 대체

    # derived_df 거시 피처
    derived_macro: dict[str, pd.Series] = {}
    for col in MACRO_FROM_DERIVED:
        if col in derived_df.columns:
            derived_macro[col] = preprocess_macro(derived_df[col])

    # returns_df 거시 피처
    returns_macro: dict[str, pd.Series] = {}
    for col in MACRO_FROM_RETURNS:
        if col in returns_df.columns:
            returns_macro[col] = preprocess_macro(returns_df[col])

    # 전체 거시 피처 목록 (순서 고정)
    all_macro_cols = (
        [c for c in MACRO_FROM_DERIVED if c in derived_macro] +
        [c for c in MACRO_FROM_RETURNS  if c in returns_macro]
    )
    mac_dim = len(all_macro_cols)
    print(f"[23] Macro 피처: {mac_dim}D  -> {all_macro_cols}")

    # 4D 노드 피처용 사전 계산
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
    H_list, mac_list, y_list, dates = [], [], [], []

    for _, row in labels.iterrows():
        d = row["date"]
        if d not in feat_df.index:
            continue
        pos = feat_df.index.get_loc(d)
        if pos == 0:
            continue
        prev = feat_df.index[pos - 1]

        # 4D 노드 피처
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

        # 10D 거시 피처
        macro = np.zeros(mac_dim, dtype=np.float32)
        for mi, col in enumerate(all_macro_cols):
            if col in derived_macro and prev in derived_macro[col].index:
                v = derived_macro[col].loc[prev]
                if not (np.isnan(v) if isinstance(v, float) else False):
                    macro[mi] = float(v)
            elif col in returns_macro and prev in returns_macro[col].index:
                v = returns_macro[col].loc[prev]
                if not (np.isnan(v) if isinstance(v, float) else False):
                    macro[mi] = float(v)

        H_list.append(H)
        mac_list.append(macro)
        y_list.append(int(row["spillover_label"]))
        dates.append(d)

    H_all   = np.stack(H_list)
    mac_all = np.stack(mac_list)
    y_all   = np.array(y_list)
    edates  = pd.Series(dates)

    # ── Phase 4.2: 경계 Purging (CAR_60 레이블 윈도우 겹침 방지) ──────────
    # Train/Val 경계와 Val/Test 경계 근방 ±45 캘린더일 이벤트 제외
    # 이유: CAR_60(≈60거래일) 레이블이 경계를 넘어 미래 수익률을 포함할 수 있음
    PURGE_DAYS = 45
    purge_td   = pd.Timedelta(days=PURGE_DAYS)
    near_tv = (edates >= (_train_end - purge_td)) & (edates <= (_train_end + purge_td))
    near_vt = (edates >= (_val_end   - purge_td)) & (edates <= (_val_end   + purge_td))
    purge_mask = near_tv | near_vt
    n_purged   = int(purge_mask.sum())
    if n_purged > 0:
        keep    = ~purge_mask
        H_all   = H_all[keep.values]
        mac_all = mac_all[keep.values]
        y_all   = y_all[keep.values]
        edates  = edates[keep.values].reset_index(drop=True)
        print(f"[23] 경계 Purging: {n_purged}개 이벤트 제외 (Train/Val + Val/Test 경계 ±{PURGE_DAYS}일)")

    # TASK 01/02: fold 날짜 파라미터 (_train_end / _val_end) 사용
    n_train = int((edates < _train_end).sum())
    n_val   = int(((edates >= _train_end) & (edates < _val_end)).sum())
    n_test  = int((edates >= _val_end).sum())
    if n_train < 10 or n_val < 5:
        n = len(y_all)
        n_train = int(n * 0.70)
        n_val   = int(n * 0.15)
        n_test  = n - n_train - n_val

    pos_ratio = y_all.mean()
    print(f"[23] 이벤트: {len(y_all)}  Train={n_train}  Val={n_val}  Test={n_test}")
    print(f"[23] 레이블: 약(0)={int((y_all==0).sum())}  강(1)={int((y_all==1).sum())}"
          f"  양성비={pos_ratio:.1%}")
    print(f"[23] Macro 비율(0 아닌 값): "
          f"{[(mac_all[:, i] != 0).mean() for i in range(mac_dim)]}")
    return H_all, mac_all, y_all, n_train, n_val, n_test


def run():
    # ── 데이터 로드 ──────────────────────────────────────────
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    # 07h와 동일 그래프 (hard 엣지 95개)
    A, E, companies = build_graph(edge_data, meta_df, edge_filter="hard")

    # h60 레이블 확인
    h60_path = PROCESSED / "labels_binary_h60.csv"
    if not h60_path.exists():
        raise FileNotFoundError("[23] labels_binary_h60.csv 없음 -- 먼저 07h 실행")

    # ── Macro Context 확장 데이터셋 구성 ──────────────────────
    print("\n[23] === H3 거시 신호 통합 실험 (h60 레이블 + 10D Macro) ===")
    H_all, mac_all, y_all, n_train, n_val, n_test = build_dataset_with_macro(
        h60_path, feat_df, derived_df, companies, returns_df,
    )

    # ── HP 탐색 (Val 기준 — Test셋은 여기서 사용 안 함) ─────────
    print("\n[23] HP 탐색 (Macro 확장)...")
    best_hp, best_r = hp_search(H_all, mac_all, y_all, A, E, n_train, n_val)

    gat_mcc = best_r["mcc"]
    gat_auc = best_r["auc"]
    gat_f1  = best_r["f1"]
    active  = best_r["active_nodes"]

    result_macro = {
        "best_hp":      best_hp,
        "val_mcc":      gat_mcc,
        "val_auc":      gat_auc,
        "val_f1":       gat_f1,
        "active_nodes": active,
        "horizon":      "CAR_60",
        "macro_dim":    mac_all.shape[1],
        "macro_cols":   MACRO_FROM_DERIVED + [c for c in MACRO_FROM_RETURNS
                         if c in returns_df.columns],
        "n_events":     len(y_all),
        "n_train":      n_train,
        "n_val":        n_val,
        "n_test":       n_test,
    }
    out_mac = PROCESSED / "gat_macro_result.json"
    with open(out_mac, "w", encoding="utf-8") as f:
        json.dump(result_macro, f, indent=2, ensure_ascii=False)
    print(f"\n[23] GAT-Macro(h60): AUC={gat_auc}  F1={gat_f1}  MCC={gat_mcc}  Active={active}")
    print(f"[23] gat_macro_result.json 저장 완료")

    # ── NoEdge Ablation ──────────────────────────────────────
    print("\n[23] GAT-NoEdge-Macro 실행...")
    r_noedge = build_model_and_run(
        H_all, mac_all, y_all, A, E,
        n_train, n_val,
        hp=best_hp, epochs=100,
        use_edge=False, tag="NoEdge_Macro",
    )
    delta_mcc = round(float(gat_mcc) - float(r_noedge["mcc"]), 4)
    delta_auc = round(float(gat_auc) - float(r_noedge["auc"]), 4)
    contrib   = "positive" if delta_mcc > 0 else "negative"

    print(f"\n[23] === Ablation 결과 (Macro h60) ===")
    print(f"[23] GAT-Macro  : MCC={gat_mcc}  AUC={gat_auc}")
    print(f"[23] GAT-NoEdge : MCC={r_noedge['mcc']}  AUC={r_noedge['auc']}")
    print(f"[23] Delta MCC={delta_mcc:+.4f}  Edge contribution: {contrib}")

    ablation = {
        "val_mcc_macro":    gat_mcc,   "val_auc_macro":    gat_auc,
        "val_mcc_noedge":   r_noedge["mcc"], "val_auc_noedge": r_noedge["auc"],
        "delta_mcc":        delta_mcc,
        "delta_auc":        delta_auc,
        "edge_contribution": contrib,
        "horizon":           "CAR_60",
        "macro_dim":         mac_all.shape[1],
    }
    out_abl = PROCESSED / "macro_ablation_summary.json"
    with open(out_abl, "w", encoding="utf-8") as f:
        json.dump(ablation, f, indent=2, ensure_ascii=False)
    print(f"[23] macro_ablation_summary.json 저장 완료")

    # ── Peer proxy 민감도 (Sox + Kospi_semi 제외 vs 포함) ────
    print("\n[23] Peer proxy 민감도 분석 (sox/kospi_semi 제외)...")
    # sox, kospi_semi를 제외한 macro (peer proxy 오염 여부 검증)
    returns_no_peer = returns_df.drop(
        columns=[c for c in ["sox", "kospi_semi"] if c in returns_df.columns]
    )
    H_np, mac_np, y_np, ntr_np, nva_np, _ = build_dataset_with_macro(
        h60_path, feat_df, derived_df, companies, returns_no_peer,
    )
    r_np = build_model_and_run(
        H_np, mac_np, y_np, A, E, ntr_np, nva_np,
        hp=best_hp, epochs=100, use_edge=True, tag="NoPeer",
    )
    delta_peer_auc = round(abs(float(gat_auc) - float(r_np["auc"])), 4)
    peer_ok = delta_peer_auc < 0.03
    print(f"[23] Peer proxy 민감도: |Delta AUC|={delta_peer_auc:.4f}  "
          f"{'[OK] 공급망 신호 원천' if peer_ok else '[WARN] peer 오염 가능성'}")

    # ── 최종 KPI 판정 ─────────────────────────────────────────
    kpi_auc    = gat_auc >= 0.60
    kpi_mcc    = gat_mcc >= 0.10
    kpi_edge   = delta_mcc > 0
    kpi_peer   = delta_peer_auc < 0.03

    print(f"\n[23] ========== H3 가설 최종 판정 ==========")
    print(f"[23] ① AUC >= 0.60    : {gat_auc:.4f}  {'[PASS]' if kpi_auc else '[FAIL]'}")
    print(f"[23] ② MCC >= 0.10    : {gat_mcc:.4f}  {'[PASS]' if kpi_mcc else '[FAIL]'}")
    print(f"[23] ③ Delta MCC > 0  : {delta_mcc:+.4f}  {'[PASS]' if kpi_edge else '[FAIL]'}")
    print(f"[23] ④ Peer |dAUC|<0.03: {delta_peer_auc:.4f}  {'[PASS]' if kpi_peer else '[FAIL]'}")

    if kpi_auc and kpi_mcc and kpi_edge:
        verdict = "PATH_A (전환 가능 -- AUC/MCC/Edge 모두 충족)"
    elif kpi_mcc and kpi_edge:
        verdict = "PATH_B+ (엣지+MCC 충족, AUC 미달)"
    else:
        verdict = "PATH_B (신호 정보량 한계 실증)"
    print(f"[23] 최종 판정: {verdict}")

    result_macro.update({
        "ablation":       ablation,
        "peer_delta_auc": delta_peer_auc,
        "peer_proxy_ok":  peer_ok,
        "verdict":        verdict,
    })

    # ── TASK 01: 홀드아웃 테스트셋 최종 1회 평가 (봉인 해제) ────
    print(f"\n[23] === TASK01 Test셋 최종 평가 (1회 한정 — 2024~2025) ===")
    best_r_test = build_model_and_run(
        H_all, mac_all, y_all, A, E, n_train, n_val,
        hp=best_hp, epochs=100, use_edge=True,
        tag="FINAL_TEST", eval_test=True,
    )

    # ── TASK 04: 부트스트랩 신뢰구간 계산 ───────────────────────
    test_ci: dict = {}
    if "test_y_true" in best_r_test and "test_y_prob" in best_r_test:
        import importlib.util as _ilu
        _s = _ilu.spec_from_file_location("utils_stats", SRC / "utils_stats.py")
        _u = _ilu.module_from_spec(_s); _s.loader.exec_module(_u)
        import numpy as np
        test_ci = _u.bootstrap_ci(
            np.array(best_r_test["test_y_true"]),
            np.array(best_r_test["test_y_prob"]),
        )
        print(f"[23] Test AUC = {_u.format_ci(test_ci['auc_mean'], test_ci['auc_lo'], test_ci['auc_hi'])}")
        print(f"[23] Test MCC = {_u.format_ci(test_ci['mcc_mean'], test_ci['mcc_lo'], test_ci['mcc_hi'])}")

    result_macro.update({
        "test_auc":    best_r_test.get("test_auc"),
        "test_mcc":    best_r_test.get("test_mcc"),
        "test_f1":     best_r_test.get("test_f1"),
        "test_n":      best_r_test.get("test_n"),
        "test_auc_ci": [test_ci.get("auc_lo"), test_ci.get("auc_hi")],
        "test_mcc_ci": [test_ci.get("mcc_lo"), test_ci.get("mcc_hi")],
    })
    with open(out_mac, "w", encoding="utf-8") as f:
        json.dump(result_macro, f, indent=2, ensure_ascii=False)
    print(f"[23] gat_macro_result.json (Test 포함) 저장 완료")
    return result_macro


if __name__ == "__main__":
    run()
    print("[23] 완료 -> data/processed/gat_macro_result.json 확인")