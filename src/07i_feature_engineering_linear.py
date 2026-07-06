# ============================================================
# Script : 07i_feature_engineering_linear.py
# Input  : data/processed/labels_binary_h60_dual.csv  (06f 산출, 이중 앵커)
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/returns_df.pkl               (hynix 컬럼 포함)
#          data/processed/all_edges_combined.json
# Output : data/processed/features_linear_flat.pkl
#
# Note   : CITRAS-PIVOT-EXECUTION-PLAN Step 10 (Option B: 이중 앵커)
#          앵커 중립(Anchor-Neutral) 피처 구성 (15D 총계):
#            anchor   3D : anchor_ret, anchor_vol, anchor_vol_std
#                          (Samsung 이벤트 → samsung 수익률/거래량
#                           Hynix 이벤트  → hynix 수익률/거래량)
#            graph    4D : graph_direct_ret_wmean, graph_direct_vol_mean,
#                          graph_direct_sdi_mean, graph_2hop_ret_mean
#            macro    8D : mac_{gsm,spi,dram,nand,usd_krw,vix,copper,short_ban}
#          Peer proxy: sox/kospi_semi 완전 제거 (dram/nand는 제거 대상 아님)
#          Macro Z-score: expanding window (미래 참조 차단)
#          이벤트 날짜별 t-1 피처 사용 (data leakage 차단)
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

MACRO_FROM_DERIVED = [
    "gsm", "spi",
    # AI 밸류체인 파생 지표 (05_derived_index.py build_ai_momentum 산출)
    "cloud_big4_ret",         # MSFT/GOOGL/AMZN/META 수익률 평균 — CAPEX 선행 수요
    "k_hbm_ret",              # 국내 HBM 밸류체인 수익률 평균
    "spread_ai_polarization", # k_hbm_ret - kospi_semi_return (HBM vs 레거시 양극화)
    "spread_nvda_disconnect",  # nvda_ret - dram_ret (HBM 프리미엄 vs 범용 DRAM)
]
MACRO_FROM_RETURNS = [
    "dram", "nand", "usd_krw", "vix", "copper", "short_ban",
    "aig_nvda",  # NVDA log return (shift 완료 — 시차 리키지 없음)
    "aig_tsm",   # TSM log return
]

MA_WINDOW  = 5    # Macro 평활화 창
VOL_WINDOW = 20   # 변동성 롤링 창

ANCHOR_RET_COL = {"samsung": "samsung",  "hynix": "hynix"}
ANCHOR_VOL_COL = {"samsung": "vol_005930", "hynix": "vol_000660"}


# ─────────────────────────────────────────────────────────────
# 유틸리티
# ─────────────────────────────────────────────────────────────

def _expanding_zscore(series: pd.Series) -> pd.Series:
    """5일 이동평균 후 expanding window z-score (미래 참조 차단)."""
    s   = series.fillna(0).rolling(MA_WINDOW, min_periods=1).mean()
    mu  = s.expanding(min_periods=30).mean()
    sig = s.expanding(min_periods=30).std()
    return (s - mu).div(sig + 1e-8).fillna(0)


def _safe(df, idx, col=None, default: float = 0.0) -> float:
    """DataFrame 또는 Series에서 안전하게 스칼라 추출."""
    try:
        v = df.loc[idx, col] if col is not None else df.loc[idx]
        if isinstance(v, (pd.Series, pd.DataFrame)):
            v = v.iloc[0]
        f = float(v)
        return default if (f != f) else f
    except (KeyError, TypeError, ValueError):
        return default


# ─────────────────────────────────────────────────────────────
# 그래프 구조: Hard 엣지에서 업스트림 노드 추출
# ─────────────────────────────────────────────────────────────

def _build_upstream(edge_data: dict) -> tuple[list, list]:
    """
    hard 엣지 기준:
      direct: Samsung 직접 업스트림 Tier1 [(node_name, weight)]
      twohop: 직접 업스트림 노드들의 상위 Tier2 [(node_name, weight)]
    """
    hard = [e for e in edge_data.get("edges", []) if e.get("edge_type") == "hard"]

    direct = [
        (e["source"], float(e.get("weight", 1.0)))
        for e in hard if e["target"] == "samsung"
    ]
    direct_names = {src for src, _ in direct}

    twohop = [
        (e["source"], float(e.get("weight", 1.0)))
        for e in hard
        if e["target"] in direct_names and e["source"] != "samsung"
    ]
    return direct, twohop


def _node_cols(name: str) -> tuple[str, str, str]:
    """
    노드명 → (ret_col_in_feat_df, vol_col_in_returns_df, sdi_col_in_derived_df)
    """
    if name == "samsung":
        return "samsung", "vol_005930", "sdi_005930"
    code = name[3:]
    return name, f"vol_{code}", f"sdi_{code}"


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> pd.DataFrame:
    print("[07i] === Feature Engineering (Linear, Dual Anchor) 시작 ===")

    # ── 데이터 로드 ───────────────────────────────────────────
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    # 이중 앵커 레이블 로드 (06f 산출)
    dual_label_path = PROCESSED / "labels_binary_h60_dual.csv"
    if not dual_label_path.exists():
        raise FileNotFoundError(
            "[07i] labels_binary_h60_dual.csv 없음 — 먼저 06f_dual_anchor_labels.py 실행"
        )
    labels = pd.read_csv(dual_label_path)
    labels["date"] = pd.to_datetime(labels["date"])

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    print(f"[07i] 원본 이벤트(이중 앵커): {len(labels)}개")
    sam_n = int((labels["anchor"] == "samsung").sum())
    hyn_n = int((labels["anchor"] == "hynix").sum())
    print(f"[07i]   Samsung: {sam_n}개  |  Hynix: {hyn_n}개")

    # ── Macro 전처리 (expanding z-score — 전체 시계열 기반, 누수 없음) ──
    mac_series: dict[str, pd.Series] = {}
    for col in MACRO_FROM_DERIVED:
        if col in derived_df.columns:
            mac_series[col] = _expanding_zscore(derived_df[col])
    for col in MACRO_FROM_RETURNS:
        if col in returns_df.columns:
            mac_series[col] = _expanding_zscore(returns_df[col])

    all_mac_cols = (
        [c for c in MACRO_FROM_DERIVED if c in mac_series] +
        [c for c in MACRO_FROM_RETURNS  if c in mac_series]
    )
    print(f"[07i] Macro 피처: {len(all_mac_cols)}D → {all_mac_cols}")
    print(f"[07i] [확인] sox/kospi_semi 제거됨: "
          f"{'sox' not in all_mac_cols and 'kospi_semi' not in all_mac_cols}")

    # ── 그래프 업스트림 노드 추출 ─────────────────────────────
    direct_up, twohop_up = _build_upstream(edge_data)
    print(f"[07i] 직접 업스트림 (→Samsung): {len(direct_up)}개 노드")
    print(f"[07i] 2-hop 업스트림:            {len(twohop_up)}개 노드")

    # ── 앵커별 rolling std 사전 계산 ─────────────────────────
    anchor_roll_std: dict[str, pd.Series] = {}
    for anchor_name, ret_col in ANCHOR_RET_COL.items():
        if ret_col in returns_df.columns:
            anchor_roll_std[anchor_name] = (
                returns_df[ret_col].rolling(VOL_WINDOW).std().fillna(0)
            )
        else:
            anchor_roll_std[anchor_name] = pd.Series(0.0, index=returns_df.index)

    # ── 이벤트별 피처 추출 (t-1 피처 사용) ───────────────────
    records: list[dict] = []
    skipped = 0

    for _, row in labels.iterrows():
        d      = row["date"]
        anchor = row["anchor"]

        if d not in feat_df.index:
            skipped += 1
            continue
        pos = feat_df.index.get_loc(d)
        if pos == 0:
            skipped += 1
            continue
        prev = feat_df.index[pos - 1]  # t-1

        rec: dict = {"date": d, "y": int(row["spillover_label"])}

        # ── 앵커 노드 피처 (3D) — 앵커별 해당 종목 조회 ────────
        ret_col = ANCHOR_RET_COL[anchor]
        vol_col = ANCHOR_VOL_COL[anchor]

        rec["anchor_ret"]     = _safe(returns_df, prev, ret_col)
        rec["anchor_vol"]     = _safe(returns_df, prev, vol_col)
        rec["anchor_vol_std"] = _safe(anchor_roll_std[anchor], prev)

        # ── Graph 피처 (4D) ────────────────────────────────────
        # 공급망 그래프는 Samsung 기준이지만 Samsung/Hynix 공유 공급사가 대부분
        d_rets, d_vols, d_sdis, d_ws = [], [], [], []
        for node, w in direct_up:
            r_col, v_col, s_col = _node_cols(node)
            d_rets.append(_safe(feat_df,    prev, r_col))
            d_vols.append(_safe(returns_df, prev, v_col))
            d_sdis.append(_safe(derived_df, prev, s_col))
            d_ws.append(w)

        if d_rets:
            ws = np.array(d_ws, dtype=float)
            ws /= (ws.sum() + 1e-10)
            rec["graph_direct_ret_wmean"] = float(np.dot(ws, d_rets))
            rec["graph_direct_vol_mean"]  = float(np.mean(d_vols))
            rec["graph_direct_sdi_mean"]  = float(np.mean(d_sdis))
        else:
            rec["graph_direct_ret_wmean"] = 0.0
            rec["graph_direct_vol_mean"]  = 0.0
            rec["graph_direct_sdi_mean"]  = 0.0

        h2 = [_safe(feat_df, prev, _node_cols(n)[0]) for n, _ in twohop_up]
        rec["graph_2hop_ret_mean"] = float(np.mean(h2)) if h2 else 0.0

        # ── Macro 피처 (8D) ────────────────────────────────────
        for col in all_mac_cols:
            rec[f"mac_{col}"] = _safe(mac_series[col], prev)

        records.append(rec)

    df = pd.DataFrame(records).set_index("date")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    if skipped:
        print(f"[07i] [INFO] 날짜 미매칭으로 {skipped}개 이벤트 스킵")

    feat_cols  = [c for c in df.columns if c != "y"]
    anc_cols   = [c for c in feat_cols if c.startswith("anchor_")]
    graph_cols = [c for c in feat_cols if c.startswith("graph_")]
    mac_cols   = [c for c in feat_cols if c.startswith("mac_")]

    print(f"\n[07i] ── 피처 구성 ({len(feat_cols)}D 총계) ──")
    print(f"[07i]   Anchor ({len(anc_cols)}D): {anc_cols}")
    print(f"[07i]   Graph  ({len(graph_cols)}D): {graph_cols}")
    print(f"[07i]   Macro  ({len(mac_cols)}D): {mac_cols}")
    print(f"[07i] 총 이벤트: {len(df)}개  양성비={df['y'].mean():.1%}")

    # 앵커별 이벤트 수 확인
    for anc in ["samsung", "hynix"]:
        n_anc = int((labels["anchor"] == anc).sum())
        print(f"[07i]   {anc}: {n_anc}개")

    # NaN 잔존 확인 및 제거
    nan_cnt = df[feat_cols].isna().sum().sum()
    if nan_cnt:
        print(f"[07i] [WARN] NaN {nan_cnt}개 → 0 대체")
        df[feat_cols] = df[feat_cols].fillna(0.0)

    out = PROCESSED / "features_linear_flat.pkl"
    df.to_pickle(out)
    print(f"\n[07i] → {out} 저장 완료")
    return df


if __name__ == "__main__":
    run()
    print("[07i] 완료 → data/processed/features_linear_flat.pkl")