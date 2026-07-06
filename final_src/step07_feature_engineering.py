# ============================================================
# Step 07 : 피처 엔지니어링 (이중 앵커, 선형 모델용)
# Origin  : src/07i_feature_engineering_linear.py
# Input   : data/processed/labels_binary_h60_dual.csv  (06 산출)
#           data/processed/features_after_vif.pkl
#           data/processed/derived_indices.csv
#           data/processed/returns_df.pkl
#           data/processed/all_edges_combined.json
# Output  : data/processed/features_linear_flat.pkl
#
# 피처 구성 (21D):
#   anchor  3D : anchor_ret, anchor_vol, anchor_vol_std
#   graph   4D : graph_direct_ret_wmean, graph_direct_vol_mean,
#                graph_direct_sdi_mean, graph_2hop_ret_mean
#   macro  14D : mac_{gsm, spi, cloud_big4_ret, k_hbm_ret,
#                spread_ai_polarization, spread_nvda_disconnect,
#                dram, nand, usd_krw, vix, copper, short_ban, aig_nvda, aig_tsm}
#
# Note    : expanding window z-score (미래 참조 차단)
#           t-1 피처 사용 (data leakage 차단)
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
    "cloud_big4_ret",
    "k_hbm_ret",
    "spread_ai_polarization",
    "spread_nvda_disconnect",
]
MACRO_FROM_RETURNS = [
    "dram", "nand", "usd_krw", "vix", "copper", "short_ban",
    "aig_nvda",
    "aig_tsm",
]

MA_WINDOW  = 5
VOL_WINDOW = 20

ANCHOR_RET_COL = {"samsung": "samsung",    "hynix": "hynix"}
ANCHOR_VOL_COL = {"samsung": "vol_005930", "hynix": "vol_000660"}


def _expanding_zscore(series: pd.Series) -> pd.Series:
    """5일 이동평균 후 expanding window z-score."""
    s   = series.fillna(0).rolling(MA_WINDOW, min_periods=1).mean()
    mu  = s.expanding(min_periods=30).mean()
    sig = s.expanding(min_periods=30).std()
    return (s - mu).div(sig + 1e-8).fillna(0)


def _safe(df, idx, col=None, default: float = 0.0) -> float:
    try:
        v = df.loc[idx, col] if col is not None else df.loc[idx]
        if isinstance(v, (pd.Series, pd.DataFrame)):
            v = v.iloc[0]
        f = float(v)
        return default if (f != f) else f
    except (KeyError, TypeError, ValueError):
        return default


def _build_upstream(edge_data: dict) -> tuple[list, list]:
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
    if name == "samsung":
        return "samsung", "vol_005930", "sdi_005930"
    code = name[3:]
    return name, f"vol_{code}", f"sdi_{code}"


def run() -> pd.DataFrame:
    print("[07] === Feature Engineering (Linear, Dual Anchor) 시작 ===")

    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv", index_col=0, parse_dates=True)
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    dual_label_path = PROCESSED / "labels_binary_h60_dual.csv"
    if not dual_label_path.exists():
        raise FileNotFoundError("[07] labels_binary_h60_dual.csv 없음 — step06 먼저 실행")
    labels = pd.read_csv(dual_label_path)
    labels["date"] = pd.to_datetime(labels["date"])

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    print(f"[07] 원본 이벤트(이중 앵커): {len(labels)}개  "
          f"(Samsung: {int((labels['anchor']=='samsung').sum())}  "
          f"Hynix: {int((labels['anchor']=='hynix').sum())})")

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
    print(f"[07] Macro 피처: {len(all_mac_cols)}D → {all_mac_cols}")

    direct_up, twohop_up = _build_upstream(edge_data)
    print(f"[07] 직접 업스트림 (→Samsung): {len(direct_up)}개 | 2-hop: {len(twohop_up)}개")

    anchor_roll_std: dict[str, pd.Series] = {}
    for anchor_name, ret_col in ANCHOR_RET_COL.items():
        if ret_col in returns_df.columns:
            anchor_roll_std[anchor_name] = (
                returns_df[ret_col].rolling(VOL_WINDOW).std().fillna(0)
            )
        else:
            anchor_roll_std[anchor_name] = pd.Series(0.0, index=returns_df.index)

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

        ret_col = ANCHOR_RET_COL[anchor]
        vol_col = ANCHOR_VOL_COL[anchor]
        rec["anchor_ret"]     = _safe(returns_df, prev, ret_col)
        rec["anchor_vol"]     = _safe(returns_df, prev, vol_col)
        rec["anchor_vol_std"] = _safe(anchor_roll_std[anchor], prev)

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

        for col in all_mac_cols:
            rec[f"mac_{col}"] = _safe(mac_series[col], prev)

        records.append(rec)

    df = pd.DataFrame(records).set_index("date")
    df.index = pd.DatetimeIndex(df.index)
    df = df.sort_index()

    if skipped:
        print(f"[07] [INFO] 날짜 미매칭으로 {skipped}개 이벤트 스킵")

    feat_cols  = [c for c in df.columns if c != "y"]
    anc_cols   = [c for c in feat_cols if c.startswith("anchor_")]
    graph_cols = [c for c in feat_cols if c.startswith("graph_")]
    mac_cols   = [c for c in feat_cols if c.startswith("mac_")]

    print(f"\n[07] ── 피처 구성 ({len(feat_cols)}D) ──")
    print(f"[07]   Anchor ({len(anc_cols)}D): {anc_cols}")
    print(f"[07]   Graph  ({len(graph_cols)}D): {graph_cols}")
    print(f"[07]   Macro  ({len(mac_cols)}D): {mac_cols}")
    print(f"[07] 총 이벤트: {len(df)}개  양성비={df['y'].mean():.1%}")

    nan_cnt = df[feat_cols].isna().sum().sum()
    if nan_cnt:
        print(f"[07] [WARN] NaN {nan_cnt}개 → 0 대체")
        df[feat_cols] = df[feat_cols].fillna(0.0)

    out = PROCESSED / "features_linear_flat.pkl"
    df.to_pickle(out)
    print(f"\n[07] → {out} 저장 완료")
    return df


if __name__ == "__main__":
    run()
    print("[07] 완료 → data/processed/features_linear_flat.pkl")