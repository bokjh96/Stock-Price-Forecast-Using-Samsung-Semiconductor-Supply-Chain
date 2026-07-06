# ============================================================
# Script : 09_robustness_check.py
# Input  : data/processed/features_after_vif.pkl
#          data/processed/car_values.csv
#          data/processed/returns_df.pkl
#          data/processed/meta_df.pkl
#          data/processed/granger_edge_weights.json
#          data/processed/k_selection_result.json  (참조용)
# Output : data/processed/robustness_check.csv
#          data/processed/robustness_verdict.json
#
# PATCH v4 변경사항:
#   - GAT / GAT-NoEdge를 모든 민감도 분석에 추가 (4모델 비교)
#   - edge_contribution_f1 / edge_contribution_auc 계산
#   - 자동 판정 로직: robustness_verdict.json 저장
#   - 경량 GAT (hidden=16, epochs=30) 사용 — robustness용 빠른 proxy
# ============================================================

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

K_CANDIDATES: list[float] = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
LOOKBACK = 20

SPLIT_SCENARIOS: list[tuple[float, float, float]] = [
    (0.60, 0.20, 0.20),
    (0.70, 0.15, 0.15),
    (0.75, 0.125, 0.125),
]

PEER_PROXY_COLS: list[str] = ["dram", "nand"]

# 경량 GAT 설정 (robustness용 — 속도 우선)
ROBUSTNESS_GAT_CONFIG = {
    'hidden_dim': 16,
    'epochs':     30,
    'patience':   10,
    'lr':         5e-4,
    'weight_decay': 5e-4,
}


# ─────────────────────────────────────────────────────────────
# 레이블 생성 (단일 k)
# ─────────────────────────────────────────────────────────────

def _make_labels(car_df: pd.DataFrame, kospi_std: pd.Series, k: float) -> pd.Series:
    """τ = k × σ_t 기반 3-class 레이블."""
    median_std = float(kospi_std.dropna().median())
    labels: list[int] = []
    for _, row in car_df.iterrows():
        sigma_t = float(kospi_std.get(row["date"], np.nan))
        if np.isnan(sigma_t) or sigma_t == 0.0:
            sigma_t = median_std
        tau = k * sigma_t
        if row["car"] > tau:
            labels.append(2)
        elif row["car"] < -tau:
            labels.append(0)
        else:
            labels.append(1)
    return pd.Series(labels, index=car_df.index, dtype=int)


# ─────────────────────────────────────────────────────────────
# 이벤트 피처 추출 (Lasso/XGBoost용 — features_after_vif 기준)
# ─────────────────────────────────────────────────────────────

def _extract_event_features(
    car_df: pd.DataFrame,
    feat_df: pd.DataFrame,
) -> tuple[np.ndarray, list[int]]:
    rows: list[np.ndarray] = []
    valid_idx: list[int]   = []

    for idx, row in car_df.iterrows():
        d = row["date"]
        if d not in feat_df.index:
            continue
        pos = feat_df.index.get_loc(d)
        if pos == 0:
            continue
        rows.append(feat_df.iloc[pos - 1].fillna(0).values.astype(np.float32))
        valid_idx.append(idx)

    return np.stack(rows) if rows else np.empty((0, feat_df.shape[1])), valid_idx


# ─────────────────────────────────────────────────────────────
# GAT 그래프 및 노드 피처 구성 (경량 — robustness용)
# ─────────────────────────────────────────────────────────────

def _build_gat_graph(
    edge_weights: dict,
    meta_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """인접 행렬 A (N×N), 엣지 피처 E (N×N×1), companies 반환."""
    companies = meta_df.dropna(subset=["종목코드"]).copy()
    samsung   = companies[companies["tier"] == 0]
    others    = companies[companies["tier"] != 0]
    companies = pd.concat([samsung, others], ignore_index=True)

    code_to_idx = {c: i for i, c in enumerate(companies["종목코드"])}
    N = len(companies)
    A      = np.zeros((N, N), dtype=np.float32)
    E_feat = np.zeros((N, N, 1), dtype=np.float32)

    raw_weights: dict[tuple[int, int], float] = {}
    for edge_key, info in edge_weights.items():
        parts = edge_key.split(" → ")
        if len(parts) != 2:
            continue
        cause  = parts[0].replace("t2_", "").replace("t1_", "")
        effect = (parts[1].replace("t2_", "").replace("t1_", "")
                          .replace("samsung", "005930"))
        ci = code_to_idx.get(cause)
        ei = code_to_idx.get(effect)
        if ci is not None and ei is not None:
            A[ci, ei] = 1.0
            raw_weights[(ci, ei)] = float(info.get("weight", 1.0))

    safe_w = {k: float(np.log1p(min(v, 1e6))) for k, v in raw_weights.items()}
    max_w  = max(safe_w.values(), default=1.0) or 1.0
    for (ci, ei), w in safe_w.items():
        E_feat[ci, ei, 0] = w / max_w

    return A, E_feat, companies


def _build_gat_node_features(
    car_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    companies: pd.DataFrame,
    valid_idx: list[int],
) -> np.ndarray:
    """이벤트별 t-1 노드 피처 H: (n_events, N, 1)."""
    H_list = []
    for idx in valid_idx:
        d = car_df.loc[idx, "date"]
        if d not in returns_df.index:
            H_list.append(np.zeros((len(companies), 1), dtype=np.float32))
            continue
        pos = returns_df.index.get_loc(d)
        if pos == 0:
            H_list.append(np.zeros((len(companies), 1), dtype=np.float32))
            continue
        prev = returns_df.index[pos - 1]

        H = np.zeros((len(companies), 1), dtype=np.float32)
        for i, company in companies.iterrows():
            code = company["종목코드"]
            tier = company["tier"]
            col  = ("samsung"    if tier == 0
                    else f"t1_{code}" if tier == 1
                    else f"t2_{code}")
            if col in returns_df.columns and prev in returns_df.index:
                v = returns_df[col].get(prev)
                if v is not None and not np.isnan(float(v)):
                    H[i, 0] = float(v)
        H_list.append(H)

    return np.stack(H_list) if H_list else np.empty((0, len(companies), 1))


# ─────────────────────────────────────────────────────────────
# 경량 GAT F1 측정 (robustness 전용)
# ─────────────────────────────────────────────────────────────

def _gat_f1(
    H_all: np.ndarray,
    y_all: np.ndarray,
    A: np.ndarray,
    E: np.ndarray,
    n_train: int,
    n_val: int,
    with_edge: bool,
) -> float:
    """경량 GAT로 Validation F1-macro 반환. 학습 불가 시 NaN."""
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from sklearn.metrics import f1_score
    except ImportError:
        return float("nan")

    if n_val == 0 or len(np.unique(y_all[:n_train])) < 2:
        return float("nan")

    cfg = ROBUSTNESS_GAT_CONFIG
    N   = H_all.shape[1]
    hd  = cfg['hidden_dim']

    class _GATConv(nn.Module):
        def __init__(self, in_d: int, out_d: int, edge_d: int = 0):
            super().__init__()
            self.W     = nn.Linear(in_d, out_d, bias=False)
            self.a     = nn.Linear(2 * out_d, 1, bias=False)
            self.edge_d = edge_d
            if edge_d > 0:
                self.w_e = nn.Parameter(torch.ones(1) * 0.1)
            self.lrelu = nn.LeakyReLU(0.2)

        def forward(self, H, adj, E=None):
            B, N_, _ = H.size()
            Wh = self.W(H)
            cat = torch.cat([Wh.unsqueeze(2).expand(B, N_, N_, -1),
                             Wh.unsqueeze(1).expand(B, N_, N_, -1)], dim=-1)
            e = self.lrelu(self.a(cat)).squeeze(-1)
            if self.edge_d > 0 and E is not None:
                w = torch.clamp(self.w_e, -1.0, 1.0)
                e = e + E.squeeze(-1).unsqueeze(0) * w
            mask  = (adj > 0).unsqueeze(0).expand(B, -1, -1)
            e     = e.masked_fill(~mask, float("-inf"))
            alpha = torch.softmax(e, dim=2)
            alpha = torch.nan_to_num(alpha, nan=0.0)
            return torch.relu(torch.bmm(alpha, Wh)), alpha

    class _GATModel(nn.Module):
        def __init__(self, n_in: int, edge_d: int):
            super().__init__()
            self.g1  = _GATConv(n_in, hd, edge_d)
            self.g2  = _GATConv(hd, hd // 2, edge_d)
            self.clf = nn.Linear(hd // 2, 3)

        def forward(self, H, adj, E):
            h1, _  = self.g1(H, adj, E)
            h2, _  = self.g2(h1, adj, E)
            return self.clf(h2[:, 0, :])

    edge_d = E.shape[2] if with_edge else 0
    model  = _GATModel(H_all.shape[2], edge_d)
    opt    = optim.Adam(model.parameters(), lr=cfg['lr'],
                        weight_decay=cfg['weight_decay'])

    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight('balanced',
                              classes=np.unique(y_all[:n_train]),
                              y=y_all[:n_train])
    cw_full = np.ones(3, dtype=np.float32)
    for ci, cls in enumerate(np.unique(y_all[:n_train])):
        cw_full[cls] = cw[ci]

    H_t   = torch.tensor(H_all,  dtype=torch.float32)
    y_t   = torch.tensor(y_all,  dtype=torch.long)
    adj_t = torch.tensor(A,      dtype=torch.float32)
    E_t   = torch.tensor(E,      dtype=torch.float32) if with_edge else None
    crit  = nn.CrossEntropyLoss(weight=torch.tensor(cw_full))

    H_tr, y_tr = H_t[:n_train],               y_t[:n_train]
    H_va, y_va = H_t[n_train:n_train+n_val],  y_t[n_train:n_train+n_val]

    best_loss, pat_cnt = float('inf'), 0
    for _ in range(cfg['epochs']):
        model.train()
        opt.zero_grad()
        logits = model(H_tr, adj_t, E_t)
        loss   = crit(logits, y_tr)
        if torch.isnan(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if loss.item() < best_loss:
            best_loss, pat_cnt = loss.item(), 0
        else:
            pat_cnt += 1
            if pat_cnt >= cfg['patience']:
                break

    model.eval()
    with torch.no_grad():
        pred = model(H_va, adj_t, E_t).argmax(dim=1).numpy()
    return float(f1_score(y_va.numpy(), pred, average="macro", zero_division=0))


# ─────────────────────────────────────────────────────────────
# Lasso F1 측정
# ─────────────────────────────────────────────────────────────

def _lasso_f1(X: np.ndarray, y: np.ndarray, n_train: int, n_val: int) -> float:
    try:
        from sklearn.linear_model import LassoCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import f1_score
    except ImportError:
        return float("nan")
    if n_val == 0 or len(np.unique(y[:n_train])) < 2:
        return float("nan")
    sc = StandardScaler()
    X_tr = sc.fit_transform(X[:n_train])
    X_va = sc.transform(X[n_train:n_train + n_val])
    y_bin = (y[:n_train] == 2).astype(int)
    try:
        lasso = LassoCV(cv=3, max_iter=5000).fit(X_tr, y_bin)
        prob  = lasso.predict(X_va).clip(0, 1)
        pred  = (prob > 0.5).astype(int) * 2
    except Exception:
        return float("nan")
    return float(f1_score(y[n_train:n_train + n_val], pred, average="macro", zero_division=0))


# ─────────────────────────────────────────────────────────────
# XGBoost F1 측정
# ─────────────────────────────────────────────────────────────

def _xgb_f1(
    X: np.ndarray,
    y: np.ndarray,
    n_train: int,
    n_val: int,
) -> float:
    try:
        from xgboost import XGBClassifier
        from sklearn.metrics import f1_score
    except ImportError:
        return float("nan")

    if n_val == 0 or len(np.unique(y[:n_train])) < 2:
        return float("nan")

    X_tr, y_tr = X[:n_train],              y[:n_train]
    X_va, y_va = X[n_train:n_train + n_val], y[n_train:n_train + n_val]

    clf = XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        eval_metric="mlogloss", verbosity=0, random_state=42,
    )
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_va)
    return float(f1_score(y_va, y_pred, average="macro", zero_division=0))


# ─────────────────────────────────────────────────────────────
# ① k 민감도 분석 (4모델)
# ─────────────────────────────────────────────────────────────

def check_k_sensitivity(
    car_df: pd.DataFrame,
    X_all: np.ndarray,
    H_all: np.ndarray,
    valid_idx: list[int],
    kospi_std: pd.Series,
    A: np.ndarray,
    E: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float   = 0.15,
) -> pd.DataFrame:
    records: list[dict] = []

    for k in K_CANDIDATES:
        all_labels = _make_labels(car_df, kospi_std, k)
        y_flat     = all_labels.loc[valid_idx].values

        n       = len(y_flat)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)

        counts      = pd.Series(y_flat).value_counts(normalize=True)
        non_neutral = float(counts.get(0, 0.0) + counts.get(2, 0.0))

        f1_lasso  = _lasso_f1(X_all, y_flat, n_train, n_val)
        f1_xgb    = _xgb_f1(X_all, y_flat, n_train, n_val)
        f1_noedge = _gat_f1(H_all, y_flat, A, E, n_train, n_val, with_edge=False)
        f1_gat    = _gat_f1(H_all, y_flat, A, E, n_train, n_val, with_edge=True)
        edge_cont = (round(f1_gat - f1_noedge, 4)
                     if not (np.isnan(f1_gat) or np.isnan(f1_noedge)) else float("nan"))

        rec = {
            "check_type":           "k_sensitivity",
            "k":                    k,
            "non_neutral_ratio":    round(non_neutral, 4),
            "f1_lasso":             round(f1_lasso,  4) if not np.isnan(f1_lasso)  else None,
            "f1_xgboost":           round(f1_xgb,    4) if not np.isnan(f1_xgb)    else None,
            "f1_gat_noedge":        round(f1_noedge, 4) if not np.isnan(f1_noedge) else None,
            "f1_gat":               round(f1_gat,    4) if not np.isnan(f1_gat)    else None,
            "edge_contribution_f1": round(edge_cont, 4) if not np.isnan(edge_cont) else None,
        }
        records.append(rec)
        marker = " ★" if (not np.isnan(edge_cont) and edge_cont > 0.02) else (
                  " ⚠" if (not np.isnan(edge_cont) and edge_cont < -0.02) else "")
        print(f"  k={k:<4}  non_neut={non_neutral:.1%}  "
              f"lasso={f1_lasso:.3f}  xgb={f1_xgb:.3f}  "
              f"noedge={f1_noedge:.3f}  gat={f1_gat:.3f}  Δedge={edge_cont:+.3f}{marker}")

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
# ② Split 민감도 분석 (4모델)
# ─────────────────────────────────────────────────────────────

def check_split_sensitivity(
    y_all: np.ndarray,
    X_all: np.ndarray,
    H_all: np.ndarray,
    A: np.ndarray,
    E: np.ndarray,
) -> pd.DataFrame:
    records: list[dict] = []

    for train_r, val_r, test_r in SPLIT_SCENARIOS:
        n       = len(y_all)
        n_train = int(n * train_r)
        n_val   = int(n * val_r)
        label   = f"{int(train_r*100)}/{int(val_r*100)}/{int(test_r*100)}"

        f1_lasso  = _lasso_f1(X_all, y_all, n_train, n_val)
        f1_xgb    = _xgb_f1(X_all, y_all, n_train, n_val)
        f1_noedge = _gat_f1(H_all, y_all, A, E, n_train, n_val, with_edge=False)
        f1_gat    = _gat_f1(H_all, y_all, A, E, n_train, n_val, with_edge=True)
        edge_cont = (round(f1_gat - f1_noedge, 4)
                     if not (np.isnan(f1_gat) or np.isnan(f1_noedge)) else float("nan"))

        records.append({
            "check_type":           "split_sensitivity",
            "split":                label,
            "f1_lasso":             round(f1_lasso,  4) if not np.isnan(f1_lasso)  else None,
            "f1_xgboost":           round(f1_xgb,    4) if not np.isnan(f1_xgb)    else None,
            "f1_gat_noedge":        round(f1_noedge, 4) if not np.isnan(f1_noedge) else None,
            "f1_gat":               round(f1_gat,    4) if not np.isnan(f1_gat)    else None,
            "edge_contribution_f1": round(edge_cont, 4) if not np.isnan(edge_cont) else None,
        })
        marker = " ★" if (not np.isnan(edge_cont) and edge_cont > 0.02) else (
                  " ⚠" if (not np.isnan(edge_cont) and edge_cont < -0.02) else "")
        print(f"  split={label}  lasso={f1_lasso:.3f}  xgb={f1_xgb:.3f}  "
              f"noedge={f1_noedge:.3f}  gat={f1_gat:.3f}  Δedge={edge_cont:+.3f}{marker}")

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
# ③ Peer Proxy 민감도 분석 (XGBoost 기준)
# ─────────────────────────────────────────────────────────────

def _extract_proxy_features(
    car_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    valid_idx: list[int],
) -> np.ndarray | None:
    avail = [c for c in PEER_PROXY_COLS if c in returns_df.columns]
    if not avail:
        return None

    rows: list[np.ndarray] = []
    for idx in valid_idx:
        d = car_df.loc[idx, "date"]
        if d not in returns_df.index:
            rows.append(np.zeros(len(avail), dtype=np.float32))
            continue
        pos = returns_df.index.get_loc(d)
        if pos == 0:
            rows.append(np.zeros(len(avail), dtype=np.float32))
            continue
        rows.append(returns_df[avail].iloc[pos - 1].fillna(0).values.astype(np.float32))

    return np.stack(rows)


def check_proxy_sensitivity(
    car_df: pd.DataFrame,
    X_base: np.ndarray,
    valid_idx: list[int],
    returns_df: pd.DataFrame,
    kospi_std: pd.Series,
    optimal_k: float,
    train_ratio: float = 0.70,
    val_ratio: float   = 0.15,
) -> pd.DataFrame:
    all_labels = _make_labels(car_df, kospi_std, optimal_k)
    y      = all_labels.loc[valid_idx].values
    n      = len(y)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    records: list[dict] = []

    f1_without = _xgb_f1(X_base, y, n_train, n_val)
    records.append({
        "check_type"  : "proxy_sensitivity",
        "variant"     : "without_peer_proxy",
        "f1_xgboost"  : round(f1_without, 4) if not np.isnan(f1_without) else None,
    })

    proxy_arr = _extract_proxy_features(car_df, returns_df, valid_idx)
    if proxy_arr is not None:
        X_with  = np.hstack([X_base, proxy_arr])
        f1_with = _xgb_f1(X_with, y, n_train, n_val)
    else:
        f1_with = float("nan")

    records.append({
        "check_type"  : "proxy_sensitivity",
        "variant"     : "with_peer_proxy",
        "f1_xgboost"  : round(f1_with, 4) if not np.isnan(f1_with) else None,
    })

    delta = (round(f1_with - f1_without, 4)
             if not (np.isnan(f1_with) or np.isnan(f1_without)) else None)
    f1_with_str = f"{f1_with:.4f}" if not np.isnan(f1_with) else "N/A"
    print(f"  without={f1_without:.4f}  with={f1_with_str}  Δ={delta}")
    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
# 자동 판정
# ─────────────────────────────────────────────────────────────

def _compute_verdict(result_df: pd.DataFrame) -> dict:
    """edge_contribution_f1 패턴 분석 → 자동 판정."""
    ec_cols = result_df["edge_contribution_f1"].dropna()
    edge_contributions_f1 = ec_cols.tolist()

    n_total    = len(edge_contributions_f1)
    n_positive = sum(1 for x in edge_contributions_f1 if x > 0.01)
    n_negative = sum(1 for x in edge_contributions_f1 if x < -0.01)

    print("\n" + "=" * 70)
    print("[09] GAT vs GAT-NoEdge 일관성 검증")
    print("=" * 70)

    # 분석 결과 상세 출력
    ec_df = result_df.dropna(subset=["edge_contribution_f1"])[
        ["check_type", "edge_contribution_f1"]
    ].copy()
    if "k" in result_df.columns:
        ec_df = result_df.dropna(subset=["edge_contribution_f1"])[
            ["check_type", "k", "split", "edge_contribution_f1"]
        ].copy() if "split" in result_df.columns else (
            result_df.dropna(subset=["edge_contribution_f1"])[
                ["check_type", "k", "edge_contribution_f1"]
            ].copy()
        )

    print(f"엣지 기여 분포: 양수(>+0.01): {n_positive}개  음수(<-0.01): {n_negative}개  총: {n_total}개")
    print(f"평균 Δ F1: {np.mean(edge_contributions_f1):+.4f}")
    print(f"중앙값 Δ F1: {np.median(edge_contributions_f1):+.4f}")

    print("\n" + "=" * 70)
    print("[09] 자동 판정")
    print("=" * 70)

    if n_positive >= n_total * 0.7:
        verdict = "엣지 피처 의미 있음 — STEP 2, 3 진행 권장"
        verdict_icon = "OK"
    elif n_negative >= n_total * 0.7:
        verdict = "엣지 피처 일관되게 무의미 — 길 B (솔직한 발견) 전환 권장"
        verdict_icon = "NEGATIVE"
    else:
        verdict = "엣지 피처 효과 들쭉날쭉 — STEP 2, 3 시도 후 재판정"
        verdict_icon = "MIXED"

    print(f"엣지 기여 양수 비율: {n_positive}/{n_total} ({n_positive/max(n_total,1):.0%})")
    print(f"판정: {verdict}")

    return {
        "n_positive_edge_contribution": n_positive,
        "n_negative_edge_contribution": n_negative,
        "n_total_configs":              n_total,
        "mean_edge_contribution_f1":    round(float(np.mean(edge_contributions_f1)), 4),
        "median_edge_contribution_f1":  round(float(np.median(edge_contributions_f1)), 4),
        "verdict":                      verdict,
        "verdict_icon":                 verdict_icon,
        "edge_contributions_f1":        edge_contributions_f1,
    }


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> pd.DataFrame:
    car_path  = PROCESSED / "car_values.csv"
    feat_path = PROCESSED / "features_after_vif.pkl"
    if not car_path.exists():
        raise FileNotFoundError(f"{car_path}\n먼저 06_label_generation.py 를 실행하세요.")
    if not feat_path.exists():
        raise FileNotFoundError(f"{feat_path}\n먼저 04_vif_check.py 를 실행하세요.")

    car_df     = pd.read_csv(car_path, parse_dates=["date"])
    # CAR_5 컬럼 호환성: 구버전 car → 신버전 CAR_5
    if "car" not in car_df.columns and "CAR_5" in car_df.columns:
        car_df = car_df.rename(columns={"CAR_5": "car"})
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")
    feat_df    = pd.read_pickle(feat_path)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")

    with open(PROCESSED / "granger_edge_weights.json", encoding="utf-8") as f:
        edge_weights = json.load(f)

    # 기준 k
    k_result_path = PROCESSED / "k_selection_result.json"
    if k_result_path.exists():
        with open(k_result_path, encoding="utf-8") as f:
            optimal_k = json.load(f).get("optimal_k", 1.5)
    else:
        optimal_k = 1.5
    print(f"[09] 기준 k = {optimal_k}")

    # KOSPI 20일 rolling std
    kospi_col = next((c for c in ["kospi", "kospi_semi"] if c in returns_df.columns), None)
    kospi_ret = returns_df[kospi_col] if kospi_col else returns_df.get("samsung", pd.Series())
    kospi_std = kospi_ret.rolling(LOOKBACK).std()

    # ── 평탄 피처 추출 (Lasso/XGBoost용) ─────────────────────
    numeric_cols = feat_df.select_dtypes(include=[np.number]).columns.tolist()
    feat_num     = feat_df[numeric_cols]
    X_all, valid_idx = _extract_event_features(car_df, feat_num)
    print(f"[09] 피처 구성 이벤트: {len(valid_idx)}건 / 전체 {len(car_df)}건")

    # ── GAT 그래프 구성 (1회만) ────────────────────────────────
    print("[09] GAT 그래프 구성 중...")
    A, E, companies = _build_gat_graph(edge_weights, meta_df)
    H_all = _build_gat_node_features(car_df, returns_df, companies, valid_idx)
    print(f"[09] GAT 그래프: {len(companies)}개 노드, 엣지 {int(A.sum())}개")
    print(f"[09] GAT 이벤트 피처: H={H_all.shape}")
    print(f"[09] 경량 GAT 설정: hidden={ROBUSTNESS_GAT_CONFIG['hidden_dim']}, "
          f"epochs={ROBUSTNESS_GAT_CONFIG['epochs']}, "
          f"patience={ROBUSTNESS_GAT_CONFIG['patience']}")

    # 기준 k로 레이블 생성 (split 민감도용 고정 레이블)
    all_labels = _make_labels(car_df, kospi_std, optimal_k)
    y_base     = all_labels.loc[valid_idx].values

    # ① k 민감도 분석
    print(f"\n[09] ① k 민감도 분석 (70/15/15 split 고정) — 4모델 비교:")
    print(f"  {'k':<5}  {'non_neut':>8}  {'lasso':>7}  {'xgb':>7}  "
          f"{'noedge':>8}  {'gat':>7}  {'Δedge':>8}")
    df_k = check_k_sensitivity(
        car_df, X_all, H_all, valid_idx, kospi_std, A, E
    )

    # ② Split 민감도 분석
    print(f"\n[09] ② Split 민감도 분석 (k={optimal_k} 고정) — 4모델 비교:")
    df_split = check_split_sensitivity(y_base, X_all, H_all, A, E)

    # ③ Peer proxy 민감도 분석 (XGBoost 기준)
    print(f"\n[09] ③ Peer proxy 민감도 분석 (k={optimal_k}, 70/15/15 고정):")
    df_proxy = check_proxy_sensitivity(car_df, X_all, valid_idx, returns_df, kospi_std, optimal_k)

    # 결합 저장
    result_df = pd.concat([df_k, df_split, df_proxy], ignore_index=True)
    result_df.to_csv(PROCESSED / "robustness_check.csv", index=False, encoding="utf-8-sig")
    print(f"\n[09] robustness_check.csv 저장 완료 ({len(result_df)}행)")

    # ── GAT vs GAT-NoEdge 일관성 판정 ────────────────────────
    print("\n" + "=" * 70)
    print("[09] GAT vs GAT-NoEdge 일관성 검증")
    print("=" * 70)
    print(f"{'config':<25}{'GAT F1':>10}{'NoEdge F1':>12}{'Δ F1':>10}")

    gat_rows = result_df.dropna(subset=["f1_gat", "f1_gat_noedge"])
    for _, row in gat_rows.iterrows():
        config_label = (f"k={row['k']}" if row['check_type'] == 'k_sensitivity'
                        else f"split={row.get('split','')}")
        delta = row["edge_contribution_f1"]
        marker = " ★" if (delta is not None and delta > 0.02) else (
                  " ⚠" if (delta is not None and delta < -0.02) else "")
        delta_str = f"{delta:+.4f}" if delta is not None else "N/A"
        print(f"  {config_label:<23}  {row['f1_gat']:>8.4f}  {row['f1_gat_noedge']:>10.4f}  "
              f"{delta_str:>8}{marker}")

    verdict_data = _compute_verdict(result_df)

    with open(PROCESSED / "robustness_verdict.json", "w", encoding="utf-8") as f:
        json.dump(verdict_data, f, indent=2, ensure_ascii=False)
    print(f"\n[09] robustness_verdict.json 저장 완료")

    return result_df


if __name__ == "__main__":
    run()
    print("[09] 완료 → data/processed/robustness_check.csv, robustness_verdict.json 확인")
