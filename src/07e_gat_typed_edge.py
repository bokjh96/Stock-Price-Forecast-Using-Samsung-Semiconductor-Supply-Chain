# ============================================================
# Script : 07e_gat_typed_edge.py
# Input  : data/processed/all_edges_combined.json  (Hard+Soft)
#          data/processed/labels_binary_v2.csv
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/meta_df.pkl
# Output : data/processed/typed_edge_result.json
# Note   : PATCH v6 STEP 2
#          Hard edge(Granger) vs Hard+Soft edge(typed) Attention entropy 비교
#          edge_type: hard=1.0 / soft=0.0 을 E 피처로 추가 (N×N×2)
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

TRAIN_END_DATE = pd.Timestamp("2024-01-01")
VAL_END_DATE   = pd.Timestamp("2025-01-01")


# ─────────────────────────────────────────────────────────────
# 그래프 구성 (all_edges_combined.json 기반, typed edge)
# ─────────────────────────────────────────────────────────────

def build_typed_graph(edge_data: dict, meta_df: pd.DataFrame) -> tuple:
    """
    Returns:
        A_hard:     (N, N) adjacency for hard edges only
        A_combined: (N, N) adjacency for hard+soft edges
        E_hard:     (N, N, 2) [weight, edge_type=1] for hard edges
        E_combined: (N, N, 2) [weight, edge_type] for all edges
        companies:  DataFrame sorted Samsung-first
    """
    samsung    = meta_df[meta_df["tier"] == 0]
    others     = meta_df[meta_df["tier"] != 0]
    companies  = pd.concat([samsung, others], ignore_index=True)
    code_to_idx = {c: i for i, c in enumerate(companies["종목코드"])}
    N = len(companies)

    A_hard     = np.zeros((N, N), dtype=np.float32)
    A_combined = np.zeros((N, N), dtype=np.float32)
    E_hard     = np.zeros((N, N, 2), dtype=np.float32)
    E_combined = np.zeros((N, N, 2), dtype=np.float32)

    raw_weights_hard = {}
    raw_weights_soft = {}

    for edge in edge_data["edges"]:
        src   = edge["source"].replace("t1_", "").replace("t2_", "")
        tgt   = (edge["target"]
                 .replace("t1_", "").replace("t2_", "")
                 .replace("samsung", "005930"))
        etype = edge.get("edge_type", "hard")
        w     = float(edge.get("weight", 1.0))

        si = code_to_idx.get(src)
        ti = code_to_idx.get(tgt)
        if si is None or ti is None:
            continue

        if etype == "hard":
            A_hard[si, ti]     = 1.0
            A_combined[si, ti] = 1.0
            raw_weights_hard[(si, ti)] = w
        else:
            A_combined[si, ti] = 1.0
            raw_weights_soft[(si, ti)] = w

    # 하드 엣지 가중치 정규화 (log1p)
    safe_h = {k: float(np.log1p(min(v, 1e6))) for k, v in raw_weights_hard.items()}
    max_h  = max(safe_h.values(), default=1.0) or 1.0
    for (si, ti), w in safe_h.items():
        norm_w = w / max_h
        E_hard[si, ti, 0]     = norm_w
        E_hard[si, ti, 1]     = 1.0          # hard
        E_combined[si, ti, 0] = norm_w
        E_combined[si, ti, 1] = 1.0

    # 소프트 엣지 가중치 정규화 (이미 [0,1] 상관계수)
    for (si, ti), w in raw_weights_soft.items():
        E_combined[si, ti, 0] = float(np.clip(w, 0, 1))
        E_combined[si, ti, 1] = 0.0          # soft

    n_hard = int(A_hard.sum())
    n_soft = int(A_combined.sum()) - n_hard
    print(f"[07e] Hard edges: {n_hard}  Soft edges: {n_soft}  "
          f"Combined: {int(A_combined.sum())}")
    return A_hard, A_combined, E_hard, E_combined, companies


# ─────────────────────────────────────────────────────────────
# GAT 데이터셋 구성 (binary 이진 레이블)
# ─────────────────────────────────────────────────────────────

def build_binary_dataset(
    label_path: Path,
    feat_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    companies: pd.DataFrame,
) -> tuple:
    labels = pd.read_csv(label_path)
    labels["date"] = pd.to_datetime(labels["date"])

    MACRO_PRIORITY = ["gsm", "gsm_1", "gsm_2", "spi", "vix_chg",
                      "usd_krw_chg", "us10y_chg", "copper_ret", "short_ban"]
    macro_cols = [c for c in MACRO_PRIORITY if c in derived_df.columns]

    H_list, macro_list, y_list = [], [], []
    for _, row in labels.iterrows():
        d = row["date"]
        if d not in feat_df.index:
            continue
        pos = feat_df.index.get_loc(d)
        if pos == 0:
            continue
        prev = feat_df.index[pos - 1]

        H = np.zeros((len(companies), 1), dtype=np.float32)
        for i, company in companies.iterrows():
            code = company["종목코드"]
            tier = company["tier"]
            col  = ("samsung"    if tier == 0
                    else f"t1_{code}" if tier == 1
                    else f"t2_{code}")
            if col in feat_df.columns and prev in feat_df.index:
                val = feat_df.loc[prev, col]
                if not (val is None or (isinstance(val, float) and np.isnan(val))):
                    H[i, 0] = float(val)

        macro = np.zeros(len(macro_cols), dtype=np.float32)
        for mi, mc in enumerate(macro_cols):
            if mc in derived_df.columns and prev in derived_df.index:
                v = derived_df.loc[prev, mc]
                if not (v is None or (isinstance(v, float) and np.isnan(v))):
                    macro[mi] = float(v)

        H_list.append(H)
        macro_list.append(macro)
        y_list.append(int(row["spillover_label"]))

    H_all     = np.stack(H_list)
    macro_all = np.stack(macro_list)
    y_all     = np.array(y_list)
    event_dates = labels[labels["date"].isin(feat_df.index)]["date"].reset_index(drop=True)

    n_train = int((event_dates < TRAIN_END_DATE).sum())
    n_val   = int(((event_dates >= TRAIN_END_DATE) & (event_dates < VAL_END_DATE)).sum())
    if n_train < 10 or n_val < 5:
        n = len(y_all)
        n_train, n_val = int(n * 0.70), int(n * 0.15)

    print(f"[07e] 이벤트: {len(y_all)}  Train={n_train}  Val={n_val}")
    print(f"[07e] 레이블 분포: 약(0)={int((y_all==0).sum())}  강(1)={int((y_all==1).sum())}")
    return H_all, macro_all, y_all, n_train, n_val, macro_cols


# ─────────────────────────────────────────────────────────────
# Attention Entropy 계산
# ─────────────────────────────────────────────────────────────

def attention_entropy(alpha_mean: np.ndarray) -> float:
    """alpha_mean: (N,N) - Samsung 수신 attention 기준"""
    samsung_col = alpha_mean[:, 0]  # 각 노드의 Samsung 향 attention
    alpha_norm  = samsung_col / (samsung_col.sum() + 1e-10)
    return float(-(alpha_norm * np.log(alpha_norm + 1e-10)).sum())


def count_active_nodes(alpha_mean: np.ndarray, threshold: float = 0.05) -> int:
    samsung_col  = alpha_mean[:, 0]
    alpha_norm   = samsung_col / (samsung_col.sum() + 1e-10)
    return int((alpha_norm > threshold).sum())


# ─────────────────────────────────────────────────────────────
# GAT 학습 (Dense Softmax 기반, typed edge 비교용)
# ─────────────────────────────────────────────────────────────

def run_typed_gat(
    H_all: np.ndarray,
    macro_all: np.ndarray,
    y_all: np.ndarray,
    A: np.ndarray,
    E: np.ndarray,
    n_train: int,
    n_val: int,
    tag: str,
    epochs: int = 150,
) -> tuple[dict, np.ndarray]:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

    node_dim  = H_all.shape[2]
    macro_dim = macro_all.shape[1]
    edge_dim  = E.shape[2]
    HIDDEN    = 32

    class GATConvSoftmax(nn.Module):
        def __init__(self, in_d, out_d, e_dim):
            super().__init__()
            self.W    = nn.Linear(in_d, out_d, bias=False)
            self.a    = nn.Linear(2 * out_d + e_dim, 1, bias=False)
            self.relu = nn.LeakyReLU(0.2)
            self.e_dim = e_dim

        def forward(self, H, adj, E_mat):
            B, N, _ = H.size()
            Wh  = self.W(H)
            Whi = Wh.unsqueeze(2).expand(B, N, N, -1)
            Whj = Wh.unsqueeze(1).expand(B, N, N, -1)
            if self.e_dim > 0 and E_mat is not None:
                ef  = E_mat.unsqueeze(0).expand(B, -1, -1, -1)
                cat = torch.cat([Whi, Whj, ef], dim=-1)
            else:
                cat = torch.cat([Whi, Whj], dim=-1)
            e     = self.relu(self.a(cat)).squeeze(-1)
            mask  = (adj > 0).unsqueeze(0).expand(B, -1, -1)
            e     = e.masked_fill(~mask, float("-inf"))
            alpha = torch.nan_to_num(torch.softmax(e, dim=2), nan=0.0)
            return torch.relu(torch.bmm(alpha, Wh)), alpha

    class GATModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.gat1 = GATConvSoftmax(node_dim, HIDDEN,      edge_dim)
            self.gat2 = GATConvSoftmax(HIDDEN,   HIDDEN // 2, edge_dim)
            self.clf  = nn.Linear(HIDDEN // 2 + macro_dim, 1)
            self.drop = nn.Dropout(0.3)

        def forward(self, H, adj, E_mat, macro):
            h1, _      = self.gat1(H, adj, E_mat)
            h2, alpha  = self.gat2(self.drop(h1), adj, E_mat)
            out = self.clf(torch.cat([h2[:, 0, :], macro], dim=1))
            return out.squeeze(-1), alpha

    H_t     = torch.tensor(H_all,     dtype=torch.float32)
    mac_t   = torch.tensor(macro_all, dtype=torch.float32)
    y_t     = torch.tensor(y_all,     dtype=torch.float32)
    adj_t   = torch.tensor(A,         dtype=torch.float32)
    E_t     = torch.tensor(E,         dtype=torch.float32)

    H_tr,  mac_tr, y_tr = H_t[:n_train],              mac_t[:n_train],              y_t[:n_train]
    H_va,  mac_va, y_va = (H_t[n_train:n_train+n_val],
                            mac_t[n_train:n_train+n_val],
                            y_t[n_train:n_train+n_val])

    pos_w   = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32)
    crit    = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    model   = GATModel()
    opt     = optim.Adam(model.parameters(), lr=5e-4, weight_decay=5e-4)
    best_loss = float("inf")
    patience_cnt = 0

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits, _ = model(H_tr, adj_t, E_t, mac_tr)
        loss = crit(logits, y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            patience_cnt = 0
        else:
            patience_cnt += 1
        if patience_cnt >= 25:
            print(f"[07e-{tag}] Early stop @ epoch {epoch}")
            break
        if epoch % 30 == 0:
            print(f"[07e-{tag}] epoch {epoch:3d}  loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        logits_va, alpha_va = model(H_va, adj_t, E_t, mac_va)
        y_pred = (torch.sigmoid(logits_va) > 0.5).long().numpy()
        y_prob = torch.sigmoid(logits_va).numpy()
        alpha_np = alpha_va.numpy()

    y_va_np = y_va.long().numpy()
    try:
        auc = float(roc_auc_score(y_va_np, y_prob))
    except Exception:
        auc = float("nan")
    f1  = float(f1_score(y_va_np, y_pred, average="binary", zero_division=0))
    mcc = float(matthews_corrcoef(y_va_np, y_pred))

    alpha_mean = alpha_np.mean(axis=0)
    metrics = {"auc": round(auc, 4), "f1": round(f1, 4), "mcc": round(mcc, 4)}
    print(f"[07e-{tag}] AUC={auc:.4f}  F1={f1:.4f}  MCC={mcc:.4f}")
    return metrics, alpha_mean


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    A_hard, A_combined, E_hard, E_combined, companies = build_typed_graph(edge_data, meta_df)

    H_all, macro_all, y_all, n_train, n_val, _ = build_binary_dataset(
        PROCESSED / "labels_binary_v2.csv", feat_df, derived_df, companies
    )

    print("\n[07e] ── Hard edge only (baseline) ──")
    metrics_hard, alpha_hard = run_typed_gat(
        H_all, macro_all, y_all, A_hard, E_hard, n_train, n_val, tag="hard"
    )

    print("\n[07e] ── Hard + Soft (typed combined) ──")
    metrics_comb, alpha_comb = run_typed_gat(
        H_all, macro_all, y_all, A_combined, E_combined, n_train, n_val, tag="combined"
    )

    entropy_hard     = attention_entropy(alpha_hard)
    entropy_combined = attention_entropy(alpha_comb)
    ratio            = entropy_combined / (entropy_hard + 1e-10)
    active_hard      = count_active_nodes(alpha_hard,  threshold=0.05)
    active_combined  = count_active_nodes(alpha_comb, threshold=0.05)

    print(f"\n[07e] Entropy (hard only)  : {entropy_hard:.4f}")
    print(f"[07e] Entropy (combined)   : {entropy_combined:.4f}")
    print(f"[07e] Entropy 증가율       : {ratio:.2f}x")
    print(f"[07e] Active nodes (hard)  : {active_hard}")
    print(f"[07e] Active nodes (comb)  : {active_combined}")

    result = {
        "entropy_hard":              round(entropy_hard, 4),
        "entropy_combined":          round(entropy_combined, 4),
        "entropy_ratio":             round(float(ratio), 4),
        "active_nodes_hard":         active_hard,
        "active_nodes_combined":     active_combined,
        "auc_hard":    metrics_hard["auc"],
        "f1_hard":     metrics_hard["f1"],
        "mcc_hard":    metrics_hard["mcc"],
        "auc_typed":   metrics_comb["auc"],
        "f1_typed":    metrics_comb["f1"],
        "mcc_typed":   metrics_comb["mcc"],
    }

    out = PROCESSED / "typed_edge_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[07e] typed_edge_result.json 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[07e] 완료 → data/processed/typed_edge_result.json 확인")
