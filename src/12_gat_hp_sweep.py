# ============================================================
# Script : 07b_gat_hp_sweep.py
# Input  : data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/labels.csv
#          data/processed/meta_df.pkl
#          data/processed/granger_edge_weights.json
#          data/processed/model_comparison.csv  (baseline 참조)
# Output : data/processed/gat_hp_sweep_result.json
# Note   : PATCH v4 STEP 3 — GAT 하이퍼파라미터 3종 비교
#          config_A: conservative (lr=1e-4, hidden=64, heads=4)
#          config_B: aggressive   (lr=5e-3, hidden=128, heads=8)
#          config_C: warm restart (lr=1e-3, hidden=96, cosine T_0=50)
# ============================================================

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

warnings.filterwarnings("ignore")

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
SRC       = Path(__file__).parent

# ── 07_feature_importance에서 공용 함수 import ──────────────
_spec = importlib.util.spec_from_file_location(
    "feature_importance", SRC / "07_feature_importance.py"
)
_fi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fi)

_build_graph      = _fi._build_graph
_build_gat_dataset = _fi._build_gat_dataset
_date_split        = _fi._date_split
eval_metrics       = _fi.eval_metrics

# ── HP 설정 3종 ──────────────────────────────────────────────
CONFIGS = {
    "config_A_conservative": {
        "lr": 1e-4, "dropout": 0.3, "hidden": 64,  "heads": 4,
        "epochs": 300, "patience": 20, "weight_decay": 5e-4,
        "scheduler": None,
    },
    "config_B_aggressive": {
        "lr": 5e-3, "dropout": 0.5, "hidden": 128, "heads": 8,
        "epochs": 200, "patience": 15, "weight_decay": 1e-4,
        "scheduler": None,
    },
    "config_C_warm_restart": {
        "lr": 1e-3, "dropout": 0.4, "hidden": 96,  "heads": 1,
        "epochs": 250, "patience": 25, "weight_decay": 5e-4,
        "scheduler": "cosine_warm_restart",
        "T_0": 50,
    },
}


# ── Multi-head GATConv ───────────────────────────────────────
class GATConv(nn.Module):
    """
    Multi-head GATConv.
    concat=True  → 각 head 출력 concat → out_dim 총합
    concat=False → 각 head 출력 평균 → head_dim
    """
    def __init__(self, in_dim: int, out_dim: int, n_heads: int = 1,
                 edge_dim: int = 0, concat: bool = True):
        super().__init__()
        self.n_heads  = n_heads
        self.concat   = concat
        self.head_dim = max(1, out_dim // n_heads)

        self.Ws      = nn.ModuleList(
            [nn.Linear(in_dim, self.head_dim, bias=False) for _ in range(n_heads)]
        )
        self.attn_a  = nn.ModuleList(
            [nn.Linear(2 * self.head_dim, 1, bias=False) for _ in range(n_heads)]
        )
        self.edge_dim = edge_dim
        if edge_dim > 0:
            self.w_edges = nn.ParameterList(
                [nn.Parameter(torch.ones(1) * 0.1) for _ in range(n_heads)]
            )
        self.leakyrelu = nn.LeakyReLU(0.2)

    def forward(
        self,
        H: torch.Tensor,
        adj: torch.Tensor,
        E: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = H.size()
        head_h, head_a = [], []

        for i in range(self.n_heads):
            Wh   = self.Ws[i](H)                              # (B, N, head_dim)
            Wh_i = Wh.unsqueeze(2).expand(B, N, N, -1)
            Wh_j = Wh.unsqueeze(1).expand(B, N, N, -1)
            e    = self.leakyrelu(
                self.attn_a[i](torch.cat([Wh_i, Wh_j], dim=-1))
            ).squeeze(-1)                                      # (B, N, N)

            if self.edge_dim > 0 and E is not None:
                w = torch.clamp(self.w_edges[i], -1.0, 1.0)
                e = e + E.squeeze(-1).unsqueeze(0) * w

            mask  = (adj > 0).unsqueeze(0).expand(B, -1, -1)
            e     = e.masked_fill(~mask, float("-inf"))
            alpha = torch.nan_to_num(torch.softmax(e, dim=2), nan=0.0)
            head_h.append(torch.bmm(alpha, Wh))
            head_a.append(alpha)

        H_out     = (torch.cat(head_h, dim=-1) if self.concat
                     else torch.mean(torch.stack(head_h), dim=0))
        alpha_avg = torch.mean(torch.stack(head_a), dim=0)
        return torch.relu(H_out), alpha_avg


# ── 단일 config 학습·평가 ────────────────────────────────────
def run_gat_config(
    H_all: np.ndarray,
    macro_all: np.ndarray,
    y_all: np.ndarray,
    A: np.ndarray,
    E: np.ndarray,
    cfg: dict,
    config_name: str,
    n_train: int,
    n_val: int,
) -> dict:
    from sklearn.utils.class_weight import compute_class_weight

    node_in   = H_all.shape[2]
    macro_dim = macro_all.shape[1]
    edge_dim  = E.shape[2]
    hidden    = cfg["hidden"]
    heads     = cfg["heads"]

    # ── Model ────────────────────────────────────────────────
    class GATModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.drop = nn.Dropout(cfg["dropout"])
            # gat1: multi-head concat → hidden
            self.gat1 = GATConv(node_in, hidden,        heads, edge_dim, concat=True)
            # gat2: single-head average → hidden//2
            self.gat2 = GATConv(hidden,  hidden // 2,   1,     edge_dim, concat=False)
            self.clf  = nn.Linear(hidden // 2 + macro_dim, 3)

        def forward(self, H, adj, E_t, macro):
            H        = self.drop(H)
            h1, _    = self.gat1(H,  adj, E_t)
            h2, alpha = self.gat2(h1, adj, E_t)
            return self.clf(torch.cat([h2[:, 0, :], macro], dim=1)), alpha

    H_t      = torch.tensor(H_all,     dtype=torch.float32)
    macro_t  = torch.tensor(macro_all, dtype=torch.float32)
    y_t      = torch.tensor(y_all,     dtype=torch.long)
    adj_t    = torch.tensor(A,         dtype=torch.float32)
    E_t      = torch.tensor(E,         dtype=torch.float32)

    H_tr     = H_t[:n_train];     macro_tr = macro_t[:n_train];     y_tr = y_t[:n_train]
    H_va     = H_t[n_train:n_train + n_val]
    macro_va = macro_t[n_train:n_train + n_val]
    y_va     = y_t[n_train:n_train + n_val]

    if n_val == 0 or len(torch.unique(y_tr)) < 2:
        return {"error": "insufficient data"}

    cw = compute_class_weight("balanced",
                              classes=np.unique(y_t[:n_train].numpy()),
                              y=y_t[:n_train].numpy())
    cw_full = np.ones(3, dtype=np.float32)
    for ci, cls in enumerate(np.unique(y_t[:n_train].numpy())):
        cw_full[cls] = cw[ci]

    model     = GATModel()
    optimizer = optim.Adam(model.parameters(),
                           lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw_full))

    scheduler = None
    if cfg.get("scheduler") == "cosine_warm_restart":
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=int(cfg.get("T_0", 50))
        )

    best_val_loss = float("inf")
    patience_cnt  = 0

    for epoch in range(cfg["epochs"]):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(H_tr, adj_t, E_t, macro_tr)
        loss = criterion(logits, y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step(epoch)

        if loss.item() < best_val_loss:
            best_val_loss = loss.item()
            patience_cnt  = 0
        else:
            patience_cnt += 1
        if patience_cnt >= cfg["patience"]:
            print(f"[{config_name}] Early stopping @ epoch {epoch}")
            break

        if epoch % 50 == 0 or epoch == cfg["epochs"] - 1:
            model.eval()
            with torch.no_grad():
                tr_preds = model(H_tr, adj_t, E_t, macro_tr)[0].argmax(dim=-1)
                tr_dist  = np.bincount(tr_preds.cpu().numpy(), minlength=3).tolist()
            print(f"[{config_name} ep {epoch:3d}] loss={loss.item():.4f}  dist={tr_dist}")
            model.train()

    # ── 평가 ─────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        logits_va, alpha_va = model(H_va, adj_t, E_t, macro_va)
        y_pred    = logits_va.argmax(dim=1).numpy()
        y_prob    = torch.softmax(logits_va, dim=1).numpy()
        alpha_all = alpha_va.numpy()               # (n_val, N, N)

    metrics = eval_metrics(y_va.numpy(), y_pred, y_prob)
    print(f"[{config_name}] F1={metrics['F1-macro']:.4f}  "
          f"W-F1={metrics['Weighted-F1']:.4f}  AUC={metrics['ROC-AUC']:.4f}")

    alpha_mean = alpha_all.mean(axis=0)
    n_active   = int((alpha_mean[:, 0] > 0.01).sum())
    top3       = np.sort(alpha_mean[:, 0])[::-1][:3].tolist()
    print(f"[{config_name}] Active attention nodes: {n_active}  "
          f"top3={[round(v, 4) for v in top3]}")

    return {
        **metrics,
        "active_attn_nodes": n_active,
        "config": {
            k: float(v) if isinstance(v, (int, float)) else v
            for k, v in cfg.items()
            if k not in ("scheduler",)
        },
    }


# ── 메인 ─────────────────────────────────────────────────────
def run():
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    label_df   = pd.read_csv(PROCESSED / "labels.csv", parse_dates=["date"])
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")

    with open(PROCESSED / "granger_edge_weights.json", encoding="utf-8") as f:
        edge_weights = json.load(f)

    A, E, companies = _build_graph(edge_weights, meta_df)
    H_all, macro_all, y_gat, macro_cols, _ = _build_gat_dataset(
        feat_df, feat_df, label_df, companies, derived_df=derived_df
    )

    gat_dates = pd.to_datetime(label_df["date"].dropna())
    n_train, n_val = _date_split(gat_dates.reset_index(drop=True))
    print(f"\n[07b] 데이터: {len(y_gat)} 이벤트  {len(companies)} 노드  "
          f"{len(macro_cols)} 매크로  Train={n_train}  Val={n_val}")

    # ── baseline (h=5 default config) ─────────────────────────
    baseline_f1 = baseline_auc = None
    comp_path   = PROCESSED / "model_comparison_h5.csv"
    if not comp_path.exists():
        comp_path = PROCESSED / "model_comparison.csv"
    if comp_path.exists():
        comp_df   = pd.read_csv(comp_path)
        model_col = "모델" if "모델" in comp_df.columns else comp_df.columns[0]
        f1_col    = "F1-macro" if "F1-macro" in comp_df.columns else comp_df.columns[1]
        auc_col   = "ROC-AUC"  if "ROC-AUC"  in comp_df.columns else comp_df.columns[3]
        gat_row   = comp_df[comp_df[model_col].str.contains("GAT ★", na=False)]
        if not gat_row.empty:
            baseline_f1  = float(gat_row[f1_col].values[0])
            baseline_auc = float(gat_row[auc_col].values[0])
    print(f"[07b] baseline GAT (h5, default): F1={baseline_f1}  AUC={baseline_auc}")

    # ── 3종 config 순차 실행 ──────────────────────────────────
    results = {}
    for name, cfg in CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"[07b] {name}")
        print(f"      lr={cfg['lr']}  hidden={cfg['hidden']}  heads={cfg['heads']}  "
              f"dropout={cfg['dropout']}  epochs={cfg['epochs']}")
        if cfg.get("scheduler"):
            print(f"      scheduler=CosineAnnealingWarmRestarts T_0={cfg.get('T_0')}")
        print(f"{'='*60}")
        results[name] = run_gat_config(
            H_all, macro_all, y_gat, A, E, cfg, name, n_train, n_val
        )

    # ── 결과 요약 ─────────────────────────────────────────────
    print("\n" + "="*72)
    print("[07b] HP Sweep 결과 (with-edge GAT 3종 vs baseline)")
    print("="*72)
    print(f"{'Config':<28}{'F1-macro':>10}{'AUC':>10}{'Δ F1':>10}{'Active':>8}")
    print(f"{'baseline (default)':.<28}{(baseline_f1 or 0):>10.4f}"
          f"{(baseline_auc or 0):>10.4f}{'±0.0000':>10}{'?':>8}")
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<28}  ERROR")
            continue
        f1  = r.get("F1-macro", float("nan"))
        auc = r.get("ROC-AUC",  float("nan"))
        delta = (round(f1 - baseline_f1, 4) if baseline_f1 is not None
                 else float("nan"))
        act = r.get("active_attn_nodes", "?")
        print(f"{name:<28}{f1:>10.4f}{auc:>10.4f}{delta:>+10.4f}{str(act):>8}")

    # ── 최적 config 선정 (AUC 기준) ───────────────────────────
    valid = {k: v for k, v in results.items()
             if "error" not in v and "F1-macro" in v}

    if not valid:
        print("[07b] 유효한 결과 없음")
        sweep_result = {"error": "all configs failed", "all_results": results}
    else:
        best_name = max(valid.keys(), key=lambda k: valid[k].get("ROC-AUC", 0))
        best_f1   = valid[best_name].get("F1-macro", 0)
        best_auc  = valid[best_name].get("ROC-AUC",  0)
        print(f"\n[07b] 최적 config: {best_name}")
        print(f"      F1-macro: {best_f1:.4f}   AUC: {best_auc:.4f}")

        if best_auc >= 0.60 and best_f1 >= 0.35:
            verdict      = "목표 달성 — Path A 발표 가능"
            verdict_icon = "PATH_A"
        elif best_auc >= 0.55 or best_f1 >= 0.33:
            verdict      = "부분 개선 — Path C (하이브리드) 권장"
            verdict_icon = "PATH_C"
        else:
            verdict      = "유의미한 개선 없음 — Path B (솔직한 발견) 권장"
            verdict_icon = "PATH_B"

        print(f"[07b] 판정: {verdict}")

        sweep_result = {
            "best_config":  best_name,
            "best_f1":      round(best_f1,  4),
            "best_auc":     round(best_auc, 4),
            "baseline_f1":  baseline_f1,
            "baseline_auc": baseline_auc,
            "all_results":  results,
            "verdict":      verdict,
            "verdict_icon": verdict_icon,
        }

    out_path = PROCESSED / "gat_hp_sweep_result.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sweep_result, f, indent=2, ensure_ascii=False)
    print(f"[07b] gat_hp_sweep_result.json 저장 완료")
    return sweep_result


if __name__ == "__main__":
    run()
    print("[07b] 완료 → data/processed/gat_hp_sweep_result.json 확인")
