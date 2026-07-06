# ============================================================
# Script : 07c_gat_embedding.py
# Input  : data/processed/granger_edges_expanded.json
# Output : data/processed/gat_embeddings.npy    (N × 32)
#          data/processed/gat_embeddings_meta.json
# Note   : PATCH v5 STEP 3-1
#          그래프 구조 기반 노드 임베딩 (비지도 링크 예측)
#          torch_geometric 없이 PyTorch 순수 구현
#          Stage 1 에서는 GAT attention 대신 GNN-style 메시지 패싱
#          Stage 2 에서 XGBoost 피처로 사용
# ============================================================

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
torch.manual_seed(42)
np.random.seed(42)

EMB_DIM  = 32
HIDDEN   = 64
EPOCHS   = 500
LR       = 5e-3
NEG_MULT = 3     # negative samples per positive edge


# ─────────────────────────────────────────────────────────────
# GNN 인코더 (메시지 패싱, no torch_geometric)
# ─────────────────────────────────────────────────────────────

class GNNEncoder(nn.Module):
    """
    2-layer GNN: z = W2 × ReLU(W1 × Aggregate(x, A))
    Aggregate = A_sym × X  (normalized adjacency)
    """

    def __init__(self, n_nodes: int, hidden: int, out_dim: int):
        super().__init__()
        self.W1 = nn.Linear(n_nodes,  hidden,  bias=True)
        self.W2 = nn.Linear(hidden,   out_dim, bias=True)
        self.bn = nn.BatchNorm1d(hidden)

    def forward(self, x: torch.Tensor, a_sym: torch.Tensor) -> torch.Tensor:
        h = a_sym @ x              # 이웃 집계 (N × n_nodes)
        h = F.relu(self.bn(self.W1(h)))
        return self.W2(h)          # (N, out_dim)

    def decode(self, z: torch.Tensor,
               src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        return (z[src] * z[dst]).sum(dim=-1)


# ─────────────────────────────────────────────────────────────
# 대칭 정규화 인접 행렬
# ─────────────────────────────────────────────────────────────

def sym_normalize(adj: torch.Tensor) -> torch.Tensor:
    deg = adj.sum(dim=1).clamp(min=1.0)
    d_inv_sqrt = torch.diag(deg.pow(-0.5))
    return d_inv_sqrt @ adj @ d_inv_sqrt


# ─────────────────────────────────────────────────────────────
# 음성 샘플링
# ─────────────────────────────────────────────────────────────

def negative_sample(n_nodes: int, pos_set: set, n: int) -> tuple:
    srcs, dsts = [], []
    attempts = 0
    while len(srcs) < n and attempts < n * 50:
        s = int(np.random.randint(0, n_nodes))
        d = int(np.random.randint(0, n_nodes))
        if s != d and (s, d) not in pos_set:
            srcs.append(s)
            dsts.append(d)
        attempts += 1
    return (torch.tensor(srcs, dtype=torch.long),
            torch.tensor(dsts, dtype=torch.long))


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    edges_data = json.loads((PROCESSED / "granger_edges_expanded.json").read_text("utf-8"))
    all_edges  = edges_data["edges_1hop"] + edges_data["edges_2hop"]

    nodes    = sorted({e["source"] for e in all_edges} | {e["target"] for e in all_edges})
    node_idx = {n: i for i, n in enumerate(nodes)}
    N        = len(nodes)
    print(f"[07c] 노드: {N}개  엣지: {len(all_edges)}개")

    # 인접 행렬 (자기루프 포함)
    adj = torch.eye(N)
    pos_set: set[tuple] = set()
    for e in all_edges:
        s, d = node_idx[e["source"]], node_idx[e["target"]]
        adj[s, d] = 1.0
        pos_set.add((s, d))

    a_sym = sym_normalize(adj)

    # 입력 피처: identity (구조만 학습)
    x = torch.eye(N)

    pos_src = torch.tensor([node_idx[e["source"]] for e in all_edges], dtype=torch.long)
    pos_dst = torch.tensor([node_idx[e["target"]] for e in all_edges], dtype=torch.long)

    model     = GNNEncoder(N, HIDDEN, EMB_DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_loss = float("inf")
    best_z    = None

    print(f"[07c] 링크 예측 학습 시작 ({EPOCHS} epoch) ...")
    for epoch in range(EPOCHS):
        model.train()
        z   = model(x, a_sym)

        neg_src, neg_dst = negative_sample(N, pos_set, len(all_edges) * NEG_MULT)
        pos_score = model.decode(z, pos_src, pos_dst)
        neg_score = model.decode(z, neg_src, neg_dst)

        scores = torch.cat([pos_score, neg_score])
        labels = torch.cat([torch.ones(len(pos_src)), torch.zeros(len(neg_src))])
        loss   = F.binary_cross_entropy_with_logits(scores, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_z    = z.detach().numpy().copy()

        if epoch % 100 == 0:
            print(f"[07c] epoch {epoch:4d}  loss={loss.item():.4f}  best={best_loss:.4f}")

    # 임베딩 품질 검증 (positive 엣지 vs negative 점수 분리)
    model.eval()
    with torch.no_grad():
        z_final = model(x, a_sym)
        pos_s = torch.sigmoid(model.decode(z_final, pos_src, pos_dst)).mean().item()
        neg_sr, neg_dr = negative_sample(N, pos_set, len(all_edges))
        neg_s = torch.sigmoid(model.decode(z_final, neg_sr, neg_dr)).mean().item()

    z_out = best_z if best_z is not None else z_final.detach().numpy()
    print(f"\n[07c] 임베딩 shape     : {z_out.shape}")
    print(f"[07c] 최적 loss        : {best_loss:.4f}")
    print(f"[07c] Positive score  (avg): {pos_s:.4f}")
    print(f"[07c] Negative score  (avg): {neg_s:.4f}")
    print(f"[07c] 분리도 (pos-neg)     : {pos_s - neg_s:+.4f}")

    np.save(PROCESSED / "gat_embeddings.npy", z_out)

    meta = {
        "node_to_idx":    node_idx,
        "idx_to_node":    {str(i): n for n, i in node_idx.items()},
        "num_nodes":      N,
        "embedding_dim":  EMB_DIM,
        "best_loss":      float(best_loss),
        "pos_score_avg":  float(pos_s),
        "neg_score_avg":  float(neg_s),
        "separation":     float(pos_s - neg_s),
    }
    with open(PROCESSED / "gat_embeddings_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[07c] gat_embeddings.npy, gat_embeddings_meta.json 저장 완료")
    return z_out, meta


if __name__ == "__main__":
    run()
    print("[07c] 완료 → data/processed/gat_embeddings.npy 확인")
