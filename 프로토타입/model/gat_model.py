from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GATConv

__all__ = [
    "CITRASConfig", "AttentionOutput", "ForwardResult", "MCResult",
    "EdgeEncoder", "GATLayer", "GATBackbone", "HorizonDualHead",
    "TemperatureScaling", "CITRASGATModel",
]


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class CITRASConfig:
    """
    v3 하이퍼파라미터 단일 진실 원천 (Single Source of Truth).

    gat_heads:  레이어별 어텐션 헤드 수 (layer1, layer2, layer3 순).
                마지막 레이어는 heads=1 (단일 헤드 → hidden_dim 크기 임베딩).
    lambda_cls: Combined loss 비율. λ·CE + (1-λ)·Huber 에서 CE 비중.
    edge_feat_dim: 4 = E01/E04/E06/E07 (E02 제거됨 — 항상 1.0, 변별력 없음).
    mc_samples: MC Dropout 불확실성 추정을 위한 포워드 패스 횟수.
    """
    # Graph structure
    num_nodes:     int = 30          # 삼성전자 + 29개 협력사
    node_feat_dim: int = 10          # 외국인순매수_Z 제거 (11→10)
    edge_feat_dim: int = 4           # E02 제거 (5→4): E01, E04, E06, E07

    # GAT backbone — (layer1_heads, layer2_heads, layer3_heads)
    hidden_dim: int = 64
    gat_heads:  tuple = field(default_factory=lambda: (4, 4, 1))

    # Prediction heads
    num_horizons: int = 5   # t+1 … t+5
    num_classes:  int = 3   # 하락(0) / 보합(1) / 상승(2)

    # Training
    dropout:       float = 0.3
    learning_rate: float = 1e-3
    weight_decay:  float = 1e-4
    epochs:        int   = 300
    patience:      int   = 30
    lambda_cls:    float = 0.7   # λ·CrossEntropy + (1-λ)·Huber 손실 비중

    # Uncertainty estimation
    mc_samples:    int   = 50    # MC Dropout 포워드 패스 수


# ── Output containers ─────────────────────────────────────────────────────────

class AttentionOutput(NamedTuple):
    edge_index: Tensor  # [2, E+self_loops]
    alpha:      Tensor  # [E+self_loops, heads]


class ForwardResult(NamedTuple):
    predictions: list[Tensor]          # len=5; each [N, num_classes] — CE 분류 로짓
    regressions: list[Tensor]          # len=5; each [N]              — AR 회귀 예측값
    attentions:  list[AttentionOutput]  # len=3 (GAT 레이어별)


class MCResult(NamedTuple):
    """MC Dropout 불확실성 추정 결과 (n_samples 회 포워드 패스 집계)."""
    mean_probs:    list[Tensor]  # len=5; each [N, num_classes] — 평균 확률
    pred_entropy:  list[Tensor]  # len=5; each [N]              — 예측 엔트로피 (불확실성)
    mean_reg:      list[Tensor]  # len=5; each [N]              — 평균 AR 예측
    std_reg:       list[Tensor]  # len=5; each [N]              — AR 표준편차


# ── Sub-modules ───────────────────────────────────────────────────────────────

class EdgeEncoder(nn.Module):
    """Compress edge features (E01/E04/E06/E07) to a single scalar for GATConv."""

    def __init__(self, in_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ELU(),
            nn.Linear(16, 1),
        )
        self._init_weights()

    def forward(self, edge_attr: Tensor) -> Tensor:
        return self.net(edge_attr)  # [E, 1]

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


class GATLayer(nn.Module):
    """Single GAT layer: GATConv → LayerNorm → ELU → Dropout."""

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        heads:        int,
        concat:       bool,
        dropout:      float,
    ) -> None:
        super().__init__()
        self.conv = GATConv(
            in_channels=in_channels,
            out_channels=out_channels,
            heads=heads,
            concat=concat,
            dropout=dropout,
            edge_dim=1,
        )
        bn_dim = out_channels * heads if concat else out_channels
        # LayerNorm: 노드별 정규화 — N=11~29 소규모 그래프에서 BatchNorm보다 안정적
        self.norm    = nn.LayerNorm(bn_dim)
        self.dropout = dropout

    def forward(
        self,
        x:                Tensor,
        edge_index:       Tensor,
        edge_attr:        Tensor,
        return_attention: bool = False,
    ) -> tuple[Tensor, AttentionOutput | None]:
        if return_attention:
            x, (ei, alpha) = self.conv(
                x, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            attn = AttentionOutput(
                edge_index=ei.detach().cpu(),
                alpha=alpha.detach().cpu(),
            )
        else:
            x    = self.conv(x, edge_index, edge_attr=edge_attr)
            attn = None

        x = self.norm(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x, attn


class GATBackbone(nn.Module):
    """Three stacked GAT layers producing node embeddings of size hidden_dim."""

    def __init__(self, cfg: CITRASConfig) -> None:
        super().__init__()
        h0, h1, h2 = cfg.gat_heads
        self.layer1 = GATLayer(cfg.node_feat_dim,   cfg.hidden_dim, h0, concat=True,  dropout=cfg.dropout)
        self.layer2 = GATLayer(cfg.hidden_dim * h0, cfg.hidden_dim, h1, concat=True,  dropout=cfg.dropout)
        self.layer3 = GATLayer(cfg.hidden_dim * h1, cfg.hidden_dim, h2, concat=False, dropout=cfg.dropout)

    def forward(
        self,
        x:          Tensor,
        edge_index: Tensor,
        edge_attr:  Tensor,
    ) -> tuple[Tensor, list[AttentionOutput]]:
        x, attn1 = self.layer1(x, edge_index, edge_attr, return_attention=True)
        x, attn2 = self.layer2(x, edge_index, edge_attr, return_attention=True)
        x, attn3 = self.layer3(x, edge_index, edge_attr, return_attention=True)
        return x, [attn1, attn2, attn3]  # x: [num_nodes, hidden_dim]


class HorizonDualHead(nn.Module):
    """
    Per-horizon dual output head.

    Classification branch (3 classes):
        하락(0) / 보합(1) / 상승(2)
        목적함수: CrossEntropyLoss (lambda_cls 비중)

    Regression branch (1 scalar):
        AR 실수값 직접 예측 — magnitude 정밀도 향상
        목적함수: HuberLoss(delta=0.02)  (1-lambda_cls 비중)

    두 목적함수는 trainer._combined_loss() 에서 λ 가중 합산.
    """

    def __init__(self, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )
        self.reg_head = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )
        self._init_weights()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.cls_head(x), self.reg_head(x).squeeze(-1)  # [N, C], [N]

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


class TemperatureScaling(nn.Module):
    """
    Post-hoc 확률 보정 — Temperature Scaling (Guo et al. 2017).

    단일 스칼라 T로 logit을 나눠 softmax 확률을 보정.
      T > 1: 확률을 분산 → 과신뢰(overconfident) 모델 교정
      T < 1: 확률을 집중 → 과소신뢰(underconfident) 모델 교정

    학습 방법:
      calibrate(logits, labels): NLL 최소화로 최적 T 탐색 (LBFGS)

    사용 방법:
      ts = TemperatureScaling()
      ts.calibrate(train_logits, train_labels)  # 학습 그래프로 in-sample 보정
      calibrated_logits = ts(raw_logits)        # 테스트 시 적용
    """

    def __init__(self) -> None:
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits: Tensor) -> Tensor:
        return logits / self.temperature.clamp(min=0.05)

    def calibrate(self, logits: Tensor, labels: Tensor, max_iter: int = 50) -> float:
        """
        NLL 최소화로 Temperature 파라미터 학습.

        Args:
            logits: [N, num_classes] — 보정 전 로짓
            labels: [N] long        — 실제 클래스
            max_iter: LBFGS 최대 반복 횟수

        Returns:
            최적 temperature 값
        """
        nll = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], max_iter=max_iter, lr=0.01)

        def _closure():
            optimizer.zero_grad()
            loss = nll(self(logits), labels)
            loss.backward()
            return loss

        optimizer.step(_closure)
        return float(self.temperature.item())


# ── Context manager for MC Dropout ───────────────────────────────────────────

@contextlib.contextmanager
def _mc_dropout_mode(model: nn.Module):
    """
    MC Dropout 모드: eval 상태에서 Dropout만 활성화.

    LayerNorm은 eval 모드에서도 동일하게 작동하므로 영향 없음.
    Dropout만 training=True로 유지하여 stochastic forward pass 구현.
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    try:
        yield
    finally:
        model.eval()


# ── Main model ────────────────────────────────────────────────────────────────

class CITRASGATModel(nn.Module):
    """
    CITRAS v3 Graph Attention Network — Dual-output supply-chain risk model.

    Forward input:
        x          [num_nodes, node_feat_dim]  — z-scored node features
        edge_index [2, num_edges]              — COO edge connectivity
        edge_attr  [num_edges, edge_feat_dim]  — E01/E04/E06/E07

    Forward output (ForwardResult):
        predictions  list[5], each [N, num_classes] — CE logits
        regressions  list[5], each [N]              — AR 회귀값
        attentions   list[3] AttentionOutput

    Uncertainty output (mc_forward → MCResult):
        mean_probs   list[5] — MC Dropout 평균 확률
        pred_entropy list[5] — 예측 엔트로피 (높을수록 불확실)
        mean_reg     list[5] — 평균 AR 예측
        std_reg      list[5] — AR 예측 표준편차 (알레아토릭 + 에피스테믹)
    """

    def __init__(self, cfg: CITRASConfig) -> None:
        super().__init__()
        self.cfg           = cfg
        self.edge_encoder  = EdgeEncoder(cfg.edge_feat_dim)
        self.backbone      = GATBackbone(cfg)
        self.horizon_heads = nn.ModuleList(
            [HorizonDualHead(cfg.hidden_dim, cfg.num_classes, cfg.dropout)
             for _ in range(cfg.num_horizons)]
        )

    def forward(
        self,
        x:          Tensor,
        edge_index: Tensor,
        edge_attr:  Tensor,
    ) -> ForwardResult:
        e               = self.edge_encoder(edge_attr)             # [E, 1]
        emb, attentions = self.backbone(x, edge_index, e)          # [N, hidden_dim]
        cls_list, reg_list = [], []
        for head in self.horizon_heads:
            cls_logits, reg_val = head(emb)
            cls_list.append(cls_logits)
            reg_list.append(reg_val)
        return ForwardResult(
            predictions=cls_list,
            regressions=reg_list,
            attentions=attentions,
        )

    @torch.no_grad()
    def mc_forward(
        self,
        x:          Tensor,
        edge_index: Tensor,
        edge_attr:  Tensor,
        n_samples:  int | None = None,
    ) -> MCResult:
        """
        MC Dropout 불확실성 추정.

        n_samples 회 stochastic forward pass → 평균/분산 집계.
        확신도 필터링: pred_entropy 가 낮은 노드만 신뢰하여 정밀도↑.

        Args:
            n_samples: MC 샘플 수. None이면 cfg.mc_samples 사용.

        Returns:
            MCResult with mean probabilities, predictive entropy,
            mean AR regression, and AR standard deviation.
        """
        n = n_samples or self.cfg.mc_samples
        all_probs: list[list[Tensor]] = [[] for _ in range(self.cfg.num_horizons)]
        all_regs:  list[list[Tensor]] = [[] for _ in range(self.cfg.num_horizons)]

        with _mc_dropout_mode(self):
            for _ in range(n):
                result = self(x, edge_index, edge_attr)
                for h in range(self.cfg.num_horizons):
                    all_probs[h].append(F.softmax(result.predictions[h], dim=-1))
                    all_regs[h].append(result.regressions[h])

        mean_probs:   list[Tensor] = []
        pred_entropy: list[Tensor] = []
        mean_reg:     list[Tensor] = []
        std_reg:      list[Tensor] = []

        for h in range(self.cfg.num_horizons):
            probs_stacked = torch.stack(all_probs[h])   # [n, N, C]
            regs_stacked  = torch.stack(all_regs[h])    # [n, N]

            mp = probs_stacked.mean(dim=0)               # [N, C]
            # 예측 엔트로피: -Σ p·log(p) — 높을수록 불확실 (최대 log(3) ≈ 1.099)
            entropy = -(mp * (mp + 1e-8).log()).sum(dim=-1)

            mean_probs.append(mp)
            pred_entropy.append(entropy)
            mean_reg.append(regs_stacked.mean(dim=0))
            std_reg.append(regs_stacked.std(dim=0))

        return MCResult(
            mean_probs=mean_probs,
            pred_entropy=pred_entropy,
            mean_reg=mean_reg,
            std_reg=std_reg,
        )
