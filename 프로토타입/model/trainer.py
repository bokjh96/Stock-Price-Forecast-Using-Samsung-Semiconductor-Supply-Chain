from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data

from config import EVENTS, DATA_PATHS
from .gat_model import CITRASConfig, CITRASGATModel, ForwardResult, TemperatureScaling

from pipeline.feature_builder import build_snapshot
from pipeline.label_builder import build_labels
from pipeline.edge_builder import load_edges

__all__ = ["TRAIN_EVENTS", "TEST_EVENT", "TrainResult", "run"]


# ── 이벤트 분할 ───────────────────────────────────────────────────────────────

TRAIN_EVENTS: list[dict[str, str]] = [
    e for e in EVENTS if e["name"] != "엔캐리 급락"
]

TEST_EVENT: dict[str, str] = next(
    e for e in EVENTS if e["name"] == "엔캐리 급락"
)


# ── 모듈 레벨 손실 함수 ────────────────────────────────────────────────────────

_CE_LOSS    = nn.CrossEntropyLoss()
_HUBER_LOSS = nn.HuberLoss(delta=0.02)
# Huber ≈ 0.001 규모, CE ≈ 1.6 규모.
# _REG_SCALE 로 두 손실 차수를 맞춰 gradient 균형 유지.
_REG_SCALE  = 50.0


# ── 결과 타입 ─────────────────────────────────────────────────────────────────

@dataclass
class TrainResult:
    model:           CITRASGATModel
    train_losses:    list[float]
    test_loss:       float
    best_epoch:      int
    test_accuracy:   dict[str, float]  # {"t+1": 0.73, ...}
    test_confidence: dict[str, float]  # {"t+1": 0.82, ...}
    test_mae:        dict[str, float]  # {"t+1": 0.012, ...}
    test_f2:         dict[str, float]  # {"t+1": 0.68, ...}  macro F2 (β=2)
    temperature:     float = 1.0       # Temperature Scaling 보정값


# ── 내부 헬퍼 ─────────────────────────────────────────────────────────────────

class _EarlyStopping:
    """loss 개선 없으면 학습 중단, 최적 체크포인트 저장."""

    def __init__(self, patience: int, save_path: Path) -> None:
        self.patience    = patience
        self.save_path   = save_path
        self.best_loss:  float = float("inf")
        self.counter:    int   = 0
        self.best_epoch: int   = 0

    def __call__(self, loss: float, model: nn.Module, epoch: int) -> bool:
        if loss < self.best_loss - 1e-4:
            self.best_loss  = loss
            self.counter    = 0
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.save_path)
            return False
        self.counter += 1
        return self.counter >= self.patience


def _f2_score(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 3) -> float:
    """
    Macro F2-score (β=2 — recall 4배 가중).

    공급망 리스크 맥락: 하락을 놓치는 것(FN)이 보합을 하락으로 예측하는 것(FP)보다
    포트폴리오 손실이 크므로 recall 위주로 평가.
    """
    beta = 2.0
    scores: list[float] = []
    for c in range(num_classes):
        tp = float(((y_pred == c) & (y_true == c)).sum())
        fp = float(((y_pred == c) & (y_true != c)).sum())
        fn = float(((y_pred != c) & (y_true == c)).sum())
        p  = tp / (tp + fp + 1e-8)
        r  = tp / (tp + fn + 1e-8)
        scores.append((1 + beta ** 2) * p * r / (beta ** 2 * p + r + 1e-8))
    return float(np.mean(scores))


def _build_graph(
    event_name:        str,
    event_date:        str,
    node_feat_path:    Path,
    car_detailed_path: Path,
    edge_feat_path:    Path,
) -> tuple[Data, list[str]]:
    """
    이벤트 1개에 대한 PyG Data 객체 생성.

    Returns:
        (data, tickers)
        data.x       : [N, 10] float  — z-score 정규화 노드 피처
        data.y       : [N, 5]  long   — 방향 클래스 (0=하락, 1=보합, 2=상승)
        data.y_reg   : [N, 5]  float  — 실수 AR 값 (회귀 헤드용)
        data.edge_attr: [E, 4] float  — E01/E04/E06/E07
    """
    snapshot = build_snapshot(node_feat_path, event_date)
    tickers  = snapshot.features.index.tolist()

    labels = build_labels(car_detailed_path, event_name, tickers)
    edges  = load_edges(edge_feat_path)

    t2i = {ticker: idx for idx, ticker in enumerate(tickers)}

    src_list, tgt_list, ea_list = [], [], []
    for edge in edges:
        s = t2i.get(edge.source, -1)
        t = t2i.get(edge.target, -1)
        if s >= 0 and t >= 0:
            src_list.append(s)
            tgt_list.append(t)
            ea_list.append([
                edge.E01_spillover_weight,
                edge.E04_cap_ratio,
                edge.E06_rolling_corr_250,
                float(edge.E07_edge_type),
            ])

    return (
        Data(
            x          = torch.tensor(snapshot.features.values, dtype=torch.float),
            edge_index = torch.tensor([src_list, tgt_list],     dtype=torch.long),
            edge_attr  = torch.tensor(ea_list,                   dtype=torch.float),
            y          = torch.tensor(labels.labels.values,    dtype=torch.long),
            y_reg      = torch.tensor(labels.ar_values.values, dtype=torch.float),
            num_nodes  = len(tickers),
        ),
        tickers,
    )


def _combined_loss(
    result:     ForwardResult,
    y_cls:      Tensor,
    y_reg:      Tensor,
    lambda_cls: float,
) -> Tensor:
    """λ·CE + (1-λ)·Huber × REG_SCALE, 5개 horizon 평균."""
    ce  = torch.stack([_CE_LOSS(result.predictions[h],    y_cls[:, h]) for h in range(len(result.predictions))]).mean()
    reg = torch.stack([_HUBER_LOSS(result.regressions[h], y_reg[:, h]) for h in range(len(result.regressions))]).mean() * _REG_SCALE
    return lambda_cls * ce + (1.0 - lambda_cls) * reg


@torch.no_grad()
def _evaluate(
    model: CITRASGATModel,
    graph: Data,
) -> tuple[float, dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """
    Returns (loss, accuracy, confidence, mae, f2).

    accuracy:   top-1 클래스 정확도
    confidence: 평균 max softmax 확률
    mae:        평균 절대 AR 오차
    f2:         macro F2-score (β=2)
    """
    model.eval()
    result: ForwardResult = model(graph.x, graph.edge_index, graph.edge_attr)
    loss = _combined_loss(result, graph.y, graph.y_reg, model.cfg.lambda_cls).item()

    accuracy   : dict[str, float] = {}
    confidence : dict[str, float] = {}
    mae        : dict[str, float] = {}
    f2         : dict[str, float] = {}

    for h, (logits, reg) in enumerate(zip(result.predictions, result.regressions)):
        probs     = F.softmax(logits, dim=-1)
        predicted = probs.argmax(dim=-1)
        key = f"t+{h + 1}"
        accuracy[key]   = (predicted == graph.y[:, h]).float().mean().item()
        confidence[key] = probs.max(dim=-1).values.mean().item()
        mae[key]        = F.l1_loss(reg, graph.y_reg[:, h]).item()
        f2[key]         = _f2_score(
            graph.y[:, h].cpu().numpy(),
            predicted.cpu().numpy(),
            num_classes=model.cfg.num_classes,
        )

    return loss, accuracy, confidence, mae, f2


@torch.no_grad()
def _calibrate_temperature(
    model:        CITRASGATModel,
    train_graphs: Sequence[Data],
) -> TemperatureScaling:
    """
    학습 그래프로 in-sample Temperature Scaling 보정.
    훈련 데이터가 2개뿐이라 별도 validation set 분리가 불가한 상황에서,
    in-sample 보정으로 softmax 과신뢰를 완화.
    """
    model.eval()
    all_logits, all_labels = [], []
    for graph in train_graphs:
        result = model(graph.x, graph.edge_index, graph.edge_attr)
        for h in range(len(result.predictions)):
            all_logits.append(result.predictions[h])
            all_labels.append(graph.y[:, h])

    ts = TemperatureScaling()
    ts.calibrate(
        torch.cat(all_logits).detach(),
        torch.cat(all_labels).detach(),
    )
    return ts


# ── Public API ────────────────────────────────────────────────────────────────

def run(
    data_dir:       Path,
    checkpoint_dir: Path,
    cfg:            CITRASConfig | None = None,
) -> TrainResult:
    """
    삼성전자 공급망 CITRASGATModel 학습 및 평가.

    학습:   일본 수출규제(2019) + 우크라이나 전쟁(2022)
    테스트: 엔캐리 급락(2024) — out-of-sample

    Args:
        data_dir:       data/raw/ 디렉터리 경로
        checkpoint_dir: 체크포인트 저장 디렉터리
        cfg:            CITRASConfig. None이면 기본값 사용.

    Returns:
        TrainResult (모델, 손실 이력, 정확도, F2-score, Temperature)
    """
    cfg = cfg or CITRASConfig()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    node_feat_path    = data_dir / DATA_PATHS.node_features
    car_detailed_path = data_dir / DATA_PATHS.car_detailed
    edge_feat_path    = data_dir / DATA_PATHS.edge_features

    # ── 학습 그래프 구성 ──────────────────────────────────────────────────────
    train_graphs: list[Data] = []
    for ev in TRAIN_EVENTS:
        graph, _ = _build_graph(
            ev["name"], ev["date"],
            node_feat_path, car_detailed_path, edge_feat_path,
        )
        train_graphs.append(graph)
        print(f"  [train] {ev['name']}: nodes={graph.num_nodes}, edges={graph.edge_index.shape[1]}")

    # 실제 데이터 차원으로 cfg 동기화
    ref = train_graphs[0]
    cfg.node_feat_dim = ref.x.shape[1]
    cfg.edge_feat_dim = ref.edge_attr.shape[1]
    cfg.num_nodes     = ref.num_nodes

    # ── 모델·옵티마이저 초기화 ────────────────────────────────────────────────
    model     = CITRASGATModel(cfg)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=100, T_mult=2, eta_min=1e-5
    )

    save_path  = checkpoint_dir / "best_gat_train.pt"
    stopper    = _EarlyStopping(cfg.patience, save_path)
    train_losses: list[float] = []

    print(f"\n  CITRASGATModel — {sum(p.numel() for p in model.parameters()):,} params")
    print(f"  {cfg.epochs} epochs | patience={cfg.patience} | λ={cfg.lambda_cls}")

    # ── 학습 루프 ─────────────────────────────────────────────────────────────
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for graph in train_graphs:
            optimizer.zero_grad()
            result: ForwardResult = model(graph.x, graph.edge_index, graph.edge_attr)
            loss = _combined_loss(result, graph.y, graph.y_reg, cfg.lambda_cls)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_graphs)
        train_losses.append(avg_loss)
        scheduler.step(epoch)

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch:03d}/{cfg.epochs} | Loss={avg_loss:.4f}")

        if stopper(avg_loss, model, epoch):
            print(f"  Early stop at epoch {epoch}  (best={stopper.best_epoch}, loss={stopper.best_loss:.4f})")
            break

    # ── 최적 체크포인트 복원 ──────────────────────────────────────────────────
    if save_path.exists():
        model.load_state_dict(torch.load(save_path, weights_only=True))
        print(f"  Loaded best checkpoint (epoch {stopper.best_epoch})")

    # ── Temperature Scaling 보정 ──────────────────────────────────────────────
    ts = _calibrate_temperature(model, train_graphs)
    print(f"  Temperature Scaling: T={ts.temperature.item():.4f}")

    # ── 테스트 평가 (out-of-sample) ───────────────────────────────────────────
    test_graph, _ = _build_graph(
        TEST_EVENT["name"], TEST_EVENT["date"],
        node_feat_path, car_detailed_path, edge_feat_path,
    )
    test_loss, test_acc, test_conf, test_mae, test_f2 = _evaluate(model, test_graph)

    print(f"\n  [TEST] {TEST_EVENT['name']}  loss={test_loss:.4f}")
    print(f"  {'horizon':<8} {'accuracy':>10} {'confidence':>12} {'MAE(AR)':>10} {'F2':>8}")
    print(f"  {'-' * 54}")
    for h in test_acc:
        print(
            f"  {h:<8} {test_acc[h]:>9.1%}  {test_conf[h]:>10.1%}"
            f"  {test_mae[h]:>8.4f}  {test_f2[h]:>6.3f}"
            f"  {'█' * int(test_acc[h] * 20)}"
        )

    return TrainResult(
        model=model,
        train_losses=train_losses,
        test_loss=test_loss,
        best_epoch=stopper.best_epoch,
        test_accuracy=test_acc,
        test_confidence=test_conf,
        test_mae=test_mae,
        test_f2=test_f2,
        temperature=float(ts.temperature.item()),
    )
