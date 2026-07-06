"""
model/trainer_v8.py — v8 전체 훈련 파이프라인 (Bottom-up 설계)

Bottom-up 핵심:
  Tier 2(하위 협력사) 또는 공급 충격 지표가 먼저 이상 신호를 보내고,
  Tier 1과 삼성전자가 시차를 두고 반응하는 경로를 추적한다.
  예측 대상(레이블) = 삼성전자(005930) 주가 방향만.
  협력사는 입력 노드이며, 삼성전자는 그래프 출력 노드다.

그래프 정보 흐름:
  Tier 2 신호 → Tier 1 → Samsung (GAT 메시지 패싱 방향)

PHASE 순서:
  1. 데이터 수집 (collect_all)
  2. 이벤트 감지·검증 (build_event_set) — 공급망 하단 트리거
  3. 피처·엣지 스냅샷 구성 (build_snapshot_v8, build_edges_v8)
  4. 베이스라인 학습 (LassoCV + XGBoost)
  5. GAT 학습 — 손실 = 삼성 노드만
  6. 피처 합의 (consensus_features) — 삼성 예측에 기여한 피처
  7. Temperature Scaling 보정
  8. 테스트 세트 최종 평가 (LOCK_TEST = False 시 단 1회)

LOCK_TEST = True (기본):
  config.TEST_CUTOFF 이후 데이터 완전 차단.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data

import pandas as pd

from config import (
    EVENTS, TICKER_LIST,
    NODE_FEAT_COLS_V8, EDGE_FEAT_COLS_V8,
    DATA_PATHS_V8, LOCK_TEST,
)
from pipeline.data_collector import collect_all
from pipeline.feature_builder_v8 import build_snapshot_v8, FeatureSnapshotV8
from pipeline.label_builder import build_labels, IntensityLabels
from pipeline.edge_builder_v8 import build_edges_v8
from pipeline.event_detector import build_event_set
from model.gat_model import (
    CITRASConfig, CITRASGATModel,
    ForwardResult, TemperatureScaling,
)
from model.baseline_models import (
    build_baseline_features,
    run_lasso_cv, run_xgboost, consensus_features,
    LassoImportance, XGBImportance,
)

__all__ = ["TrainResultV8", "run_v8", "TRAIN_EVENTS_V8", "TEST_EVENT_V8"]


# ── 이벤트 분할 ───────────────────────────────────────────────────────────────

TRAIN_EVENTS_V8: list[dict] = [e for e in EVENTS if e["name"] != "엔캐리 급락"]
TEST_EVENT_V8:   dict       = next(e for e in EVENTS if e["name"] == "엔캐리 급락")

# Bottom-up: 삼성전자가 그래프의 예측 대상 노드
# TICKER_LIST[0] = "005930" (삼성전자가 첫 번째)
SAMSUNG_IDX: int = TICKER_LIST.index("005930")

_CE    = nn.CrossEntropyLoss()
_HUBER = nn.HuberLoss(delta=0.02)
_REG_SCALE = 50.0


# ── 결과 컨테이너 ─────────────────────────────────────────────────────────────

@dataclass
class TrainResultV8:
    """v8 훈련 전체 결과."""
    # 모델
    model:         CITRASGATModel
    train_losses:  list[float]
    best_epoch:    int
    temperature:   float

    # GAT 평가 (out-of-sample)
    test_loss:       float
    test_accuracy:   dict[str, float]
    test_confidence: dict[str, float]
    test_mae:        dict[str, float]
    test_f2:         dict[str, float]

    # 베이스라인 결과
    lasso:     LassoImportance | None = None
    xgb:       XGBImportance   | None = None
    consensus: list[str]              = field(default_factory=list)

    # 설정
    node_feat_dim: int  = len(NODE_FEAT_COLS_V8)
    edge_feat_dim: int  = len(EDGE_FEAT_COLS_V8)
    locked:        bool = LOCK_TEST


# ── 메인 API ──────────────────────────────────────────────────────────────────

def run_v8(
    data_dir:       Path,
    checkpoint_dir: Path,
    cfg:            CITRASConfig | None = None,
    *,
    use_cache:      bool = True,
    run_baselines:  bool = True,
    horizon_for_baseline: int = 1,
) -> TrainResultV8:
    """
    v8 전체 파이프라인 실행.

    Args:
        data_dir:       data/raw/ 디렉터리
        checkpoint_dir: 체크포인트 저장 경로
        cfg:            CITRASConfig. None이면 v8 기본값 사용.
        use_cache:      True면 기존 캐시 CSV 우선 사용
        run_baselines:  LassoCV + XGBoost 실행 여부
        horizon_for_baseline: 베이스라인의 예측 horizon

    Returns:
        TrainResultV8
    """
    if LOCK_TEST:
        print("\n  ⚠  LOCK_TEST = True — 테스트 세트 잠금 중 (config.TEST_CUTOFF 이후 데이터 차단)")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # ── PHASE 1: 데이터 수집 ─────────────────────────────────────────────────
    print("\n== PHASE 1: 데이터 수집 ==")
    bundle = collect_all(data_dir, use_cache=use_cache)

    # ── PHASE 2: 이벤트 감지·검증 ───────────────────────────────────────────
    print("\n== PHASE 2: 이벤트 감지·검증 ==")
    car_path = data_dir / DATA_PATHS_V8.car_detailed
    car_df   = _load_car_df(car_path)

    train_vrs, test_vrs = build_event_set(
        node_raw=bundle.node_raw,
        macro_df=bundle.macro,
        car_detailed_df=car_df,
        predefined_events=EVENTS,   # 기존 정의 이벤트 사용 (자동 감지 옵션 가능)
        validate=True,
    )

    # ── PHASE 3: 그래프 구성 ─────────────────────────────────────────────────
    print("\n== PHASE 3: 그래프 구성 ==")
    train_graphs: list[Data] = []
    train_snapshots:  list[FeatureSnapshotV8] = []
    train_labels_list: list[IntensityLabels]  = []

    for ev in TRAIN_EVENTS_V8:
        snap, labels, graph = _build_graph_v8(
            ev, bundle, data_dir, TICKER_LIST
        )
        train_graphs.append(graph)
        train_snapshots.append(snap)
        train_labels_list.append(labels)
        print(f"  [train] {ev['name']}: nodes={graph.num_nodes}, edges={graph.edge_index.shape[1]}")

    # cfg 동기화
    cfg = cfg or CITRASConfig()
    ref = train_graphs[0]
    cfg.node_feat_dim = ref.x.shape[1]
    cfg.edge_feat_dim = ref.edge_attr.shape[1]
    cfg.num_nodes     = ref.num_nodes

    # ── PHASE 4: 베이스라인 학습 ─────────────────────────────────────────────
    lasso_imp: LassoImportance | None = None
    xgb_imp:   XGBImportance   | None = None
    agreed:    list[str]              = []

    if run_baselines and len(train_snapshots) > 0:
        print("\n== PHASE 4: 베이스라인 학습 ==")
        baseline_feat = build_baseline_features(
            train_snapshots, train_labels_list, horizon=horizon_for_baseline
        )
        lasso_imp = run_lasso_cv(baseline_feat)
        xgb_imp   = run_xgboost(baseline_feat)

    # ── PHASE 5: GAT 학습 ─────────────────────────────────────────────────────
    print("\n== PHASE 5: GAT 학습 ==")
    model, train_losses, best_epoch = _train_gat(
        train_graphs, cfg, checkpoint_dir
    )

    # ── PHASE 5b: Temperature Scaling 보정 ───────────────────────────────────
    ts = _calibrate_temperature(model, train_graphs)
    print(f"  Temperature Scaling: T={ts.temperature.item():.4f}")

    # ── PHASE 6: 피처 합의 ───────────────────────────────────────────────────
    if lasso_imp is not None and xgb_imp is not None:
        gat_top = _gat_top_features(model, train_graphs[0], NODE_FEAT_COLS_V8)
        agreed  = consensus_features(lasso_imp, xgb_imp, gat_top)

    # ── PHASE 7: 테스트 평가 (out-of-sample) ──────────────────────────────────
    if not LOCK_TEST:
        print("\n== PHASE 7: 테스트 평가 ==")
        test_snap, test_labels, test_graph = _build_graph_v8(
            TEST_EVENT_V8, bundle, data_dir, TICKER_LIST
        )
        test_loss, test_acc, test_conf, test_mae, test_f2 = _evaluate(model, test_graph)
        _print_test_results(test_acc, test_conf, test_mae, test_f2)
    else:
        print("\n  [LOCKED] 테스트 평가 생략 (LOCK_TEST=True)")
        test_loss, test_acc, test_conf, test_mae, test_f2 = 0.0, {}, {}, {}, {}

    return TrainResultV8(
        model=model,
        train_losses=train_losses,
        best_epoch=best_epoch,
        temperature=float(ts.temperature.item()),
        test_loss=test_loss,
        test_accuracy=test_acc,
        test_confidence=test_conf,
        test_mae=test_mae,
        test_f2=test_f2,
        lasso=lasso_imp,
        xgb=xgb_imp,
        consensus=agreed,
        node_feat_dim=cfg.node_feat_dim,
        edge_feat_dim=cfg.edge_feat_dim,
        locked=LOCK_TEST,
    )


# ── 내부 헬퍼 ─────────────────────────────────────────────────────────────────

def _build_graph_v8(
    event:   dict,
    bundle,
    data_dir: Path,
    tickers: list[str],
) -> tuple[FeatureSnapshotV8, IntensityLabels, Data]:
    """이벤트 1개에 대한 v8 PyG Data 구성."""
    event_name = event["name"]
    event_date = event["date"]

    # 피처 스냅샷
    snap = build_snapshot_v8(bundle, event_date, tickers)

    # 레이블 (동적 τ(t) — vol_20d 삼성전자 기준)
    samsung_vol = snap.vol_20d_map.get("005930", 0.008)
    labels = build_labels(
        data_dir / DATA_PATHS_V8.car_detailed,
        event_name,
        tickers,
        market_vol=samsung_vol,
        threshold_k=1.0,
    )

    # 엣지 피처
    edges = build_edges_v8(
        node_raw_df=bundle.node_raw,
        as_of_date=event_date,
        data_dir=data_dir,
    )

    t2i     = {t: i for i, t in enumerate(tickers)}
    src_l, tgt_l, ea_l = [], [], []
    for e in edges:
        s = t2i.get(e.source, -1)
        t = t2i.get(e.target, -1)
        if s >= 0 and t >= 0:
            src_l.append(s)
            tgt_l.append(t)
            ea_l.append([e.sales_dep, e.corr_60d])

    # Bottom-up: 레이블 = 삼성전자(005930) 단일 노드만
    # 협력사는 입력 신호. 삼성전자가 최종 예측 대상.
    samsung_tk = "005930"
    if samsung_tk in labels.labels.index:
        sam_cls = labels.labels.loc[[samsung_tk]].values   # [1, 5]
        sam_reg = labels.ar_values.loc[[samsung_tk]].values # [1, 5]
    else:
        sam_cls = np.ones((1, 5), dtype=int)   # 데이터 없으면 보합(1)
        sam_reg = np.zeros((1, 5))
        warnings.warn(f"삼성전자({samsung_tk}) 레이블 없음. 보합(1)으로 대체.", UserWarning)

    graph = Data(
        x          = torch.tensor(snap.features.values, dtype=torch.float),
        edge_index = torch.tensor([src_l, tgt_l], dtype=torch.long),
        edge_attr  = torch.tensor(ea_l, dtype=torch.float),
        y          = torch.tensor(sam_cls, dtype=torch.long),   # [1, 5] 삼성만
        y_reg      = torch.tensor(sam_reg, dtype=torch.float),  # [1, 5] 삼성만
        num_nodes  = len(tickers),
    )
    return snap, labels, graph


def _combined_loss(result: ForwardResult, y_cls: Tensor, y_reg: Tensor, lam: float) -> Tensor:
    # Bottom-up: 손실은 삼성전자 노드(SAMSUNG_IDX)의 예측만 사용
    # result.predictions[h]: [num_nodes, 3]  →  [1, 3] 삼성 슬라이스
    # y_cls: [1, 5]  →  y_cls[:, h]: [1]
    sam = slice(SAMSUNG_IDX, SAMSUNG_IDX + 1)
    ce  = torch.stack([_CE(result.predictions[h][sam], y_cls[:, h]) for h in range(5)]).mean()
    reg = torch.stack([_HUBER(result.regressions[h][sam], y_reg[:, h]) for h in range(5)]).mean()
    return lam * ce + (1.0 - lam) * reg * _REG_SCALE


def _train_gat(
    train_graphs: list[Data],
    cfg:          CITRASConfig,
    checkpoint_dir: Path,
) -> tuple[CITRASGATModel, list[float], int]:
    """GAT 학습 루프 (EarlyStopping + CosineAnnealing)."""
    model     = CITRASGATModel(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=100, T_mult=2, eta_min=1e-5)

    save_path    = checkpoint_dir / "best_gat_v8.pt"
    best_loss    = float("inf")
    patience_cnt = 0
    best_epoch   = 0
    train_losses: list[float] = []

    print(f"  CITRASGATModel v8 — {sum(p.numel() for p in model.parameters()):,} params")
    print(f"  node_feat_dim={cfg.node_feat_dim}, edge_feat_dim={cfg.edge_feat_dim}")
    print(f"  {cfg.epochs} epochs | patience={cfg.patience}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for g in train_graphs:
            optimizer.zero_grad()
            result = model(g.x, g.edge_index, g.edge_attr)
            loss   = _combined_loss(result, g.y, g.y_reg, cfg.lambda_cls)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg = epoch_loss / len(train_graphs)
        train_losses.append(avg)
        scheduler.step(epoch)

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch:03d}/{cfg.epochs} | Loss={avg:.4f}")

        if avg < best_loss - 1e-4:
            best_loss  = avg
            best_epoch = epoch
            patience_cnt = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.patience:
                print(f"  EarlyStopping at epoch {epoch} (best={best_epoch})")
                break

    if save_path.exists():
        model.load_state_dict(torch.load(save_path, weights_only=True))
        print(f"  Best checkpoint 복원 (epoch {best_epoch}, loss={best_loss:.4f})")

    return model, train_losses, best_epoch


@torch.no_grad()
def _calibrate_temperature(model: CITRASGATModel, train_graphs: list[Data]) -> TemperatureScaling:
    # Bottom-up: 삼성전자 노드의 logit만 사용해 보정
    model.eval()
    sam = slice(SAMSUNG_IDX, SAMSUNG_IDX + 1)
    all_logits, all_labels = [], []
    for g in train_graphs:
        result = model(g.x, g.edge_index, g.edge_attr)
        for h in range(5):
            all_logits.append(result.predictions[h][sam])  # [1, 3]
            all_labels.append(g.y[:, h])                   # [1]
    ts = TemperatureScaling()
    ts.calibrate(torch.cat(all_logits).detach(), torch.cat(all_labels).detach())
    return ts


@torch.no_grad()
def _evaluate(
    model: CITRASGATModel,
    graph: Data,
) -> tuple[float, dict, dict, dict, dict]:
    """(loss, accuracy, confidence, mae, f2) 계산 — 삼성전자 노드만."""
    model.eval()
    result = model(graph.x, graph.edge_index, graph.edge_attr)
    loss   = _combined_loss(result, graph.y, graph.y_reg, model.cfg.lambda_cls).item()

    # Bottom-up: 삼성전자(SAMSUNG_IDX) 노드의 예측만 평가
    sam = slice(SAMSUNG_IDX, SAMSUNG_IDX + 1)
    acc, conf, mae, f2 = {}, {}, {}, {}
    for h, (logits, reg) in enumerate(zip(result.predictions, result.regressions)):
        sam_logits = logits[sam]                # [1, 3]
        sam_reg    = reg[sam]                   # [1]
        probs = F.softmax(sam_logits, dim=-1)
        pred  = probs.argmax(-1)                # [1]
        key   = f"t+{h + 1}"
        acc[key]  = (pred == graph.y[:, h]).float().mean().item()
        conf[key] = probs.max(-1).values.mean().item()
        mae[key]  = F.l1_loss(sam_reg, graph.y_reg[:, h]).item()
        f2[key]   = _f2(graph.y[:, h].cpu().numpy(), pred.cpu().numpy())

    return loss, acc, conf, mae, f2


def _f2(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int = 3) -> float:
    """Macro F2-score (β=2)."""
    beta = 2.0
    scores = []
    for c in range(n_cls):
        tp = float(((y_pred == c) & (y_true == c)).sum())
        fp = float(((y_pred == c) & (y_true != c)).sum())
        fn = float(((y_pred != c) & (y_true == c)).sum())
        p  = tp / (tp + fp + 1e-8)
        r  = tp / (tp + fn + 1e-8)
        scores.append((1 + beta ** 2) * p * r / (beta ** 2 * p + r + 1e-8))
    return float(np.mean(scores))


def _gat_top_features(
    model:       CITRASGATModel,
    graph:       Data,
    feat_names:  list[str],
    top_k:       int = 10,
) -> list[str]:
    """
    Bottom-up 피처 중요도 (Gradient × Input).

    삼성전자 노드의 t+1 예측 logit에 대한 전체 입력 피처의 gradient를 계산.
    → "어떤 협력사의 어떤 피처가 삼성전자 예측에 가장 영향을 주는가?"
    gradient는 모든 노드(30개)에 걸쳐 계산되므로 공급망 전파 경로가 반영된다.
    """
    model.eval()
    x = graph.x.clone().requires_grad_(True)

    result = model(x, graph.edge_index, graph.edge_attr)
    # Bottom-up: 삼성전자 노드의 t+1 예측만 스칼라화
    scalar = result.predictions[0][SAMSUNG_IDX].sum()
    scalar.backward()

    if x.grad is None:
        return feat_names[:top_k]

    # 전체 노드에 걸친 피처별 gradient 절댓값 합산
    # → 어떤 피처 차원이 삼성 예측에 전반적으로 기여했는지
    imp = x.grad.abs().sum(dim=0).detach().cpu().numpy()
    imp_norm = imp / (imp.sum() + 1e-12)
    top_idx  = np.argsort(imp_norm)[::-1][:top_k]
    return [feat_names[i] for i in top_idx if i < len(feat_names)]


def _load_car_df(path: Path) -> pd.DataFrame | None:
    try:
        import pandas as pd
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return None


def _print_test_results(acc, conf, mae, f2) -> None:
    print(f"\n  {'horizon':<8} {'accuracy':>10} {'confidence':>12} {'MAE(AR)':>10} {'F2':>8}")
    print(f"  {'-' * 52}")
    for h in sorted(acc):
        bar = "█" * int(acc[h] * 20)
        print(f"  {h:<8} {acc[h]:>9.1%}  {conf.get(h, 0):>10.1%}"
              f"  {mae.get(h, 0):>8.4f}  {f2.get(h, 0):>6.3f}  {bar}")
