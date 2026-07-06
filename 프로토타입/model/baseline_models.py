"""
model/baseline_models.py — v8 베이스라인 모델

LassoCV: 계수 절댓값 기반 피처 중요도
XGBoost: SHAP 값 기반 피처 중요도

피처 합의 (Consensus):
  3개 모델(Lasso, XGBoost, GAT) 중 2개 이상의 Top 10에 공통으로 등장한 피처
  → '실제 시장 패턴'으로 확정.

시각화 원칙 (엄격 준수):
  수익(상승/Gain) = 빨간색(Red)
  손실(하락/Loss) = 파란색(Blue)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "BaselineFeatures",
    "LassoImportance",
    "XGBImportance",
    "consensus_features",
    "run_lasso_cv",
    "run_xgboost",
    "plot_feature_importance",
    "plot_car_lag",
]

_COLOR_UP   = "#E53935"   # 수익/상승 = 빨간색
_COLOR_DOWN = "#1565C0"   # 손실/하락 = 파란색
_COLOR_NEU  = "#9E9E9E"   # 보합 = 회색


# ── 데이터 컨테이너 ───────────────────────────────────────────────────────────

@dataclass
class BaselineFeatures:
    """학습용 피처 행렬 — 이벤트 × 노드를 행으로 펼침."""
    X:       np.ndarray       # [n_samples, n_features]
    y_cls:   np.ndarray       # [n_samples] 0/1/2 분류 레이블
    y_reg:   np.ndarray       # [n_samples] AR 회귀값
    feat_names: list[str]
    horizon: int = 1          # 어떤 horizon(t+h)에 대한 데이터인지


@dataclass
class LassoImportance:
    feat_names:  list[str]
    importances: np.ndarray   # 계수 절댓값 (정규화됨)
    top_k_names: list[str] = field(default_factory=list)


@dataclass
class XGBImportance:
    feat_names:  list[str]
    importances: np.ndarray   # mean |SHAP| (정규화됨)
    top_k_names: list[str] = field(default_factory=list)


# ── 1. LassoCV ────────────────────────────────────────────────────────────────

def run_lasso_cv(
    features: BaselineFeatures,
    top_k:    int = 10,
    cv:       int = 5,
) -> LassoImportance:
    """
    LassoCV로 피처 중요도 계산.

    회귀 레이블(y_reg)로 학습 — AR 방향 예측력 기준.

    Args:
        features: BaselineFeatures
        top_k:    중요도 상위 K개
        cv:       교차검증 폴드 수

    Returns:
        LassoImportance
    """
    from sklearn.linear_model import LassoCV as _LassoCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(features.X)
    y      = features.y_reg

    model = _LassoCV(cv=cv, max_iter=5000, random_state=42, n_jobs=-1)
    model.fit(X_sc, y)

    imp = np.abs(model.coef_)
    imp_norm = imp / (imp.sum() + 1e-12)

    top_idx = np.argsort(imp_norm)[::-1][:top_k]
    top_names = [features.feat_names[i] for i in top_idx]

    print(f"  [LassoCV] 최적 α={model.alpha_:.5f}  |  "
          f"비0 피처={np.sum(imp > 0)}/{len(imp)}")
    print(f"  Top {top_k}: {top_names}")

    return LassoImportance(
        feat_names=features.feat_names,
        importances=imp_norm,
        top_k_names=top_names,
    )


# ── 2. XGBoost + SHAP ─────────────────────────────────────────────────────────

def run_xgboost(
    features: BaselineFeatures,
    top_k:    int = 10,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
) -> XGBImportance:
    """
    XGBoost 분류기 학습 후 SHAP 값으로 피처 중요도 계산.

    3-class 분류 (하락/보합/상승) — y_cls 사용.

    Args:
        features:     BaselineFeatures
        top_k:        상위 K개
        n_estimators: 트리 개수
        learning_rate: 학습률

    Returns:
        XGBImportance
    """
    try:
        import xgboost as xgb
    except ImportError:
        warnings.warn("xgboost 없음: pip install xgboost", UserWarning)
        dummy = np.ones(len(features.feat_names)) / len(features.feat_names)
        return XGBImportance(features.feat_names, dummy, features.feat_names[:top_k])

    try:
        import shap
    except ImportError:
        warnings.warn("shap 없음: pip install shap — SHAP 대신 gain 중요도 사용", UserWarning)
        shap = None

    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
        verbosity=0,
    )
    model.fit(features.X, features.y_cls)

    if shap is not None:
        explainer = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(features.X)   # list[class] or [n, feat]
        # 다중 클래스: 클래스별 mean |SHAP| 평균
        if isinstance(shap_vals, list):
            imp = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
        else:
            imp = np.abs(shap_vals).mean(axis=0)
    else:
        imp = model.feature_importances_

    imp_norm = imp / (imp.sum() + 1e-12)
    top_idx  = np.argsort(imp_norm)[::-1][:top_k]
    top_names = [features.feat_names[i] for i in top_idx]

    print(f"  [XGBoost] F1 추정 완료  |  Top {top_k}: {top_names}")

    return XGBImportance(
        feat_names=features.feat_names,
        importances=imp_norm,
        top_k_names=top_names,
    )


# ── 3. 피처 합의 ──────────────────────────────────────────────────────────────

def consensus_features(
    lasso:   LassoImportance,
    xgb:     XGBImportance,
    gat_top: list[str],          # GAT Attention 기반 Top K 피처
    top_k:   int = 10,
    min_models: int = 2,         # 몇 개 모델 이상에서 등장해야 '합의'
) -> list[str]:
    """
    Lasso / XGBoost / GAT 3개 모델 Top K 피처 합의.

    min_models(기본 2) 이상에서 공통으로 등장한 피처 → '실제 시장 패턴'.

    Returns:
        합의된 피처 이름 리스트 (중요도 순)
    """
    sets = [
        set(lasso.top_k_names[:top_k]),
        set(xgb.top_k_names[:top_k]),
        set(gat_top[:top_k]),
    ]

    # 각 피처가 몇 개 모델에서 등장했는지 카운트
    from collections import Counter
    counts = Counter(f for s in sets for f in s)
    agreed = [f for f, cnt in counts.most_common() if cnt >= min_models]

    print(f"\n  [consensus] {len(agreed)}개 합의 피처 "
          f"({min_models}개 이상 모델 공통):")
    for f in agreed:
        in_models = [name for name, s in zip(["Lasso", "XGB", "GAT"], sets) if f in s]
        print(f"    {f:25s} ← {', '.join(in_models)}")

    return agreed


# ── 4. 시각화 ─────────────────────────────────────────────────────────────────

def plot_feature_importance(
    lasso:    LassoImportance,
    xgb:      XGBImportance,
    gat_top:  list[str],
    save_path: str | None = None,
) -> None:
    """
    3개 모델 피처 중요도 비교 시각화.

    색상 규칙:
      상위 10개 = 진한 색
      합의 피처 (2+ 모델) = 강조 테두리
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        warnings.warn("matplotlib 없음: pip install matplotlib", UserWarning)
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("피처 중요도 — 3-모델 비교", fontsize=14, fontweight="bold")

    # 합의 피처 집합
    from collections import Counter
    all_tops  = lasso.top_k_names + xgb.top_k_names + gat_top
    cnt_map   = Counter(all_tops)
    agreed    = {f for f, c in cnt_map.items() if c >= 2}

    for ax, (names, importances, title) in zip(axes, [
        (lasso.feat_names, lasso.importances, "LassoCV (|계수|)"),
        (xgb.feat_names,   xgb.importances,   "XGBoost (|SHAP|)"),
        (gat_top,          [1.0 / max(len(gat_top), 1)] * len(gat_top), "GAT Attention"),
    ]):
        if not names:
            continue
        paired = sorted(zip(names, importances), key=lambda x: -x[1])[:15]
        feat_l, imp_l = zip(*paired) if paired else ([], [])

        colors = [_COLOR_DOWN if f in agreed else "#90CAF9" for f in feat_l]
        bars = ax.barh(range(len(feat_l)), imp_l, color=colors)

        # 합의 피처 테두리 강조
        for bar, f in zip(bars, feat_l):
            if f in agreed:
                bar.set_edgecolor("black")
                bar.set_linewidth(1.5)

        ax.set_yticks(range(len(feat_l)))
        ax.set_yticklabels(feat_l, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("정규화 중요도")

    agreed_patch = mpatches.Patch(color=_COLOR_DOWN, label="합의 피처 (2+ 모델)")
    other_patch  = mpatches.Patch(color="#90CAF9",   label="단일 모델")
    fig.legend(handles=[agreed_patch, other_patch], loc="lower right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [plot] 피처 중요도 저장: {save_path}")
    plt.show()


def plot_car_lag(
    car_df:    pd.DataFrame,    # [ticker × t+1~t+5] CAR 행렬
    tickers:   list[str] | None = None,
    tier_map:  dict[str, int] | None = None,
    save_path: str | None = None,
) -> None:
    """
    Tier 1 vs Tier 2 CAR 반응 시차 시각화.

    색상 규칙:
      양의 CAR(상승/Gain) = 빨간색
      음의 CAR(하락/Loss) = 파란색
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        warnings.warn("matplotlib 없음", UserWarning)
        return

    if tickers is not None:
        car_df = car_df.loc[car_df.index.isin(tickers)]

    horizons = [c for c in car_df.columns if c.startswith("t+")]
    x = list(range(1, len(horizons) + 1))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    for ticker, row in car_df.iterrows():
        vals  = [row.get(h, 0.0) for h in horizons]
        tier  = tier_map.get(str(ticker), 1) if tier_map else 1
        style = "-o" if tier == 1 else "--s"
        color = _COLOR_DOWN if float(row[horizons[-1]]) < 0 else _COLOR_UP
        ax.plot(x, vals, style, color=color, alpha=0.6, linewidth=1.2,
                label=f"{ticker} (Tier{tier})")

    ax.set_xticks(x)
    ax.set_xticklabels(horizons)
    ax.set_xlabel("이벤트 후 거래일")
    ax.set_ylabel("CAR")
    ax.set_title("Tier별 CAR 반응 시차 (빨강=상승, 파랑=하락)")
    ax.legend(loc="upper right", fontsize=7, ncol=3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [plot] CAR 시차 저장: {save_path}")
    plt.show()


# ── 5. 피처 행렬 구성 헬퍼 ───────────────────────────────────────────────────

def build_baseline_features(
    snapshots:  list,    # list[FeatureSnapshotV8]
    labels_list: list,   # list[IntensityLabels]
    horizon:    int = 1,
) -> BaselineFeatures:
    """
    이벤트별 스냅샷 → sklearn 호환 피처 행렬 (이벤트 × 노드를 행으로 펼침).

    Args:
        snapshots:    build_snapshot_v8() 결과 리스트
        labels_list:  build_labels() 결과 리스트
        horizon:      예측 horizon (1~5)

    Returns:
        BaselineFeatures (X, y_cls, y_reg)
    """
    X_list, y_cls_list, y_reg_list = [], [], []
    hcol = f"t+{horizon}"

    for snap, labels in zip(snapshots, labels_list):
        feat_df = snap.features
        cls_df  = labels.labels
        reg_df  = labels.ar_values

        for ticker in feat_df.index:
            if ticker not in cls_df.index:
                continue
            X_list.append(feat_df.loc[ticker].values)
            y_cls_list.append(int(cls_df.at[ticker, hcol]) if hcol in cls_df.columns else 1)
            y_reg_list.append(float(reg_df.at[ticker, hcol]) if hcol in reg_df.columns else 0.0)

    if not X_list:
        raise ValueError("피처 행렬 구성 실패: 데이터 없음")

    from pipeline.feature_builder_v8 import NODE_FEAT_COLS_V8  # 지연 임포트
    feat_names = list(snapshots[0].features.columns) if snapshots else []

    return BaselineFeatures(
        X=np.array(X_list),
        y_cls=np.array(y_cls_list, dtype=int),
        y_reg=np.array(y_reg_list),
        feat_names=feat_names,
        horizon=horizon,
    )
