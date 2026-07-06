# ============================================================
# Script : 07_feature_importance.py
# Input  : data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/labels.csv
#          data/processed/meta_df.pkl
#          data/processed/granger_edge_weights.json
# Output : data/processed/shap_values.csv
#          data/processed/lasso_coefs.csv
#          data/processed/feature_importance_summary.csv
#          data/processed/gat_attention_weights.json
#          data/processed/model_comparison.csv
#
# 모델 계층 (확정 - 임의 변경 금지):
#   Baseline 1 : Lasso       - 피처 선정용 / 성능 하한선
#   Baseline 2 : XGBoost     - SHAP 중요도 / 성능 비교군
#   Ablation   : GAT-NoEdge  - 엣지 기여 정량화
#   ★ 최종    : GAT          - 메인 예측 모델
#
# GAT attention 공식 (확정):
#   정상 GAT    : α_ij = softmax(LeakyReLU(a^T [W·h_i ∥ W·h_j ∥ W_e·e_ij]))
#   GAT-NoEdge  : α_ij = softmax(LeakyReLU(a^T [W·h_i ∥ W·h_j]))
# ============================================================

from __future__ import annotations

import io
import json
import sys
import warnings
from pathlib import Path

# Windows cp949 터미널에서 유니코드 출력 보장
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler, label_binarize

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
OUTPUTS   = Path(__file__).parent.parent / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")

TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15
TRAIN_END_DATE = pd.Timestamp("2024-01-01")   # Train: 2019-2023
VAL_END_DATE   = pd.Timestamp("2025-01-01")   # Val:   2024 / Test: 2025+


# ─────────────────────────────────────────────────────────────
# 공통 유틸
# ─────────────────────────────────────────────────────────────

def prepare_xy(
    feat_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    label_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """이벤트 날짜 t 기준 t-1 피처 추출 - Data Leakage 방지.
    Returns (X, y, event_dates) - 날짜 기반 분할을 위해 dates 반환.
    """
    label_df = label_df.copy()
    label_df["date"] = pd.to_datetime(label_df["date"])
    label_df = label_df.dropna(subset=["label"])
    all_feat = feat_df.join(derived_df, how="outer")

    X_rows, y_vals, dates = [], [], []
    for _, row in label_df.iterrows():
        idx = all_feat.index.get_indexer([row["date"]], method="pad")
        if idx[0] < 1:
            continue
        X_rows.append(all_feat.iloc[idx[0] - 1])
        y_vals.append(int(row["label"]))
        dates.append(row["date"])

    X = pd.DataFrame(X_rows).reset_index(drop=True)
    y = pd.Series(y_vals, name="label")

    # [Bottom-up 구조] leakage 차단 기준:
    #   차단: samsung_return, samsung_log_return (t=0 당일 삼성 수익률 — leakage)
    #   허용: samsung_return_lag1, samsung_volume_lag1 등 _lag 접미어 컬럼 (t-1 정보, 유효 입력)
    LEAK_COLS = {"samsung_return", "samsung_log_return"}
    leak_found = [c for c in X.columns
                  if c in LEAK_COLS
                  or (c.startswith("samsung") and not ("_lag" in c)
                      and c not in {"samsung_return_lag1", "samsung_volume_lag1",
                                    "foreign_net_buy_samsung_lag1"})]
    if leak_found:
        print(f"[07-PREP] ⚠️ leakage 컬럼 제거(t=0 당일): {leak_found}")
        X = X.drop(columns=leak_found)

    return X, y, pd.Series(dates, name="date")


def _date_split(event_dates: pd.Series) -> tuple[int, int]:
    """날짜 기준 순차 분할 (시계열 Leakage 방지).
    Train: 2019-2023 / Val: 2024 / Test: 2025+
    샘플 부족 시 비율 기반 폴백.
    """
    n_train = int((event_dates < TRAIN_END_DATE).sum())
    n_val   = int(((event_dates >= TRAIN_END_DATE) & (event_dates < VAL_END_DATE)).sum())
    if n_train < 10 or n_val < 5:
        n       = len(event_dates)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * VAL_RATIO)
        print(f"[WARN] 날짜 기준 분할 샘플 부족 (train={n_train}, val={n_val}) → 비율 기반 폴백")
    return n_train, n_val


def eval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """F1-macro, Weighted-F1, ROC-AUC (OvR), MCC."""
    f1_mac = float(f1_score(y_true, y_pred, average="macro",    zero_division=0))
    f1_wgt = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mcc    = float(matthews_corrcoef(y_true, y_pred))
    try:
        classes = sorted(np.unique(y_true))
        if len(classes) < 2:
            auc = float("nan")
        elif len(classes) == 2:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            y_bin = label_binarize(y_true, classes=[0, 1, 2])
            auc   = float(roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    return {
        "F1-macro"   : round(f1_mac, 4),
        "Weighted-F1": round(f1_wgt, 4),
        "ROC-AUC"    : round(auc,    4),
        "MCC"        : round(mcc,    4),
    }


def _time_split(n: int) -> tuple[int, int]:
    """비율 기반 (n_train, n_val) - GAT 내부 폴백용."""
    return int(n * TRAIN_RATIO), int(n * VAL_RATIO)


# ─────────────────────────────────────────────────────────────
# TASK 10: SHAP 피처 경제적 분류 (Economic Feature Classification)
# ─────────────────────────────────────────────────────────────

FEATURE_CATEGORIES: dict[str, str] = {
    "ret":   "수익률",
    "vol":   "거래량",
    "macro": "매크로",
    "spi":   "공급압력지수",
    "sdi":   "공급충격지수",
    "graph": "GAT임베딩",
    "other": "기타",
}

_MACRO_PREFIX = ("gsm", "vix", "usd_", "us10y", "copper", "short_ban")


def classify_feature_category(col: str) -> str:
    """피처 이름 → 경제적 분류 카테고리 코드."""
    if col.startswith(("t1_", "t2_")):
        return "ret"
    if col.startswith("sdi_"):
        return "sdi"
    if col == "spi" or col.startswith("spi_"):
        return "spi"
    if col in _MACRO_PREFIX or any(col.startswith(p) for p in _MACRO_PREFIX):
        return "macro"
    if "vol" in col or "volume" in col:
        return "vol"
    if col.startswith(("gat_", "emb_", "graph_")):
        return "graph"
    return "other"


def summarize_shap_by_category(shap_series: pd.Series) -> pd.DataFrame:
    """SHAP 중요도를 경제적 카테고리별로 집계."""
    df = shap_series.rename("shap").to_frame()
    df["category"] = df.index.map(classify_feature_category)

    rows = []
    for cat, group in df.groupby("category"):
        rows.append({
            "category":    cat,
            "label":       FEATURE_CATEGORIES.get(cat, cat),
            "mean_shap":   round(float(group["shap"].mean()), 6),
            "total_shap":  round(float(group["shap"].sum()),  6),
            "n_features":  len(group),
            "top_feature": group["shap"].idxmax(),
        })

    return (
        pd.DataFrame(rows)
        .sort_values("total_shap", ascending=False)
        .reset_index(drop=True)
    )


def summarize_tier2_shap(
    shap_series: pd.Series,
    meta_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tier2 기업별 SHAP 기여도 순위 (Bottom-up 인과 경로 해석)."""
    tier2_shap = shap_series[shap_series.index.str.startswith("t2_")].copy()
    if tier2_shap.empty:
        return pd.DataFrame()

    tier2_df = tier2_shap.rename("shap_importance").to_frame()
    tier2_df["종목코드"] = tier2_df.index.str.replace("t2_", "", regex=False)

    if meta_df is not None:
        name_col = next(
            (c for c in meta_df.columns if "명" in c or "name" in c.lower()),
            None,
        )
        code_col = next(
            (c for c in meta_df.columns if "코드" in c or "code" in c.lower()),
            None,
        )
        if name_col and code_col:
            code_to_name = meta_df.set_index(code_col)[name_col].to_dict()
            tier2_df["기업명"] = tier2_df["종목코드"].map(code_to_name).fillna("N/A")
        else:
            tier2_df["기업명"] = "N/A"
    else:
        tier2_df["기업명"] = "N/A"

    return (
        tier2_df[["종목코드", "기업명", "shap_importance"]]
        .sort_values("shap_importance", ascending=False)
        .reset_index(drop=True)
    )


# ─────────────────────────────────────────────────────────────
# Baseline 2: XGBoost + SHAP  (피처 선정용 / 성능 비교군)
# ─────────────────────────────────────────────────────────────

def run_xgboost(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame,   y_val: pd.Series,
) -> tuple[pd.Series, dict]:
    try:
        import xgboost as xgb
        import shap
    except ImportError:
        print("[07-XGB] xgboost/shap 미설치 - 건너뜀")
        return pd.Series(0.0, index=X_train.columns), {}

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        eval_metric="mlogloss", verbosity=0, random_state=42,
    )
    model.fit(X_train.fillna(0), y_train)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_val.fillna(0))
    if isinstance(shap_vals, list):
        # 구버전 SHAP: 클래스별 list[(n_samples, n_features)]
        importance = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
    elif np.ndim(shap_vals) == 3:
        # 신버전 SHAP: (n_samples, n_features, n_classes) - 샘플·클래스 축 평균
        importance = np.abs(shap_vals).mean(axis=(0, 2))
    else:
        # 이진/회귀: (n_samples, n_features)
        importance = np.abs(shap_vals).mean(axis=0)

    y_pred = model.predict(X_val.fillna(0))
    y_prob = model.predict_proba(X_val.fillna(0))
    return (
        pd.Series(importance, index=X_train.columns, name="xgb_shap"),
        eval_metrics(y_val.values, y_pred, y_prob),
    )


# ─────────────────────────────────────────────────────────────
# Baseline 1: Lasso  (피처 선정용 / 성능 하한선)
# ─────────────────────────────────────────────────────────────

def run_lasso(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame,   y_val: pd.Series,
) -> tuple[pd.Series, dict]:
    scaler   = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_train.fillna(0))
    X_va_s   = scaler.transform(X_val.fillna(0))
    y_bin_tr = (y_train == 2).astype(int)

    lasso = LassoCV(cv=5, max_iter=10000).fit(X_tr_s, y_bin_tr)
    importance = pd.Series(np.abs(lasso.coef_), index=X_train.columns, name="lasso_coef")

    prob_pos  = lasso.predict(X_va_s).clip(0, 1)
    y_pred    = (prob_pos > 0.5).astype(int) * 2
    y_prob    = np.column_stack([1 - prob_pos, np.zeros(len(prob_pos)), prob_pos])
    return importance, eval_metrics(y_val.values, y_pred, y_prob)


# ─────────────────────────────────────────────────────────────
# GAT 그래프 데이터 구성
# ─────────────────────────────────────────────────────────────

def _build_graph(
    edge_weights: dict,
    meta_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    인접 행렬 A (N×N), 엣지 피처 E (N×N×1), 정렬된 companies 반환.
    Samsung은 항상 인덱스 0.
    """
    companies = meta_df.dropna(subset=["종목코드"]).copy()
    samsung   = companies[companies["tier"] == 0]
    others    = companies[companies["tier"] != 0]
    companies = pd.concat([samsung, others], ignore_index=True)

    code_to_idx = {c: i for i, c in enumerate(companies["종목코드"])}
    N = len(companies)
    A      = np.zeros((N, N), dtype=np.float32)
    E_feat = np.zeros((N, N, 1), dtype=np.float32)

    raw_weights = {}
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

    # 엣지 가중치 [0,1] 정규화
    # inf 값 (p_corrected≈0) 차단 → log1p 변환 후 정규화 (NaN 방지)
    safe_w = {k: float(np.log1p(min(v, 1e6))) for k, v in raw_weights.items()}
    max_w  = max(safe_w.values(), default=1.0) or 1.0
    for (ci, ei), w in safe_w.items():
        E_feat[ci, ei, 0] = w / max_w

    return A, E_feat, companies


def _build_gat_dataset(
    returns_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    label_df: pd.DataFrame,
    companies: pd.DataFrame,
    derived_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    """
    이벤트별 (H, macro, y, event_types) 변환.
    H           : (n_events, N, 1)    - 각 기업 t-1 수익률
    macro       : (n_events, n_macro) - 글로벌/매크로 피처 t-1
    y           : (n_events,)
    event_types : (n_events,)         - 이벤트 유형 문자열
    """
    # feat_df 비주가 컬럼 (기존)
    feat_macro_cols = [
        c for c in feat_df.columns
        if not any(c.startswith(p) for p in ("t1_", "t2_", "vol_", "fb_", "ib_", "ss_"))
        and c != "samsung"
    ]
    # derived_df 매크로 컬럼 (gsm, spi 등) - PATCH C: 매크로 0개 문제 해결
    MACRO_PRIORITY = ['gsm', 'gsm_1', 'gsm_2', 'spi', 'vix_chg', 'usd_krw_chg',
                      'us10y_chg', 'copper_ret', 'short_ban']
    derived_macro_cols = []
    if derived_df is not None:
        derived_macro_cols = [c for c in MACRO_PRIORITY if c in derived_df.columns
                              and c not in feat_macro_cols]

    macro_cols = feat_macro_cols + derived_macro_cols
    print(f"[07-GAT-DBG] 매크로 피처 수: feat={len(feat_macro_cols)}, derived={len(derived_macro_cols)}, 합계={len(macro_cols)}")

    label_df = label_df.copy()
    label_df["date"] = pd.to_datetime(label_df["date"])

    H_list, macro_list, y_list, etype_list = [], [], [], []

    for _, row in label_df.iterrows():
        d = row["date"]
        if d not in returns_df.index:
            continue
        pos = returns_df.index.get_loc(d)
        if pos == 0:
            continue
        prev = returns_df.index[pos - 1]

        # 노드 피처: 각 기업 t-1 수익률 (스칼라)
        H = np.zeros((len(companies), 1), dtype=np.float32)
        for i, company in companies.iterrows():
            code = company["종목코드"]
            tier = company["tier"]
            col  = ("samsung"    if tier == 0
                    else f"t1_{code}" if tier == 1
                    else f"t2_{code}")
            val = returns_df[col].get(prev) if col in returns_df.columns else None
            if val is not None and not np.isnan(float(val)):
                H[i, 0] = float(val)

        # 매크로 피처: t-1 (feat_df + derived_df 통합)
        macro = np.zeros(len(macro_cols), dtype=np.float32)
        for mi, mc in enumerate(feat_macro_cols):
            if mc in feat_df.columns and prev in feat_df.index:
                v = feat_df.loc[prev, mc]
                if not (v is None or (isinstance(v, float) and np.isnan(v))):
                    macro[mi] = float(v)
        offset = len(feat_macro_cols)
        for mi, mc in enumerate(derived_macro_cols):
            if derived_df is not None and mc in derived_df.columns and prev in derived_df.index:
                v = derived_df.loc[prev, mc]
                if not (v is None or (isinstance(v, float) and np.isnan(v))):
                    macro[offset + mi] = float(v)

        H_list.append(H)
        macro_list.append(macro)
        y_list.append(int(row["label"]))
        etype_list.append(str(row.get("event_type", "")))

    return (
        np.stack(H_list),      # (n_events, N, 1)
        np.stack(macro_list),  # (n_events, n_macro)
        np.array(y_list),      # (n_events,)
        macro_cols,
        etype_list,            # (n_events,) 이벤트 유형
    )


# ─────────────────────────────────────────────────────────────
# ★ GAT / GAT-NoEdge  (PyTorch)
# ─────────────────────────────────────────────────────────────

def run_gat(
    H_all: np.ndarray,          # (n_events, N, 1)
    macro_all: np.ndarray,      # (n_events, n_macro)
    y_all: np.ndarray,          # (n_events,)
    A: np.ndarray,              # (N, N)
    E: np.ndarray,              # (N, N, 1)
    with_edge: bool,
    model_name: str,
    event_types: list[str] | None = None,
    n_train: int | None = None,  # 날짜 기반 분할값 (None 시 비율 폴백)
    n_val:   int | None = None,
) -> tuple[dict, dict]:
    """
    GAT (with_edge=True) 또는 GAT-NoEdge (with_edge=False) 학습·평가.

    attention 공식:
      GAT        : α_ij = softmax(LeakyReLU(a^T [W·h_i ∥ W·h_j ∥ W_e·e_ij]))
      GAT-NoEdge : α_ij = softmax(LeakyReLU(a^T [W·h_i ∥ W·h_j]))

    Returns: (metrics, top_attention_edges)
    """
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
    except ImportError:
        print(f"[07-{model_name}] torch 미설치 - 건너뜀")
        return {}, {}

    # ── 레이어 정의 ───────────────────────────────────────────
    class GATConv(nn.Module):
        """
        엣지 피처는 scalar attention bias로 처리 — 64차원 투영 대신
        learnable scalar 곱셈으로 수치 안정성 확보.
        """
        def __init__(self, in_dim: int, out_dim: int, edge_dim: int = 0):
            super().__init__()
            self.W        = nn.Linear(in_dim, out_dim, bias=False)
            self.edge_dim = edge_dim
            if edge_dim > 0:
                # 엣지 weight를 attention score에 더하는 learnable scalar
                self.w_edge = nn.Parameter(torch.ones(1) * 0.1)
            attn_in       = 2 * out_dim   # 엣지는 additive bias로 처리
            self.a        = nn.Linear(attn_in, 1, bias=False)
            self.leakyrelu = nn.LeakyReLU(negative_slope=0.2)

        def forward(
            self,
            H: "torch.Tensor",                    # (B, N, in_dim)
            adj: "torch.Tensor",                  # (N, N)
            E: "torch.Tensor | None" = None,      # (N, N, edge_dim)
        ) -> "tuple[torch.Tensor, torch.Tensor]":
            B, N, _ = H.size()
            Wh   = self.W(H)                                       # (B, N, out_dim)
            Wh_i = Wh.unsqueeze(2).expand(B, N, N, -1)
            Wh_j = Wh.unsqueeze(1).expand(B, N, N, -1)
            cat  = torch.cat([Wh_i, Wh_j], dim=-1)

            e = self.leakyrelu(self.a(cat)).squeeze(-1)            # (B, N, N)

            # 엣지 가중치를 attention score에 직접 합산 (scalar bias, 안정적)
            if self.edge_dim > 0 and E is not None:
                # w_edge를 [-1, 1]로 클램프해 발산 방지
                w = torch.clamp(self.w_edge, -1.0, 1.0)
                e_bias = E.squeeze(-1).unsqueeze(0) * w             # (1, N, N)
                e = e + e_bias

            mask  = (adj > 0).unsqueeze(0).expand(B, -1, -1)
            e     = e.masked_fill(~mask, float("-inf"))
            alpha = torch.softmax(e, dim=2)
            alpha = torch.nan_to_num(alpha, nan=0.0)

            H_new = torch.bmm(alpha, Wh)                           # (B, N, out_dim)
            return torch.relu(H_new), alpha

    class GATModel(nn.Module):
        HIDDEN = 32

        def __init__(self, node_in: int, macro_dim: int, edge_dim: int):
            super().__init__()
            self.gat1 = GATConv(node_in, self.HIDDEN,     edge_dim)
            self.gat2 = GATConv(self.HIDDEN, self.HIDDEN // 2, edge_dim)
            self.clf  = nn.Linear(self.HIDDEN // 2 + macro_dim, 3)

        def forward(
            self,
            H: torch.Tensor,
            adj: torch.Tensor,
            E: torch.Tensor | None,
            macro: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h1, _     = self.gat1(H, adj, E)
            h2, alpha = self.gat2(h1, adj, E)
            h_samsung = h2[:, 0, :]                                # Samsung = index 0
            logits    = self.clf(torch.cat([h_samsung, macro], dim=1))
            return logits, alpha

    # ── 하이퍼파라미터 설정 ──────────────────────────────────
    GAT_CONFIG = {
        'hidden_dim':   64,
        'lr':           5e-4,   # edge 포함 시 NaN 방지 위해 보수적 lr
        'weight_decay': 5e-4,
        'epochs':       200,
        'patience':     30,
        'dropout':      0.2,
    }

    # ── 데이터 텐서 변환 ─────────────────────────────────────
    n = len(y_all)
    if n_train is None or n_val is None:
        n_train, n_val = _time_split(n)
    if n_val == 0:
        print(f"[07-{model_name}] Validation 데이터 없음")
        return {}, {}

    H_t     = torch.tensor(H_all,     dtype=torch.float32)
    macro_t = torch.tensor(macro_all, dtype=torch.float32)
    y_t     = torch.tensor(y_all,     dtype=torch.long)
    adj_t   = torch.tensor(A,         dtype=torch.float32)
    E_t     = torch.tensor(E,         dtype=torch.float32) if with_edge else None

    H_tr,  macro_tr, y_tr = H_t[:n_train],              macro_t[:n_train],              y_t[:n_train]
    H_va,  macro_va, y_va = (H_t[n_train:n_train+n_val],
                              macro_t[n_train:n_train+n_val],
                              y_t[n_train:n_train+n_val])

    if len(torch.unique(y_tr)) < 2:
        print(f"[07-{model_name}] Train 클래스 수 부족")
        return {}, {}

    # ── 진단 로그 ────────────────────────────────────────────
    print(f"[07-GAT-DBG-{model_name}] H shape: {H_all.shape}  macro shape: {macro_all.shape}")
    y_tr_dist = np.bincount(y_t[:n_train].numpy(), minlength=3).tolist()
    print(f"[07-GAT-DBG-{model_name}] y_train 분포: {y_tr_dist}")

    # ── 학습 ─────────────────────────────────────────────────
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight('balanced',
                              classes=np.unique(y_t[:n_train].numpy()),
                              y=y_t[:n_train].numpy())
    # 3-class용으로 패딩 (일부 클래스 누락 시 대비)
    cw_full = np.ones(3, dtype=np.float32)
    for ci, cls in enumerate(np.unique(y_t[:n_train].numpy())):
        cw_full[cls] = cw[ci]

    edge_dim  = E.shape[2] if with_edge else 0
    model     = GATModel(H_all.shape[2], macro_all.shape[1], edge_dim)

    # GATModel.HIDDEN을 GAT_CONFIG 값으로 조정
    model.gat1 = GATConv(H_all.shape[2],
                         GAT_CONFIG['hidden_dim'], edge_dim)
    model.gat2 = GATConv(GAT_CONFIG['hidden_dim'],
                         GAT_CONFIG['hidden_dim'] // 2, edge_dim)
    model.clf  = nn.Linear(GAT_CONFIG['hidden_dim'] // 2 + macro_all.shape[1], 3)
    model.drop = nn.Dropout(GAT_CONFIG['dropout'])

    optimizer = optim.Adam(model.parameters(),
                           lr=GAT_CONFIG['lr'],
                           weight_decay=GAT_CONFIG['weight_decay'])
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(cw_full, dtype=torch.float32)
    )

    best_val_loss = float('inf')
    patience_cnt  = 0

    for epoch in range(GAT_CONFIG['epochs']):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(H_tr, adj_t, E_t, macro_tr)
        loss = criterion(logits, y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # epoch 진단 (5의 배수 + 마지막)
        if epoch % 5 == 0 or epoch == GAT_CONFIG['epochs'] - 1:
            model.eval()
            with torch.no_grad():
                tr_preds = model(H_tr, adj_t, E_t, macro_tr)[0].argmax(dim=-1)
                tr_dist  = np.bincount(tr_preds.cpu().numpy(), minlength=3).tolist()
            print(f"[{model_name} epoch {epoch:3d}] loss={loss.item():.4f}  pred_dist={tr_dist}")
            model.train()

        # Early stopping
        if loss.item() < best_val_loss:
            best_val_loss = loss.item()
            patience_cnt  = 0
        else:
            patience_cnt += 1
        if patience_cnt >= GAT_CONFIG['patience']:
            print(f"[{model_name}] Early stopping at epoch {epoch}")
            break

    # ── 평가 ─────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        logits_va, alpha_va = model(H_va, adj_t, E_t, macro_va)
        y_pred      = logits_va.argmax(dim=1).numpy()
        y_prob      = torch.softmax(logits_va, dim=1).numpy()
        alpha_all   = alpha_va.numpy()              # (n_val, N, N) - 이벤트별 원본

    metrics = eval_metrics(y_va.numpy(), y_pred, y_prob)
    print(
        f"[07-{model_name}] "
        f"F1-macro={metrics['F1-macro']:.4f}  "
        f"W-F1={metrics['Weighted-F1']:.4f}  "
        f"AUC={metrics['ROC-AUC']:.4f}"
    )

    # ── Attention 집계 ────────────────────────────────────────
    # [Bottom-up 해석] α[:, 0] = 각 Tier2 노드 → Samsung 방향 attention
    # 높은 attention = 해당 Tier2 기업이 삼성전자에 신호를 강하게 보내는 경로
    def _samsung_attention(alpha_2d: np.ndarray) -> dict:
        """α[:, samsung_idx] - Tier2 노드 → Samsung attention, 내림차순."""
        col = alpha_2d[:, 0]
        return {
            f"node_{i}→Samsung": round(float(col[i]), 4)
            for i in np.argsort(col)[::-1]
            if col[i] > 1e-6
        }

    # 전체 이벤트 평균 (Overall) - (n_val, N, N) → mean → (N, N) → Samsung 열 추출
    alpha_overall = alpha_all.mean(axis=0)          # (N, N)

    # Attention sanity check
    samsung_attn_per_node = alpha_overall[:, 0]     # (N,) 각 노드 → Samsung
    n_active = int((samsung_attn_per_node > 0.01).sum())
    if n_active < 3:
        print(f"⚠️ [{model_name}-WARN] Active attention 노드 수: {n_active} → 학습 부족 의심")
        top5 = np.sort(samsung_attn_per_node)[::-1][:5].tolist()
        print(f"⚠️ Top-5 attention: {[round(v, 4) for v in top5]}")

    attn_output = {"overall": _samsung_attention(alpha_overall)}

    # 이벤트 유형별 평균 (Per-type)
    if event_types is not None:
        val_types = event_types[n_train: n_train + n_val]
        for etype in sorted(set(val_types)):
            mask = np.array([t == etype for t in val_types])
            if mask.sum() > 0:
                attn_output[etype] = _samsung_attention(alpha_all[mask].mean(axis=0))

    return metrics, attn_output


# ─────────────────────────────────────────────────────────────
# 피처 중요도 통합 → DROP 플래그
# ─────────────────────────────────────────────────────────────

def compute_combined_rank(
    xgb_imp: pd.Series,
    lasso_imp: pd.Series,
) -> pd.DataFrame:
    """
    XGBoost SHAP + Lasso 계수 기반 통합 랭킹.
    GAT는 최종 예측 모델이므로 피처 선정 랭킹에서 제외.
    하위 20% (모든 모델에서) → drop_flag=True.
    """
    df = pd.DataFrame({"xgb_shap": xgb_imp, "lasso_coef": lasso_imp}).fillna(0)
    df["rank_xgb"]   = df["xgb_shap"].rank(ascending=False)
    df["rank_lasso"] = df["lasso_coef"].rank(ascending=False)
    df["avg_rank"]   = df[["rank_xgb", "rank_lasso"]].mean(axis=1)

    threshold = len(df) * 0.80
    df["drop_flag"] = (df["rank_xgb"] > threshold) & (df["rank_lasso"] > threshold)
    return df.sort_values("avg_rank")


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    label_df   = pd.read_csv(PROCESSED / "labels.csv", parse_dates=["date"])
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")

    with open(PROCESSED / "granger_edge_weights.json", encoding="utf-8") as f:
        edge_weights = json.load(f)

    # ── 평탄(flat) X/y 준비 - Lasso & XGBoost 용 ────────────
    X, y, event_dates = prepare_xy(feat_df, derived_df, label_df)
    if len(X) < 20:
        print(f"[07] 샘플 수 부족 ({len(X)}개) - 레이블 생성 확인 필요")
        return

    n_train, n_val = _date_split(event_dates)
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X = X[numeric_cols]

    X_tr, y_tr = X.iloc[:n_train],              y.iloc[:n_train]
    X_va, y_va = X.iloc[n_train:n_train+n_val], y.iloc[n_train:n_train+n_val]

    train_end = event_dates.iloc[n_train - 1].date() if n_train > 0 else "N/A"
    print(f"[07] 총 샘플: {len(X)}  Train: {len(X_tr)} (~{train_end})  Val: {len(X_va)}")
    print(f"[07] 피처 수: {len(numeric_cols)}")

    # ── Baseline 2: XGBoost + SHAP ───────────────────────────
    print("\n[07] XGBoost 실행 중...")
    xgb_imp, xgb_metrics = run_xgboost(X_tr, y_tr, X_va, y_va)
    print(f"[07-XGBoost]  F1-macro={xgb_metrics.get('F1-macro','N/A')}  "
          f"W-F1={xgb_metrics.get('Weighted-F1','N/A')}  "
          f"AUC={xgb_metrics.get('ROC-AUC','N/A')}")

    # ── Baseline 1: Lasso ─────────────────────────────────────
    print("\n[07] Lasso 실행 중...")
    lasso_imp, lasso_metrics = run_lasso(X_tr, y_tr, X_va, y_va)
    print(f"[07-Lasso]    F1-macro={lasso_metrics.get('F1-macro','N/A')}  "
          f"W-F1={lasso_metrics.get('Weighted-F1','N/A')}  "
          f"AUC={lasso_metrics.get('ROC-AUC','N/A')}")

    # ── GAT 그래프 데이터 구성 ────────────────────────────────
    A, E, companies = _build_graph(edge_weights, meta_df)
    H_all, macro_all, y_gat, macro_cols, event_types = _build_gat_dataset(
        feat_df, feat_df, label_df, companies, derived_df=derived_df
    )
    # GAT용 날짜 기반 분할 (label_df 기준으로 재계산)
    gat_dates  = pd.to_datetime(label_df["date"].dropna())
    gat_train, gat_val = _date_split(gat_dates.reset_index(drop=True))
    print(f"\n[07] GAT 데이터 - 이벤트: {len(y_gat)}개, 노드: {len(companies)}개, "
          f"매크로: {len(macro_cols)}개  Train: {gat_train}  Val: {gat_val}")

    # ── GAT-NoEdge Ablation ───────────────────────────────────
    print("\n[07] GAT-NoEdge 실행 중...")
    noedge_metrics, noedge_attn = run_gat(
        H_all, macro_all, y_gat, A, E,
        with_edge=False, model_name="GAT-NoEdge",
        event_types=event_types, n_train=gat_train, n_val=gat_val,
    )

    # ── GAT (최종 모델) ───────────────────────────────────────
    print("\n[07] GAT (최종 모델) 실행 중...")
    gat_metrics, gat_attn = run_gat(
        H_all, macro_all, y_gat, A, E,
        with_edge=True, model_name="GAT",
        event_types=event_types, n_train=gat_train, n_val=gat_val,
    )

    # ── 피처 중요도 통합 랭킹 ────────────────────────────────
    xgb_imp   = xgb_imp.reindex(numeric_cols).fillna(0)
    lasso_imp = lasso_imp.reindex(numeric_cols).fillna(0)
    summary   = compute_combined_rank(xgb_imp, lasso_imp)

    # ── 노드 vs 엣지 기여도 분리 분석 ───────────────────────
    gat_f1      = gat_metrics.get("F1-macro", float("nan"))
    noedge_f1   = noedge_metrics.get("F1-macro", float("nan"))
    edge_delta  = round(gat_f1 - noedge_f1, 4) if not (
        np.isnan(gat_f1) or np.isnan(noedge_f1)
    ) else float("nan")
    gat_mcc     = gat_metrics.get("MCC", float("nan"))
    noedge_mcc  = noedge_metrics.get("MCC", float("nan"))
    edge_mcc_delta = round(gat_mcc - noedge_mcc, 4) if not (
        np.isnan(gat_mcc) or np.isnan(noedge_mcc)
    ) else float("nan")

    # ── 4모델 성능 비교 테이블 ───────────────────────────────
    comparison = pd.DataFrame([
        {"모델": "Lasso",       "비고": "선형 하한선",    **lasso_metrics},
        {"모델": "XGBoost",     "비고": "비선형 비교군",  **xgb_metrics},
        {"모델": "GAT-NoEdge",  "비고": "엣지 제거",      **noedge_metrics},
        {"모델": "GAT ★",       "비고": "최종 모델",      **gat_metrics},
    ])
    comparison = comparison[["모델", "F1-macro", "Weighted-F1", "ROC-AUC", "MCC", "비고"]]

    print("\n" + "=" * 65)
    print("[07] 4모델 성능 비교 (Validation, 동일 split 70/15/15)")
    print("=" * 65)
    print(comparison.to_string(index=False))
    print("=" * 65)
    print(f"[07] 엣지 피처 순기여분 (GAT - GAT-NoEdge F1-macro): {edge_delta:+.4f}  MCC: {edge_mcc_delta:+.4f}")

    # ── TASK 10: SHAP 경제적 카테고리 분류 ──────────────────────
    cat_summary   = summarize_shap_by_category(xgb_imp)
    tier2_summary = summarize_tier2_shap(xgb_imp, meta_df)

    print("\n" + "=" * 65)
    print("[07-TASK10] SHAP 중요도 경제적 카테고리별 집계")
    print("=" * 65)
    print(cat_summary.to_string(index=False))

    if not tier2_summary.empty:
        print("\n[07-TASK10] Tier2 기업별 SHAP 기여도 상위 10 (Bottom-up 인과 경로):")
        print(tier2_summary.head(10).to_string(index=False))

    # ── 저장 ─────────────────────────────────────────────────
    xgb_imp.to_frame("shap_importance").to_csv(
        PROCESSED / "shap_values.csv", encoding="utf-8-sig")
    lasso_imp.to_frame("lasso_coef").to_csv(
        PROCESSED / "lasso_coefs.csv", encoding="utf-8-sig")
    summary.to_csv(
        PROCESSED / "feature_importance_summary.csv", encoding="utf-8-sig")
    comparison.to_csv(
        PROCESSED / "model_comparison.csv", index=False, encoding="utf-8-sig")
    cat_summary.to_csv(
        PROCESSED / "shap_category_summary.csv", index=False, encoding="utf-8-sig")
    if not tier2_summary.empty:
        tier2_summary.to_csv(
            PROCESSED / "shap_tier2_ranking.csv", index=False, encoding="utf-8-sig")

    attn_output = {
        "aggregation_method": "event_average",   # 단일 값 노이즈 방지용 이벤트 평균
        "GAT"         : gat_attn,
        "GAT-NoEdge"  : noedge_attn,
        "edge_contribution_delta_f1":  edge_delta,
        "edge_contribution_delta_mcc": edge_mcc_delta,
    }
    with open(PROCESSED / "gat_attention_weights.json", "w", encoding="utf-8") as f:
        json.dump(attn_output, f, ensure_ascii=False, indent=2)

    n_drop = int(summary["drop_flag"].sum())
    print(f"\n[07] DROP 대상 피처: {n_drop}개")
    print("[07] 상위 5개 피처 (avg_rank 기준):")
    print(summary[["xgb_shap", "lasso_coef", "avg_rank"]].head(5).to_string())

    overall_attn = gat_attn.get("overall", {})
    if overall_attn:
        print("\n[07] GAT 전체 이벤트 평균 - Samsung 방향 상위 Attention 경로:")
        for path, alpha_val in list(overall_attn.items())[:5]:
            print(f"     {path}: α={alpha_val:.4f}")

    return summary


if __name__ == "__main__":
    run()
    print("[07] 완료 → data/processed/model_comparison.csv 확인")
