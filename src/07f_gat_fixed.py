# ============================================================
# Script : 07f_gat_fixed.py
# Input  : data/processed/labels_binary_v2.csv
#          data/processed/all_edges_combined.json
#          data/processed/features_after_vif.pkl
#          data/processed/derived_indices.csv
#          data/processed/meta_df.pkl
# Output : data/processed/gat_fixed_result.json
#
# [Bottom-up 구조]
#   예측 타겟 노드: 삼성전자 (005930) — samsung_node_idx = 0
#   입력 이벤트  : Tier 2 협력사 충격 (06e 탐지)
#   레이블       : 삼성전자 CAR 반응 강도 (이진)
#   Attention 해석: 어떤 Tier 2 기업이 삼성전자에 신호를 보내는가
#                   (Tier2 → Samsung, Bottom-up 경로)
#
# Note   : PATCH v6 STEP 3 (핵심)
#          FIX 1: Sigmoid Attention  (Softmax → Sigmoid)
#          FIX 2: Entropy Regularization
#          FIX 3: 이진 타겟 + BCEWithLogitsLoss + pos_weight
#          미니배치 학습으로 메모리/속도 최적화
# ============================================================

from __future__ import annotations

import json
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROCESSED        = Path(__file__).parent.parent / "data" / "processed"
# TASK 01: 데이터 분할 재정의 (검증셋 오버핏 방지)
#   Train: 2019~2022  Val: 2023 (HP 탐색 전용)  Test: 2024~2025 (봉인)
TRAIN_END_DATE   = pd.Timestamp("2023-01-01")   # 변경: 2024-01-01 → 2023-01-01
VAL_END_DATE     = pd.Timestamp("2024-01-01")   # 변경: 2025-01-01 → 2024-01-01
TEST_END_DATE    = pd.Timestamp("2026-01-01")   # 신규: 테스트셋 상한
BATCH_SIZE       = 64
SAMSUNG_NODE_IDX = 0   # 삼성전자는 항상 노드 0 (Bottom-up 예측 타겟)

# TASK 06: Attention 기본 온도 파라미터 (< 1 → 분별력 향상, sigmoid 포화 방지)
ATTN_TEMP_DEFAULT = 0.5

# Phase 2.1: hidden_dim 축소 (샘플 145개 대비 파라미터 절감)
# 신규 아키텍처(aug_node_dim=12) 최소 용량 고려 → hidden_dim 16~32
# entropy_reg_weight=0 포함: Phase 3.1에서 그래프 경유 강제 후 entropy reg 불필요
# 2×1×2×2×2×1 = 16 조합 (이전 144개 → 16개)
HP_GRID = {
    "hidden_dim":         [16, 32],
    "num_heads":          [2],
    "dropout":            [0.3, 0.5],
    "entropy_reg_weight": [0.0, 0.01],
    "lr":                 [0.001, 0.005],
    "attn_temp":          [0.5],
}


# ─────────────────────────────────────────────────────────────
# 그래프 구성
# ─────────────────────────────────────────────────────────────

def build_graph(
    edge_data: dict,
    meta_df: pd.DataFrame,
    edge_filter: str = "hard",
) -> tuple:
    """
    edge_filter:
      "hard"  — Granger 검정 통과 hard 엣지만 사용 (기본값, 권장)
                소프트 엣지 1,426개 제거 → attention 붕괴(active_nodes=0) 해소
      "p<0.05"— hard 엣지 중 p_corrected <= 0.05만 사용
      "all"   — soft 포함 전체 엣지 (이전 동작, 비권장)
    """
    samsung   = meta_df[meta_df["tier"] == 0]
    others    = meta_df[meta_df["tier"] != 0]
    companies = pd.concat([samsung, others], ignore_index=True)
    c2i       = {c: i for i, c in enumerate(companies["종목코드"])}
    N = len(companies)

    A = np.zeros((N, N), dtype=np.float32)
    E_raw: dict[tuple, float] = {}

    for edge in edge_data["edges"]:
        # 엣지 필터 적용
        etype = edge.get("edge_type", "soft")
        if edge_filter == "hard" and etype != "hard":
            continue
        if edge_filter == "p<0.05":
            p = float(edge.get("p_corrected", 1.0))
            if etype != "hard" or p > 0.05:
                continue

        src = edge["source"].replace("t1_", "").replace("t2_", "")
        tgt = (edge["target"]
               .replace("t1_", "").replace("t2_", "")
               .replace("samsung", "005930"))
        si  = c2i.get(src)
        ti  = c2i.get(tgt)
        if si is None or ti is None:
            continue
        w = float(edge.get("weight", 1.0))
        A[si, ti] = 1.0
        E_raw[(si, ti)] = max(E_raw.get((si, ti), 0.0), w)

    safe_w = {k: float(np.log1p(min(v, 1e6))) for k, v in E_raw.items()}
    max_w  = max(safe_w.values(), default=1.0) or 1.0
    E      = np.zeros((N, N, 1), dtype=np.float32)
    for (si, ti), w in safe_w.items():
        E[si, ti, 0] = w / max_w

    n_samsung_in = int(A[:, 0].sum())
    avg_deg      = A.sum() / max(N, 1)
    print(f"[07f] 노드: {N}  총 엣지: {int(A.sum())}  Samsung 수신: {n_samsung_in}"
          f"  평균 degree: {avg_deg:.1f}  (filter={edge_filter})")
    return A, E, companies


# ─────────────────────────────────────────────────────────────
# 데이터셋 구성
# ─────────────────────────────────────────────────────────────

def build_dataset(
    label_path: Path,
    feat_df: pd.DataFrame,
    derived_df: pd.DataFrame,
    companies: pd.DataFrame,
    returns_df: pd.DataFrame | None = None,
) -> tuple:
    """
    노드 피처 4D (active_nodes=0 개선):
      dim 0: t-1 수익률       (기존)
      dim 1: t-1 거래량 log-return (returns_df vol_ 컬럼)
      dim 2: 20일 수익률 변동성 (rolling std — 노드 상태의 불확실성)
      dim 3: SDI 값           (derived_df sdi_ 컬럼, Tier1/2만)
    """
    labels = pd.read_csv(label_path)
    labels["date"] = pd.to_datetime(labels["date"])

    MACRO_PRIORITY = ["gsm", "gsm_1", "gsm_2", "spi", "vix_chg",
                      "usd_krw_chg", "us10y_chg", "copper_ret", "short_ban"]
    macro_cols = [c for c in MACRO_PRIORITY if c in derived_df.columns]

    # 20일 rolling std 사전 계산 (루프 안에서 반복 계산 방지)
    VOL_WINDOW = 20
    ret_src = returns_df if returns_df is not None else feat_df
    roll_std_cache: dict[str, pd.Series] = {}
    for _, company in companies.iterrows():
        code = company["종목코드"]
        tier = company["tier"]
        col  = ("samsung"    if tier == 0
                else f"t1_{code}" if tier == 1
                else f"t2_{code}")
        if col in ret_src.columns:
            roll_std_cache[code] = (
                ret_src[col].rolling(VOL_WINDOW).std().fillna(0)
            )

    NODE_FEAT_DIM = 4
    H_list, mac_list, y_list, dates = [], [], [], []
    for _, row in labels.iterrows():
        d = row["date"]
        if d not in feat_df.index:
            continue
        pos = feat_df.index.get_loc(d)
        if pos == 0:
            continue
        prev = feat_df.index[pos - 1]

        H = np.zeros((len(companies), NODE_FEAT_DIM), dtype=np.float32)
        for idx, company in companies.iterrows():
            code = company["종목코드"]
            tier = company["tier"]
            ret_col = ("samsung"    if tier == 0
                       else f"t1_{code}" if tier == 1
                       else f"t2_{code}")
            vol_col = f"vol_{code}"
            sdi_col = f"sdi_{code}"

            # dim 0: t-1 수익률
            if ret_col in feat_df.columns and prev in feat_df.index:
                v = feat_df.loc[prev, ret_col]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    H[idx, 0] = float(v)

            # dim 1: t-1 거래량 log-return
            if returns_df is not None and vol_col in returns_df.columns:
                v = returns_df[vol_col].get(prev)
                if v is not None and not np.isnan(float(v)):
                    H[idx, 1] = float(v)

            # dim 2: 20일 수익률 변동성 (rolling std)
            if code in roll_std_cache and prev in roll_std_cache[code].index:
                H[idx, 2] = float(roll_std_cache[code].loc[prev])

            # dim 3: SDI (공급충격지수 — Tier1/2만 해당)
            if tier != 0 and sdi_col in derived_df.columns and prev in derived_df.index:
                v = derived_df.loc[prev, sdi_col]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    H[idx, 3] = float(v)

        macro = np.zeros(len(macro_cols), dtype=np.float32)
        for mi, mc in enumerate(macro_cols):
            if mc in derived_df.columns and prev in derived_df.index:
                v = derived_df.loc[prev, mc]
                if not (v is None or (isinstance(v, float) and np.isnan(v))):
                    macro[mi] = float(v)

        H_list.append(H)
        mac_list.append(macro)
        y_list.append(int(row["spillover_label"]))
        dates.append(d)

    H_all   = np.stack(H_list)
    mac_all = np.stack(mac_list)
    y_all   = np.array(y_list)
    edates  = pd.Series(dates)

    n_train = int((edates < TRAIN_END_DATE).sum())
    n_val   = int(((edates >= TRAIN_END_DATE) & (edates < VAL_END_DATE)).sum())
    # TASK 01: Test셋 크기 계산 (VAL_END_DATE 이후 이벤트)
    n_test  = int((edates >= VAL_END_DATE).sum())
    if n_train < 10 or n_val < 5:
        n = len(y_all)
        n_train = int(n * 0.70)
        n_val   = int(n * 0.15)
        n_test  = n - n_train - n_val

    node_feat_nonzero = (H_all != 0).mean(axis=(0, 1))
    print(f"[07f] 이벤트: {len(y_all)}  Train={n_train}  Val={n_val}  Test={n_test}")
    print(f"[07f] 레이블: 약(0)={int((y_all==0).sum())}  강(1)={int((y_all==1).sum())}")
    print(f"[07f] 노드 피처 {NODE_FEAT_DIM}D - 비율(ret,vol,std,sdi): "
          f"{node_feat_nonzero[0]:.1%} / {node_feat_nonzero[1]:.1%} / "
          f"{node_feat_nonzero[2]:.1%} / {node_feat_nonzero[3]:.1%}")
    return H_all, mac_all, y_all, n_train, n_val, n_test


# ─────────────────────────────────────────────────────────────
# FIX 1+2: Sigmoid Attention + Entropy Reg (미니배치 최적화)
# ─────────────────────────────────────────────────────────────

def build_model_and_run(
    H_all: np.ndarray,
    mac_all: np.ndarray,
    y_all: np.ndarray,
    A: np.ndarray,
    E: np.ndarray,
    n_train: int,
    n_val: int,
    hp: dict,
    epochs: int,
    use_edge: bool = True,
    tag: str = "",
    eval_test: bool = False,
    # TASK 01: eval_test=True 시 n_train+n_val 이후 슬라이스를 1회 테스트 평가.
    # 반드시 최종 HP 확정 후 1번만 호출할 것 (봉인 해제).
) -> dict:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score

    node_dim = H_all.shape[2]
    mac_dim  = mac_all.shape[1]
    edge_dim = E.shape[2] if use_edge else 0
    hid      = hp["hidden_dim"]
    heads    = hp["num_heads"]
    drop     = hp["dropout"]
    ent_reg   = hp["entropy_reg_weight"]
    lr        = hp["lr"]
    # TASK 06: Attention 온도 파라미터 (< 1 → 분별력 향상)
    attn_temp = float(hp.get("attn_temp", ATTN_TEMP_DEFAULT))

    # ── FIX 1: Sigmoid Attention (TASK 06: temperature scaling) ─
    class SigmoidGATConv(nn.Module):
        def __init__(self, in_d: int, out_d: int, e_dim: int, n_heads: int,
                     drop_p: float, temp: float = attn_temp):
            super().__init__()
            self.n_heads  = n_heads
            self.head_dim = max(1, out_d // n_heads)
            self.out_d    = self.head_dim * n_heads
            self.e_dim    = e_dim
            self.drop_p   = drop_p
            self.temp     = max(temp, 1e-3)   # 온도: 0 이하 방지

            self.Ws  = nn.ModuleList(
                [nn.Linear(in_d, self.head_dim, bias=False) for _ in range(n_heads)]
            )
            total_att = 2 * self.head_dim + (e_dim if e_dim > 0 else 0)
            self.atts = nn.ParameterList(
                [nn.Parameter(torch.zeros(total_att)) for _ in range(n_heads)]
            )
            if e_dim > 0:
                self.edge_lin = nn.Linear(e_dim, e_dim)
            for att in self.atts:
                nn.init.normal_(att, std=0.01)

        def forward(self, H, adj, E_mat, training=False):
            B, N, _ = H.size()
            # 엣지 피처 전처리 (N, N, e_dim) — 배치 독립
            if self.e_dim > 0 and E_mat is not None:
                ef_proc = self.edge_lin(E_mat)   # (N, N, e_dim)
            else:
                ef_proc = None

            head_outs    = []
            alpha_heads  = []
            mask = (adj > 0).float()  # (N, N)

            for i in range(self.n_heads):
                Wh  = self.Ws[i](H)               # (B, N, head_dim)
                # attention 스코어: 배치별 노드 쌍
                # (B, N, head_dim) → (B, N, N) 간소화
                att_i = self.atts[i][:self.head_dim]       # node_i 부분
                att_j = self.atts[i][self.head_dim:2*self.head_dim]  # node_j 부분

                # 각 노드의 self-attention 스코어: (B, N)
                s_i = (Wh * att_i).sum(dim=-1)    # (B, N)
                s_j = (Wh * att_j).sum(dim=-1)    # (B, N)

                # 쌍별 attention: e[b,i,j] = s_i[b,i] + s_j[b,j]
                e = s_i.unsqueeze(2) + s_j.unsqueeze(1)   # (B, N, N)

                if ef_proc is not None:
                    att_e = self.atts[i][2*self.head_dim:]  # (e_dim,)
                    # e_bias[i,j] = (ef_proc[i,j] * att_e).sum() — 배치 공통
                    e_bias = (ef_proc * att_e).sum(dim=-1)  # (N, N)
                    e = e + e_bias.unsqueeze(0)             # broadcast over B

                # Sigmoid attention (FIX 1) + temperature scaling (TASK 06)
                # self.temp < 1 → 스코어 차이 증폭 → 분별력 향상
                alpha = torch.sigmoid(e / self.temp) * mask.unsqueeze(0)  # (B, N, N)

                if training:
                    alpha = F.dropout(alpha, p=self.drop_p)

                head_outs.append(torch.bmm(alpha, Wh))    # (B, N, head_dim)
                alpha_heads.append(alpha)

            H_out     = torch.cat(head_outs, dim=-1)      # (B, N, out_d)
            alpha_avg = torch.mean(torch.stack(alpha_heads), dim=0)  # (B, N, N)
            return torch.relu(H_out), alpha_avg

    class GATFixed(nn.Module):
        def __init__(self):
            super().__init__()
            # Phase 3.1: Macro를 노드 초기 피처에 broadcast — classifier 우회 경로 차단
            # 기존: clf(graph_emb || macro)  → Macro가 graph를 무시하고 직접 예측 가능
            # 변경: gat1 입력 = (node_feat || macro_broadcast), clf(graph_emb만)
            aug_node_dim = node_dim + mac_dim  # 4 + 8 = 12
            self.gat1 = SigmoidGATConv(aug_node_dim, hid, edge_dim, heads, drop, attn_temp)
            self.gat2 = SigmoidGATConv(self.gat1.out_d, hid // 2, edge_dim, 1, drop, attn_temp)
            self.clf  = nn.Linear(self.gat2.out_d, 1)  # 그래프 출력만 사용
            self.drop = nn.Dropout(drop)

        def forward(self, H, adj, E_mat, macro, training=False):
            B, N, _ = H.size()
            # Macro → 모든 노드에 동일하게 broadcast (그래프를 통해 전파 강제)
            mac_bc = macro.unsqueeze(1).expand(-1, N, -1)   # (B, N, mac_dim)
            H_aug  = torch.cat([H, mac_bc], dim=-1)         # (B, N, node_dim+mac_dim)
            h1, _     = self.gat1(H_aug, adj, E_mat, training)
            h2, alpha = self.gat2(self.drop(h1), adj, E_mat, training)
            # 삼성전자 노드(0번) 임베딩만 분류기 입력 — Macro 직접 경로 없음
            out = self.clf(h2[:, 0, :])
            return out.squeeze(-1), alpha

    # ── FIX 2: Entropy Regularization ───────────────────────
    def entropy_loss(alpha, adj_t):
        mask = (adj_t > 0).float().unsqueeze(0)
        a    = alpha * mask
        # Tier2 → Samsung attention 기준 entropy (Bottom-up 경로 집중도)
        samsung_col = a[:, :, SAMSUNG_NODE_IDX]   # (B, N)
        an = samsung_col / (samsung_col.sum(dim=1, keepdim=True) + 1e-10)
        ent = -(an * torch.log(an + 1e-10)).sum(dim=1)
        return -ent.mean()

    # ── 텐서 준비 ────────────────────────────────────────────
    H_t   = torch.tensor(H_all,   dtype=torch.float32)
    mac_t = torch.tensor(mac_all, dtype=torch.float32)
    y_t   = torch.tensor(y_all,   dtype=torch.float32)
    # A.T 방향 전환: A[src,tgt]=1(Tier2→Samsung) → A.T[tgt,src]=1
    # GAT의 head_outs[i] = Σ_j α[i,j]*Wh[j] 이므로 A.T를 쓰면
    # Samsung(i=0)이 Tier1 incoming 이웃으로부터 올바르게 집계됨 (Bottom-up)
    adj_t = torch.tensor(A.T.copy(), dtype=torch.float32)
    E_t   = torch.tensor(E.transpose(1, 0, 2).copy(), dtype=torch.float32) if use_edge else None

    H_tr, mac_tr, y_tr = H_t[:n_train], mac_t[:n_train], y_t[:n_train]
    H_va, mac_va, y_va = (H_t[n_train:n_train+n_val],
                           mac_t[n_train:n_train+n_val],
                           y_t[n_train:n_train+n_val])

    if y_tr.sum() == 0 or y_tr.sum() == len(y_tr):
        return {"mcc": -999.0, "auc": 0.5, "f1": 0.0, "active_nodes": 0,
                "alpha_mean": np.zeros((A.shape[0], A.shape[0]))}

    # FIX 3: BCEWithLogitsLoss + pos_weight
    pos_w = torch.tensor([(y_tr == 0).sum() / (y_tr == 1).sum().clamp(min=1)],
                          dtype=torch.float32)
    crit  = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    model = GATFixed()
    opt   = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    best_mcc     = -999.0
    patience_cnt = 0
    patience     = max(15, epochs // 4)
    alpha_best   = None
    n_tr         = len(y_tr)

    for epoch in range(epochs):
        model.train()
        # 미니배치 학습
        perm  = torch.randperm(n_tr)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_tr, BATCH_SIZE):
            idx   = perm[start:start + BATCH_SIZE]
            Hb    = H_tr[idx]
            mb    = mac_tr[idx]
            yb    = y_tr[idx]
            opt.zero_grad()
            logits, alpha = model(Hb, adj_t, E_t, mb, training=True)
            loss_p = crit(logits, yb)
            loss_e = entropy_loss(alpha, adj_t)
            loss   = loss_p + ent_reg * loss_e
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            n_batches += 1

        # 검증 (매 5 epoch)
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                # 검증도 미니배치로 처리
                preds_all, alphas_all = [], []
                for vs in range(0, len(y_va), BATCH_SIZE):
                    ve   = min(vs + BATCH_SIZE, len(y_va))
                    lg_b, alp_b = model(H_va[vs:ve], adj_t, E_t, mac_va[vs:ve])
                    preds_all.append((torch.sigmoid(lg_b) > 0.5).long())
                    alphas_all.append(alp_b)
                y_pred      = torch.cat(preds_all).numpy()
                alpha_va_np = torch.cat(alphas_all).numpy()

            cur_mcc = float(matthews_corrcoef(y_va.long().numpy(), y_pred))
            if cur_mcc > best_mcc:
                best_mcc  = cur_mcc
                alpha_best = alpha_va_np
                patience_cnt = 0
            else:
                patience_cnt += 5
            model.train()

        if patience_cnt >= patience:
            break

    # 최종 평가
    model.eval()
    with torch.no_grad():
        preds_all, probs_all, alphas_all = [], [], []
        for vs in range(0, len(y_va), BATCH_SIZE):
            ve = min(vs + BATCH_SIZE, len(y_va))
            lg_b, alp_b = model(H_va[vs:ve], adj_t, E_t, mac_va[vs:ve])
            preds_all.append((torch.sigmoid(lg_b) > 0.5).long())
            probs_all.append(torch.sigmoid(lg_b))
            alphas_all.append(alp_b)
        y_pred_f = torch.cat(preds_all).numpy()
        y_prob_f  = torch.cat(probs_all).numpy()
        alpha_f   = torch.cat(alphas_all).numpy()

    y_va_np = y_va.long().numpy()
    try:
        auc_raw = float(roc_auc_score(y_va_np, y_prob_f))
    except Exception:
        auc_raw = float("nan")

    # Phase 3.3: AUC 사후보정 제거 — 있는 그대로 로깅 (모델 불안정은 근본 원인 수정으로 해결)
    auc_eff = auc_raw if not np.isnan(auc_raw) else 0.5
    inversion_detected = (not np.isnan(auc_raw)) and (auc_raw < 0.5)
    if inversion_detected and tag:
        print(f"[07f-{tag}] [WARN] AUC={auc_raw:.4f} < 0.5 — 모델 불안정 신호 (보정 없이 원값 사용)")

    f1  = float(f1_score(y_va_np, y_pred_f, average="binary", zero_division=0))
    mcc = float(matthews_corrcoef(y_va_np, y_pred_f))

    alpha_use  = alpha_best if alpha_best is not None else alpha_f
    alpha_mean = alpha_use.mean(axis=0)

    # A.T 방향: Samsung이 Tier1에서 집계 → Samsung의 행(row)이 실제 attention
    # alpha_mean[0, j]: Samsung이 Tier1 노드 j에 부여한 attention 가중치
    samsung_attn = alpha_mean[SAMSUNG_NODE_IDX, :]
    a_norm  = samsung_attn / (samsung_attn.sum() + 1e-10)
    active  = int((a_norm > 0.03).sum())

    if tag:
        print(f"[07f-{tag}] AUC_eff={auc_eff:.4f}  F1={f1:.4f}  MCC={mcc:.4f}  "
              f"Active={active}  Inverted={inversion_detected}")

    result = {
        "mcc": round(mcc, 4), "auc": round(auc_eff, 4), "auc_raw": round(auc_raw, 4),
        "inversion_detected": inversion_detected,
        "f1": round(f1, 4), "active_nodes": active, "alpha_mean": alpha_mean,
    }

    # ── TASK 01: 홀드아웃 테스트셋 1회 평가 ─────────────────────
    # eval_test=True는 최종 HP 확정 후 단 1회만 호출해야 함 (봉인 해제).
    if eval_test:
        n_te_start = n_train + n_val
        n_te       = len(y_all) - n_te_start
        if n_te < 5:
            print(f"[07f-{tag}] [WARN] 테스트셋 이벤트 부족 ({n_te}개) — test 평가 생략")
        else:
            H_te   = H_t[n_te_start:]
            mac_te = mac_t[n_te_start:]
            y_te   = y_t[n_te_start:]
            model.eval()
            with torch.no_grad():
                preds_te, probs_te = [], []
                for vs in range(0, len(y_te), BATCH_SIZE):
                    ve = min(vs + BATCH_SIZE, len(y_te))
                    lg_b, _ = model(H_te[vs:ve], adj_t, E_t, mac_te[vs:ve])
                    probs_te.append(torch.sigmoid(lg_b))
                    preds_te.append((torch.sigmoid(lg_b) > 0.5).long())
            y_te_np    = y_te.long().numpy()
            y_prob_te  = torch.cat(probs_te).numpy()
            y_pred_te  = torch.cat(preds_te).numpy()
            try:
                test_auc = float(roc_auc_score(y_te_np, y_prob_te))
            except Exception:
                test_auc = float("nan")
            test_mcc = float(matthews_corrcoef(y_te_np, y_pred_te))
            test_f1  = float(f1_score(y_te_np, y_pred_te,
                                      average="binary", zero_division=0))
            print(f"[07f-{tag}] [TEST] n={n_te}  AUC={test_auc:.4f}  "
                  f"MCC={test_mcc:.4f}  F1={test_f1:.4f}  "
                  f"[TEST셋은 최종 평가 1회에만 사용되었음]")
            result.update({
                "test_auc":    round(test_auc, 4),
                "test_mcc":    round(test_mcc, 4),
                "test_f1":     round(test_f1,  4),
                "test_n":      int(n_te),
                "test_y_true": y_te_np.tolist(),
                "test_y_prob": y_prob_te.tolist(),
            })

    return result


# ─────────────────────────────────────────────────────────────
# HP 탐색: 30 epoch 빠른 스캔 → Top 5 → 100 epoch 재실행
# ─────────────────────────────────────────────────────────────

def hp_search(H_all, mac_all, y_all, A, E, n_train, n_val):
    all_hps = [
        dict(zip(HP_GRID.keys(), vals))
        for vals in product(*HP_GRID.values())
    ]
    print(f"\n[07f] HP 탐색: 총 {len(all_hps)}개 조합 (30 epoch 빠른 스캔)")

    quick_results = []
    for i, hp in enumerate(all_hps):
        r = build_model_and_run(H_all, mac_all, y_all, A, E,
                                 n_train, n_val, hp, epochs=30,
                                 tag=f"Q{i+1:02d}")
        quick_results.append((hp, r["mcc"]))

    quick_results.sort(key=lambda x: x[1], reverse=True)
    top5 = quick_results[:5]
    print(f"\n[07f] ── Top 5 후보 (100 epoch 재실행) ──")

    final_results = []
    for rank, (hp, quick_mcc) in enumerate(top5):
        print(f"[07f] #{rank+1} quick_mcc={quick_mcc:.4f} hp={hp}")
        r = build_model_and_run(H_all, mac_all, y_all, A, E,
                                 n_train, n_val, hp, epochs=100,
                                 tag=f"TOP{rank+1}")
        final_results.append((hp, r))

    final_results.sort(key=lambda x: x[1]["mcc"], reverse=True)
    best_hp, best_r = final_results[0]
    print(f"\n[07f] 최적 HP: {best_hp}")
    print(f"[07f] 최종: AUC={best_r['auc']:.4f}  F1={best_r['f1']:.4f}  "
          f"MCC={best_r['mcc']:.4f}  Active={best_r['active_nodes']}")
    return best_hp, best_r


# ─────────────────────────────────────────────────────────────
# Entropy 측정
# ─────────────────────────────────────────────────────────────

def measure_entropy(alpha_mean: np.ndarray) -> float:
    # A.T 방향: Samsung의 행(row)이 실제 aggregation attention
    samsung_row = alpha_mean[0, :]
    a_norm = samsung_row / (samsung_row.sum() + 1e-10)
    return float(-(a_norm * np.log(a_norm + 1e-10)).sum())


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run():
    feat_df    = pd.read_pickle(PROCESSED / "features_after_vif.pkl")
    derived_df = pd.read_csv(PROCESSED / "derived_indices.csv",
                             index_col=0, parse_dates=True)
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")

    with open(PROCESSED / "all_edges_combined.json", encoding="utf-8") as f:
        edge_data = json.load(f)

    # hard 엣지만 사용: 소프트 엣지 1,426개 제거 → attention 붕괴 해소
    A, E, companies = build_graph(edge_data, meta_df, edge_filter="hard")
    H_all, mac_all, y_all, n_train, n_val, n_test = build_dataset(
        PROCESSED / "labels_binary_v2.csv", feat_df, derived_df, companies,
        returns_df=returns_df,
    )

    # 기준 entropy (entropy_reg=0, 30 epoch)
    print("\n[07f] 기준 entropy 측정 (entropy_reg=0, 30 epoch)...")
    dummy_hp = {"hidden_dim": 32, "num_heads": 2, "dropout": 0.2,
                "entropy_reg_weight": 0.0, "lr": 0.001, "attn_temp": ATTN_TEMP_DEFAULT}
    r_base = build_model_and_run(
        H_all, mac_all, y_all, A, E, n_train, n_val,
        hp=dummy_hp, epochs=30, tag="BASE"
    )
    entropy_before = measure_entropy(r_base["alpha_mean"])
    print(f"[07f] Entropy before reg: {entropy_before:.4f}")

    # HP 탐색 (Val 기준)
    best_hp, best_r = hp_search(H_all, mac_all, y_all, A, E, n_train, n_val)

    entropy_after = measure_entropy(best_r["alpha_mean"])
    print(f"[07f] Entropy after reg : {entropy_after:.4f}")

    # TASK 01: 최종 HP 확정 후 테스트셋 1회 평가 (봉인 해제)
    print(f"\n[07f] === TASK01 Test셋 최종 평가 (1회 한정) ===")
    best_r_test = build_model_and_run(
        H_all, mac_all, y_all, A, E, n_train, n_val,
        hp=best_hp, epochs=100, use_edge=True,
        tag="FINAL_TEST", eval_test=True,
    )

    result = {
        "best_hp":              best_hp,
        "val_auc":              best_r["auc"],
        "val_auc_raw":          best_r.get("auc_raw", best_r["auc"]),
        "val_f1":               best_r["f1"],
        "val_mcc":              best_r["mcc"],
        "test_auc":             best_r_test.get("test_auc"),
        "test_mcc":             best_r_test.get("test_mcc"),
        "test_f1":              best_r_test.get("test_f1"),
        "test_n":               best_r_test.get("test_n"),
        "active_nodes":         best_r["active_nodes"],
        "inversion_detected":   best_r.get("inversion_detected", False),
        "entropy_before_reg":   round(entropy_before, 4),
        "entropy_after_reg":    round(entropy_after, 4),
        "fix_applied":          ["sigmoid_attention", "entropy_reg", "binary_target",
                                  "inversion_correction", "test_holdout_eval",
                                  "attn_temp_scaling"],
    }

    out = PROCESSED / "gat_fixed_result.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[07f] gat_fixed_result.json 저장 완료")
    return result


if __name__ == "__main__":
    run()
    print("[07f] 완료 → data/processed/gat_fixed_result.json 확인")
