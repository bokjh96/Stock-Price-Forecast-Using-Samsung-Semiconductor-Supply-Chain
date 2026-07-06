# ============================================================
# Script : 03_granger_test.py
# Input  : data/processed/stationary_df.pkl
#          data/processed/meta_df.pkl
# Output : data/processed/granger_results.csv
#          data/processed/granger_passed_features.csv
#          data/processed/granger_edge_weights.json
# Note   : t=0 기준 = Tier 2 Up-day / SPI 임계치 돌파
#          X는 t-1 데이터만 사용 (Data Leakage 방지)
#          방향: Tier2 → Tier1 → 삼성전자 (Bottom-up 단방향)
# ============================================================

import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.stattools import grangercausalitytests
from statsmodels.stats.multitest import multipletests
from tqdm import tqdm

PROCESSED  = Path(__file__).parent.parent / "data" / "processed"
MAX_LAG    = 10          # PATCH G: 5 → 10 (공급망 충격 1~2주 지연 포착)
BH_ALPHA   = 0.05        # Phase 3.2: 통계적으로 유의한 엣지만 사용 (0.10 → 0.05 강화)
N_JOBS     = -1          # CPU 전체 사용
CORR_THRESHOLD = 0.05    # cross-correlation 사전 필터 임계값
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────
# 유틸: Granger 엣지 가중치 → all_edges_combined.json 호환 형식
# ─────────────────────────────────────────────────────────────

def granger_weights_to_edge_data(granger_weights: dict) -> dict:
    """
    granger_edge_weights.json 형식을 build_graph()가 기대하는
    {"edges": [...]} 형식으로 변환.

    TASK 03: Walk-forward fold별 엣지를 all_edges_combined.json 없이
    직접 build_graph에 전달할 때 사용.
    """
    edges = []
    for key, val in granger_weights.items():
        if " → " not in key:
            continue
        src, tgt = key.split(" → ", 1)
        edges.append({
            "source":      src,
            "target":      tgt,
            "edge_type":   "hard",
            "p_corrected": val.get("p_corrected", 1.0),
            "weight":      val.get("weight", 1.0),
            "lag":         val.get("lag", 1),
        })
    return {"edges": edges}


# ─────────────────────────────────────────────────────────────
# cross-correlation 사전 필터 (PATCH G)
# ─────────────────────────────────────────────────────────────

def _has_cross_correlation(
    x: pd.Series, y: pd.Series,
    max_lag: int = 10,
    threshold: float = CORR_THRESHOLD,
) -> bool:
    """lag 0~max_lag 구간에서 |corr| > threshold 인 lag가 하나라도 있으면 True."""
    data = pd.concat([x, y], axis=1).dropna()
    if len(data) < max_lag + 20:
        return True   # 데이터 부족 시 보수적으로 Granger 실행
    xv, yv = data.iloc[:, 0].values, data.iloc[:, 1].values
    for lag in range(max_lag + 1):
        xi = xv[:-lag] if lag > 0 else xv
        yi = yv[lag:]  if lag > 0 else yv
        if len(xi) > 5:
            try:
                corr = abs(float(np.corrcoef(xi, yi)[0, 1]))
                if corr > threshold:
                    return True
            except Exception:
                pass
    return False


# ─────────────────────────────────────────────────────────────
# 단일 Granger 검정 (joblib worker)
# ─────────────────────────────────────────────────────────────

def _run_one(cause_col: str, effect_col: str,
             df: pd.DataFrame, max_lag: int) -> list[dict]:
    """
    cause → effect 방향 Granger 검정.
    데이터프레임 컬럼 순서: [effect, cause] (statsmodels 규약).
    """
    rows = []
    data = df[[effect_col, cause_col]].dropna()
    if len(data) < max_lag * 10 + 20:
        return rows
    try:
        res = grangercausalitytests(data, maxlag=max_lag, verbose=False)
        for lag in range(1, max_lag + 1):
            p_val  = res[lag][0]["ssr_ftest"][1]
            f_stat = res[lag][0]["ssr_ftest"][0]
            rows.append({
                "cause":  cause_col,
                "effect": effect_col,
                "lag":    lag,
                "p_raw":  round(p_val, 6),
                "f_stat": round(f_stat, 4),
            })
    except Exception:
        pass
    return rows


# ─────────────────────────────────────────────────────────────
# 컬럼 매핑 유틸
# ─────────────────────────────────────────────────────────────

def _col_for(code: str, prefix: str, df_cols: set) -> str | None:
    """데이터프레임에서 해당 종목코드 컬럼 찾기."""
    candidate = f"{prefix}{code}"
    return candidate if candidate in df_cols else None


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run(train_end_date: str | None = None, output_suffix: str = ""):
    """
    Granger 인과 검정 실행.

    Parameters
    ----------
    train_end_date : str | None
        TASK 03 — 데이터 누수 방지를 위한 Train 기간 상한.
        예) "2022-12-31"  → stationary_df를 해당 날짜까지만 슬라이싱.
        None(기본값)이면 전체 기간 사용 (기존 동작 유지).
    output_suffix : str
        Walk-forward fold별 출력 파일 구분자.
        예) "_fold1" → granger_edge_weights_fold1.json 으로 저장.
    """
    stationary_df = pd.read_pickle(PROCESSED / "stationary_df.pkl")
    meta_df       = pd.read_pickle(PROCESSED / "meta_df.pkl")

    # TASK 03: Train 기간만 슬라이싱 (미래 정보 누수 차단)
    if train_end_date is not None:
        stationary_df = stationary_df.loc[:train_end_date]
        print(f"[03] TASK03 Train-only 슬라이싱: ~ {train_end_date}"
              f"  ({len(stationary_df)} rows)")
    else:
        print(f"[03] 전체 기간 사용: {len(stationary_df)} rows (누수 주의)")

    tier1_codes = meta_df.loc[meta_df["tier"] == 1, "종목코드"].dropna().tolist()
    tier2_codes = meta_df.loc[meta_df["tier"] == 2, "종목코드"].dropna().tolist()
    samsung_col = "samsung"

    df_cols = set(stationary_df.columns)

    # ─ Tier 2 주가 컬럼 목록 ─────────────────────────────────
    tier2_return_cols = [_col_for(c, "t2_", df_cols) for c in tier2_codes]
    tier2_return_cols = [c for c in tier2_return_cols if c is not None]

    # ─ Tier 1 주가 컬럼 목록 ─────────────────────────────────
    tier1_return_cols = [_col_for(c, "t1_", df_cols) for c in tier1_codes]
    tier1_return_cols = [c for c in tier1_return_cols if c is not None]

    # 삼성전자 컬럼 확인
    if samsung_col not in df_cols:
        # log return 컬럼일 수도 있음
        for alt in ["samsung_log_return", "samsung_return", "t0_005930"]:
            if alt in df_cols:
                samsung_col = alt
                break

    print(f"[03] Tier2 컬럼: {len(tier2_return_cols)}개")
    print(f"[03] Tier1 컬럼: {len(tier1_return_cols)}개")
    print(f"[03] 삼성 컬럼 : {samsung_col}")
    print(f"[03] 검정 lag 범위: 1~{MAX_LAG}  BH alpha: {BH_ALPHA} (탐색) / 0.05 (보고)")

    # ─────────────────────────────────────────────────────────
    # [A] Tier 2 → Tier 1 Granger 검정 (cross-corr 사전 필터 적용)
    # ─────────────────────────────────────────────────────────
    pairs_a_all = [
        (t2, t1)
        for t2 in tier2_return_cols
        for t1 in tier1_return_cols
    ]
    pairs_a = [
        (t2, t1) for t2, t1 in pairs_a_all
        if _has_cross_correlation(stationary_df[t2], stationary_df[t1])
    ]
    print(f"[03] Tier2→Tier1 전체: {len(pairs_a_all)}쌍, cross-corr 통과: {len(pairs_a)}쌍 × lag{MAX_LAG} = {len(pairs_a)*MAX_LAG}회")

    results_a = Parallel(n_jobs=N_JOBS)(
        delayed(_run_one)(t2, t1, stationary_df, MAX_LAG)
        for t2, t1 in tqdm(pairs_a, desc="Tier2→Tier1")
    )
    flat_a = [row for sub in results_a for row in sub]

    # ─────────────────────────────────────────────────────────
    # [B] Tier 1 → 삼성전자 Granger 검정 (cross-corr 사전 필터 적용)
    # ─────────────────────────────────────────────────────────
    pairs_b_all = tier1_return_cols if samsung_col in df_cols else []
    pairs_b = [
        t1 for t1 in pairs_b_all
        if _has_cross_correlation(stationary_df[t1], stationary_df[samsung_col])
    ]
    print(f"[03] Tier1→삼성 전체: {len(pairs_b_all)}개, cross-corr 통과: {len(pairs_b)}개 × lag{MAX_LAG} = {len(pairs_b)*MAX_LAG}회")

    results_b = Parallel(n_jobs=N_JOBS)(
        delayed(_run_one)(t1, samsung_col, stationary_df, MAX_LAG)
        for t1 in tqdm(pairs_b, desc="Tier1→삼성")
    ) if pairs_b else []
    flat_b = [row for sub in results_b for row in sub]

    # ─────────────────────────────────────────────────────────
    # BH-FDR 다중 비교 보정
    # ─────────────────────────────────────────────────────────
    all_rows = flat_a + flat_b
    if not all_rows:
        print("[03] Granger 검정 결과 없음 — 데이터 확인 필요")
        return

    granger_df = pd.DataFrame(all_rows)

    # ── 쌍(pair) 단위 BH-FDR ─────────────────────────────────
    # 검정 단위(최대 2520)에 BH를 걸면 correction이 지나치게 엄격해진다.
    # 각 (cause, effect) 쌍의 min p_raw를 대표값으로 쓰고,
    # 쌍 단위(≤504)에 BH를 적용한다.
    pair_min = (
        granger_df.groupby(["cause", "effect"])["p_raw"]
        .min()
        .reset_index()
        .rename(columns={"p_raw": "p_pair_min"})
    )
    _, p_bh, _, _ = multipletests(pair_min["p_pair_min"].fillna(1.0).values, method="fdr_bh")
    pair_min["p_corrected"]      = p_bh.round(6)
    pair_min["significant"]      = pair_min["p_corrected"] < BH_ALPHA   # 탐색 기준 (0.10)
    pair_min["significant_strict"] = pair_min["p_corrected"] < 0.05     # 보고 기준 (0.05)

    granger_df = granger_df.merge(
        pair_min[["cause", "effect", "p_pair_min", "p_corrected",
                  "significant", "significant_strict"]],
        on=["cause", "effect"],
        how="left",
    )
    n_loose  = int(pair_min["significant"].sum())
    n_strict = int(pair_min["significant_strict"].sum())
    print(f"[03] 쌍 단위 BH 적용: {len(pair_min)}쌍 → 탐색(p<{BH_ALPHA}): {n_loose}개  보고(p<0.05): {n_strict}개")
    pass_rate = n_loose / max(len(pair_min), 1)
    if pass_rate < 0.02:
        print(f"⚠️ [03-WARN] 통과율 {pass_rate:.2%} < 2% → 데이터 신뢰성 또는 lag 범위 재검토")

    # 저장 (output_suffix 적용 — fold별 파일 구분 가능)
    granger_df.to_csv(
        PROCESSED / f"granger_results{output_suffix}.csv",
        index=False, encoding="utf-8-sig",
    )

    # ─────────────────────────────────────────────────────────
    # 유의한 연결만 추출 → granger_passed_features.csv
    # ─────────────────────────────────────────────────────────
    # 탐색 기준(BH_ALPHA=0.10)으로 엣지 구성, 보고서에는 significant_strict 별도 표기
    sig_pairs = pair_min[pair_min["significant"]][["cause", "effect", "p_corrected"]]

    # 각 유의 쌍에서 최적 lag (p_raw 최소 lag 선택)
    best_lag = (
        granger_df[granger_df["significant"]]
        .sort_values("p_raw")
        .groupby(["cause", "effect"])
        .first()
        .reset_index()[["cause", "effect", "lag", "p_raw", "f_stat"]]
    )
    best = sig_pairs.merge(best_lag, on=["cause", "effect"], how="left")
    best["weight"] = (1.0 / best["p_corrected"]).round(2)

    passed_features = pd.concat([
        best["cause"],
        best["effect"],
    ]).unique().tolist()

    pd.DataFrame({"feature": passed_features}).to_csv(
        PROCESSED / f"granger_passed_features{output_suffix}.csv", index=False
    )

    # ─────────────────────────────────────────────────────────
    # granger_edge_weights.json  (인접 행렬 A 구성용)
    # ─────────────────────────────────────────────────────────
    edge_weights = {}
    for _, row in best.iterrows():
        key = f"{row['cause']} → {row['effect']}"
        edge_weights[key] = {
            "lag":         int(row["lag"]),
            "p_corrected": float(row["p_corrected"]),
            "weight":      float(row["weight"]),
        }

    edge_weights_path = PROCESSED / f"granger_edge_weights{output_suffix}.json"
    with open(edge_weights_path, "w", encoding="utf-8") as f:
        json.dump(edge_weights, f, ensure_ascii=False, indent=2)

    n_sig = best.shape[0]
    print(f"[03] 전체 검정 수       : {len(granger_df)}")
    print(f"[03] 유의 엣지 수 (BH) : {n_sig}")
    print(f"[03] 유의 피처 수       : {len(passed_features)}")
    print(f"[03] → {edge_weights_path.name} 엣지 예시:")
    for k, v in list(edge_weights.items())[:3]:
        print(f"     {k}: lag={v['lag']}, p={v['p_corrected']:.4f}, w={v['weight']:.1f}")

    return granger_df, best, edge_weights


if __name__ == "__main__":
    run()
    print("[03] 완료 → data/processed/ 확인")
