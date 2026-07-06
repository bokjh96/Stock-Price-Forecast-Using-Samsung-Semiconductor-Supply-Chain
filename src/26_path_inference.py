"""
STEP 4: Lasso 회귀 + Post-Lasso OLS (경로별 beta/p-value/CI)
Samsung CAR_60 연속값을 종속변수로, 경로 피처를 독립변수로 회귀.

파이프라인:
  1. 상관계수 사전 스크리닝 (|r| Train 기준 Top-K 유지, posthbm 모드는 전체 사용)
  2. LassoCV 피처 선택 (선택된 경로 집합 확정)
  3. Post-Lasso OLS + HAC robust SE (beta/p/CI 산출)
  4. BH FDR 다중검정 보정

SPLIT_MODE:
  "full"    : Train 2019~2024 (전체 기간, n≈116), Test 2024~
  "posthbm" : Train 2023-07~2024-07 (Post-HBM 구간, n≈82), Test 2024-07~
              LassoCV에 전체 피처 직접 투입 (사전스크리닝 생략 — 방법론 편향 제거)

출력: data/processed/path_inference_{mode}.csv
      data/processed/path_inference_summary_{mode}.json
"""

import json
import pickle
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ── 분할 모드 설정 ────────────────────────────────────────────
SPLIT_MODE = "posthbm"   # "posthbm" | "full"

_SPLIT_CONFIGS = {
    "full": {
        "train_start": "2019-01-01",
        "train_end":   "2024-01-01",
        "test_start":  "2024-01-01",
    },
    "posthbm": {
        "train_start": "2023-07-01",
        "train_end":   "2024-07-01",
        "test_start":  "2024-07-01",
    },
}
_cfg        = _SPLIT_CONFIGS[SPLIT_MODE]
TRAIN_START = _cfg["train_start"]
TRAIN_END   = _cfg["train_end"]
TEST_START  = _cfg["test_start"]

# posthbm 모드: LassoCV에 전체 피처 직접 투입 (임의적인 상위 K 스크리닝 없음)
# full 모드: |r| 상위 K개로 사전 축소 (n=116 → 164D 적합 방지)
PRESCREENING_K = None if SPLIT_MODE == "posthbm" else 25

ALPHA_BH       = 0.10
HAC_MAXLAGS    = 5
LASSO_CV_FOLDS = 5
LASSO_N_ALPHAS = 100
MIN_NONZERO    = 3

OUT_DIR     = Path("data/processed")
OUT_SUFFIX  = f"_{SPLIT_MODE}"
# ──────────────────────────────────────────────────────────────


def ols_with_hac(X: pd.DataFrame, y: pd.Series, maxlags: int = HAC_MAXLAGS):
    Xc = sm.add_constant(X, has_constant="add")
    return sm.OLS(y, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def extract_results(model, feature_names):
    params = model.params[1:]
    pvals  = model.pvalues[1:]
    ci     = model.conf_int().iloc[1:]
    rows = []
    for name in feature_names:
        rows.append({
            "feature":  name,
            "beta":     float(params.get(name, np.nan)),
            "p_value":  float(pvals.get(name, np.nan)),
            "ci_low":   float(ci.loc[name, 0] if name in ci.index else np.nan),
            "ci_high":  float(ci.loc[name, 1] if name in ci.index else np.nan),
        })
    return pd.DataFrame(rows)


def r2_score(y_true, y_pred):
    ss_r = np.sum((y_true - y_pred) ** 2)
    ss_t = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_r / ss_t) if ss_t > 0 else np.nan


def main():
    # ── 로드 ──
    feat_df    = pickle.load(open(OUT_DIR / "path_features.pkl", "rb"))
    labels     = pickle.load(open(OUT_DIR / "path_labels.pkl", "rb"))
    paths_meta = pd.read_csv(OUT_DIR / "paths_enumerated.csv")

    feat_df.index       = pd.to_datetime(feat_df.index)
    labels["date"]      = pd.to_datetime(labels["date"])
    labels              = labels.set_index("date")
    y_all               = labels["car"]

    common_idx = feat_df.index.intersection(y_all.index)
    feat_df    = feat_df.loc[common_idx]
    y_all      = y_all.loc[common_idx]

    # ── 분할 ──
    mask_tr = (feat_df.index >= pd.Timestamp(TRAIN_START)) & \
              (feat_df.index <  pd.Timestamp(TRAIN_END))
    mask_te = feat_df.index >= pd.Timestamp(TEST_START)

    X_tr, y_tr = feat_df[mask_tr].copy(), y_all[mask_tr].copy()
    X_te, y_te = feat_df[mask_te].copy(), y_all[mask_te].copy()
    print(f"[{SPLIT_MODE}] Train {len(X_tr)} | Test {len(X_te)}")

    valid_tr = X_tr.notna().all(axis=1)
    X_tr, y_tr = X_tr[valid_tr], y_tr[valid_tr]
    print(f"Train (결측 제거 후): {len(X_tr)}")

    # ── 1단계: 사전 스크리닝 ──
    corr_series = X_tr.corrwith(y_tr).abs().sort_values(ascending=False).dropna()

    if PRESCREENING_K is not None:
        top_k_cols = corr_series.head(PRESCREENING_K).index.tolist()
        print(f"\n사전스크리닝 ({SPLIT_MODE}): 상위 {PRESCREENING_K}개 유지 "
              f"(전체 {len(corr_series)}개 중)")
    else:
        top_k_cols = corr_series.index.tolist()
        print(f"\n사전스크리닝 ({SPLIT_MODE}): 전체 {len(top_k_cols)}개 사용 "
              f"(LassoCV 직접 투입, 방법론 편향 없음)")

    print(f"  상위 5 |r|: {corr_series.head(5).round(4).to_dict()}")
    X_tr_top = X_tr[top_k_cols].fillna(0)

    # ── 표준화 ──
    scaler  = StandardScaler()
    X_tr_sc = pd.DataFrame(
        scaler.fit_transform(X_tr_top),
        index=X_tr_top.index, columns=top_k_cols
    )

    # ── 2단계: LassoCV 피처 선택 ──
    lasso = LassoCV(
        cv=LASSO_CV_FOLDS, n_alphas=LASSO_N_ALPHAS,
        random_state=42, max_iter=10000
    )
    lasso.fit(X_tr_sc, y_tr)

    selected_mask = np.abs(lasso.coef_) > 1e-8
    selected_cols = [c for c, m in zip(top_k_cols, selected_mask) if m]
    print(f"\nLasso alpha={lasso.alpha_:.6f}, 선택 경로: {len(selected_cols)}개")

    if len(selected_cols) < MIN_NONZERO:
        print(f"  선택 수 부족 → 상위 상관 {MIN_NONZERO}개 강제 사용")
        selected_cols = top_k_cols[:MIN_NONZERO]

    # ── 3단계: Post-Lasso OLS (Train) ──
    X_tr_sel   = X_tr_sc[selected_cols]
    ols_train  = ols_with_hac(X_tr_sel, y_tr)
    results_tr = extract_results(ols_train, selected_cols)

    # BH FDR 보정
    _, pvals_bh, _, _ = multipletests(
        results_tr["p_value"].fillna(1.0), alpha=ALPHA_BH, method="fdr_bh"
    )
    results_tr["p_value_bh"]     = pvals_bh
    results_tr["significant"]    = results_tr["p_value"]    < 0.05
    results_tr["significant_bh"] = results_tr["p_value_bh"] < ALPHA_BH

    # 경로 메타 병합
    results_tr["path_id"] = results_tr["feature"].str.split("_").str[0]
    results_tr = results_tr.merge(
        paths_meta[["path_id", "path_label", "path_type",
                    "composite_weight", "p_t2t1", "p_t1sam"]],
        on="path_id", how="left"
    )
    results_tr = results_tr.sort_values("beta", key=abs, ascending=False)

    out_csv = OUT_DIR / f"path_inference{OUT_SUFFIX}.csv"
    results_tr.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"{out_csv.name} saved")

    # ── R² ──
    r2_tr = r2_score(y_tr.values, ols_train.fittedvalues.values)

    def apply_model(X_raw, y_ref):
        avail  = [c for c in top_k_cols if c in X_raw.columns]
        valid  = X_raw[avail].notna().all(axis=1)
        X_raw  = X_raw[avail][valid].fillna(0)
        X_sc   = pd.DataFrame(
            scaler.transform(X_raw),
            index=X_raw.index, columns=avail
        )
        sel    = [c for c in selected_cols if c in X_sc.columns]
        y_sub  = y_ref.loc[X_sc.index]
        pred   = ols_train.predict(sm.add_constant(X_sc[sel], has_constant="add"))
        return r2_score(y_sub.values, pred.values)

    r2_te = apply_model(X_te, y_all)

    # ── 요약 ──
    n_sig    = int(results_tr["significant"].sum())
    n_sig_bh = int(results_tr["significant_bh"].sum())
    top_row  = results_tr.iloc[0] if len(results_tr) else {}

    summary = {
        "split_mode":              SPLIT_MODE,
        "train_period":            f"{TRAIN_START} ~ {TRAIN_END}",
        "test_period":             f"{TEST_START} ~",
        "n_train":                 int(len(X_tr)),
        "n_test":                  int(len(X_te)),
        "n_paths_enumerated":      int(len(paths_meta)),
        "prescreening_k":          PRESCREENING_K,
        "n_paths_screened":        len(top_k_cols),
        "n_paths_lasso_selected":  int(len(selected_cols)),
        "lasso_alpha":             float(lasso.alpha_),
        "n_significant_raw_p05":   n_sig,
        "n_significant_bh":        n_sig_bh,
        "alpha_bh":                ALPHA_BH,
        "r2_train":                round(r2_tr, 4) if not np.isnan(r2_tr) else None,
        "r2_test":                 round(r2_te, 4) if not np.isnan(r2_te) else None,
        "top_path":                str(top_row.get("path_label", "")),
        "top_beta":                round(float(top_row.get("beta", np.nan)), 4)
                                   if not pd.isna(top_row.get("beta", np.nan)) else None,
        "top_p":                   round(float(top_row.get("p_value", np.nan)), 4)
                                   if not pd.isna(top_row.get("p_value", np.nan)) else None,
        "selected_features":       selected_cols,
        "top25_corr":              corr_series.head(25).round(4).to_dict(),
    }
    out_json = OUT_DIR / f"path_inference_summary{OUT_SUFFIX}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[Train OLS 결과] ({SPLIT_MODE})")
    print(f"  스크리닝 후 피처 : {len(top_k_cols)}개")
    print(f"  Lasso 선택      : {len(selected_cols)}개")
    print(f"  유의 경로 p<0.05 : {n_sig}")
    print(f"  유의 경로 BH<0.10: {n_sig_bh}")
    print(f"  R2 Train / Test  : {r2_tr:.4f} / "
          f"{'N/A' if np.isnan(r2_te) else f'{r2_te:.4f}'}")
    print(f"\n  선택 경로 상세:")
    for _, row in results_tr.iterrows():
        sig = "**" if row["significant"] else "  "
        print(f"  {sig}[{row['path_id']}] {row.get('path_label','?')}  "
              f"beta={row['beta']:.4f}  p={row['p_value']:.4f}")


if __name__ == "__main__":
    main()