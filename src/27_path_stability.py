"""
STEP 5: Train/Test 경로별 안정성 검증 (Path Stability Analysis)
26_path_inference.py에서 선택된 경로가 Test 기간에서도 동일한 부호와 유의성을 유지하는지 검증.

SPLIT_MODE:
  "full"    : Train 2019~2024 / Test 2024~  (26_path_inference full 모드와 쌍)
  "posthbm" : Train 2023-07~2024-07 / Test 2024-07~  (07k/07n 전략과 일관성 확보)

출력: data/processed/path_stability_{mode}.csv
      data/processed/path_stability_summary_{mode}.json
"""

import json
import pickle
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ── 분할 모드 설정 ────────────────────────────────────────────
SPLIT_MODE = "posthbm"   # "posthbm" | "full"  ← 26_path_inference.py와 동일하게 유지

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

HAC_MAXLAGS = 5
P_SIG       = 0.05

OUT_DIR    = Path("data/processed")
OUT_SUFFIX = f"_{SPLIT_MODE}"
# ──────────────────────────────────────────────────────────────


def ols_with_hac(X: pd.DataFrame, y: pd.Series, maxlags: int = HAC_MAXLAGS):
    Xc = sm.add_constant(X, has_constant="add")
    return sm.OLS(y, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})


def period_ols_results(X_sc, y, selected_cols, label):
    X_sel = X_sc[selected_cols].copy()
    valid = X_sel.notna().all(axis=1)
    X_sel = X_sel[valid]
    y_sel = y.loc[X_sel.index]
    if len(y_sel) < len(selected_cols) + 2:
        print(f"  [{label}] 샘플 부족 ({len(y_sel)} < {len(selected_cols)+2})")
        return pd.DataFrame()
    model  = ols_with_hac(X_sel, y_sel)
    params = model.params[1:]
    pvals  = model.pvalues[1:]
    ci     = model.conf_int().iloc[1:]
    rows = []
    for col in selected_cols:
        if col in params.index:
            rows.append({
                "feature":          col,
                f"beta_{label}":    float(params[col]),
                f"p_{label}":       float(pvals[col]),
                f"ci_low_{label}":  float(ci.loc[col, 0]),
                f"ci_high_{label}": float(ci.loc[col, 1]),
            })
    return pd.DataFrame(rows)


def r2_score(y_true, y_pred):
    ss_r = np.sum((y_true - y_pred) ** 2)
    ss_t = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_r / ss_t) if ss_t > 0 else np.nan


def main():
    # ── 데이터 로드 ──
    feat_df  = pickle.load(open(OUT_DIR / "path_features.pkl", "rb"))
    labels   = pickle.load(open(OUT_DIR / "path_labels.pkl", "rb"))

    summary_path = OUT_DIR / f"path_inference_summary{OUT_SUFFIX}.json"
    with open(summary_path, encoding="utf-8") as f:
        infer_summary = json.load(f)

    selected_cols = infer_summary["selected_features"]
    print(f"[{SPLIT_MODE}] Train에서 선택된 경로: {len(selected_cols)}개")

    feat_df.index = pd.to_datetime(feat_df.index)
    labels["date"] = pd.to_datetime(labels["date"])
    labels = labels.set_index("date")
    y_all  = labels["car"]

    common_idx = feat_df.index.intersection(y_all.index)
    feat_df = feat_df.loc[common_idx]
    y_all   = y_all.loc[common_idx]

    # ── 분할 ──
    mask_tr = (feat_df.index >= pd.Timestamp(TRAIN_START)) & \
              (feat_df.index <  pd.Timestamp(TRAIN_END))
    mask_te = feat_df.index >= pd.Timestamp(TEST_START)

    # ── 가용 컬럼 확인 ──
    available_cols = [c for c in selected_cols if c in feat_df.columns]
    missing_cols   = [c for c in selected_cols if c not in feat_df.columns]
    if missing_cols:
        print(f"경고: selected 중 features에 없는 컬럼: {missing_cols}")

    X_tr_raw = feat_df.loc[mask_tr, available_cols].fillna(0)
    X_te_raw = feat_df.loc[mask_te, available_cols].fillna(0)

    print(f"  Train {len(X_tr_raw)} | Test {len(X_te_raw)}")

    # ── 스케일러: Train에서 fit ──
    scaler  = StandardScaler()
    X_tr_sc = pd.DataFrame(
        scaler.fit_transform(X_tr_raw),
        index=X_tr_raw.index, columns=available_cols
    )
    X_te_sc = pd.DataFrame(
        scaler.transform(X_te_raw),
        index=X_te_raw.index, columns=available_cols
    )

    # ── OLS: Train / Test ──
    res_tr = period_ols_results(X_tr_sc, y_all[mask_tr], available_cols, "train")
    res_te = period_ols_results(X_te_sc, y_all[mask_te], available_cols, "test")

    if res_tr.empty or res_te.empty:
        print("OLS 결과 불충분. 종료.")
        return

    # ── 결합 ──
    stability = res_tr.merge(res_te, on="feature", how="outer")
    stability["sig_train"]    = stability["p_train"] < P_SIG
    stability["sig_test"]     = stability["p_test"]  < P_SIG
    stability["stable"]       = stability["sig_train"] & stability["sig_test"]
    stability["sign_match"]   = (
        np.sign(stability["beta_train"]) == np.sign(stability["beta_test"])
    )
    stability["strong_stable"] = stability["stable"] & stability["sign_match"]

    paths_meta = pd.read_csv(OUT_DIR / "paths_enumerated.csv")
    stability["path_id"] = stability["feature"].str.split("_").str[0]
    stability = stability.merge(
        paths_meta[["path_id", "path_label", "path_type"]],
        on="path_id", how="left"
    )

    out_csv = OUT_DIR / f"path_stability{OUT_SUFFIX}.csv"
    stability.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"{out_csv.name} saved")

    # ── R²(Test in-sample) ──
    X_te_sel  = X_te_sc[available_cols]
    valid_te  = X_te_sel.notna().all(axis=1)
    y_te      = y_all[mask_te].loc[X_te_sel[valid_te].index]
    model_te  = ols_with_hac(X_te_sel[valid_te], y_te)
    r2_test   = r2_score(y_te.values, model_te.fittedvalues.values)

    # ── 요약 ──
    train_sig_set = set(stability[stability["sig_train"]]["feature"].tolist())
    test_sig_set  = set(stability[stability["sig_test"]]["feature"].tolist())
    stable_set    = train_sig_set & test_sig_set
    decayed_set   = train_sig_set - test_sig_set
    n_strong      = int(stability["strong_stable"].sum())

    summary = {
        "split_mode":       SPLIT_MODE,
        "train_period":     f"{TRAIN_START} ~ {TRAIN_END}",
        "test_period":      f"{TEST_START} ~",
        "n_selected_paths": len(selected_cols),
        "n_paths_analyzed": len(available_cols),
        "n_train":          int(mask_tr.sum()),
        "n_test":           int(mask_te.sum()),
        "n_sig_train":      len(train_sig_set),
        "n_sig_test":       len(test_sig_set),
        "n_stable":         len(stable_set),
        "n_strong_stable":  n_strong,
        "n_decayed":        len(decayed_set),
        "r2_test_insample": round(float(r2_test), 4) if not np.isnan(r2_test) else None,
        "stable_paths":     sorted(stable_set),
        "decayed_paths":    sorted(decayed_set),
        "p_sig_threshold":  P_SIG,
    }
    out_json = OUT_DIR / f"path_stability_summary{OUT_SUFFIX}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[Train/Test 안정성 결과] ({SPLIT_MODE})")
    print(f"  분석 경로 수         : {len(available_cols)}")
    print(f"  Train 유의 (p<0.05)  : {len(train_sig_set)}")
    print(f"  Test  유의 (p<0.05)  : {len(test_sig_set)}")
    print(f"  안정 경로 (교집합)   : {len(stable_set)}")
    print(f"  강안정 (부호일치+유의): {n_strong}")
    print(f"  소멸 경로            : {len(decayed_set)}")
    print(f"  R2 (Test in-sample)  : "
          f"{'N/A' if np.isnan(r2_test) else f'{r2_test:.4f}'}")

    if stability.empty:
        return
    stbl = stability[stability["stable"]]
    if not stbl.empty:
        print(f"\n  안정 경로:")
        for _, row in stbl.iterrows():
            sm_mark = "★" if row["strong_stable"] else " "
            print(f"  {sm_mark} {row['feature']}  "
                  f"beta_tr={row['beta_train']:.4f} p_tr={row['p_train']:.4f} | "
                  f"beta_te={row['beta_test']:.4f} p_te={row['p_test']:.4f} "
                  f"sign={'O' if row['sign_match'] else 'X'}")


if __name__ == "__main__":
    main()