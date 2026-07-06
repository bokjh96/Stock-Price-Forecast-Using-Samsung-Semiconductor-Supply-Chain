# ============================================================
# Script : 06b_k_selection.py  (파일명: 07_k_selection.py)
# Input  : data/processed/returns_df.pkl
#          data/processed/derived_indices.csv
#          data/processed/meta_df.pkl
# Output : data/processed/labels.csv            (optimal K 적용, 덮어씀)
#          data/processed/k_selection_result.json
#
# [Bottom-up 구조]
#   K = Tier 2 이벤트 탐지 임계치 (tier2 수익률 기준 K×σ)
#   평가 기준: 각 K에서 생성되는 Tier 2 이벤트 수 + 삼성전자 CAR 기반 레이블 분포
#
# 실행 순서:
#   python src/06e_tier2_event_detection.py   ← K 선택 전 (선택적)
#   python src/07_k_selection.py              ← K 탐색 & tier2_event_dates.csv 갱신
#   python src/06_label_generation.py         ← 최적 K로 Samsung CAR 계산
# ============================================================

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score, roc_auc_score
from xgboost import XGBClassifier

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
SRC       = Path(__file__).parent

# ── 하이퍼파라미터 ────────────────────────────────────────────
K_CANDIDATES: list[float] = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
LOOKBACK              = 20      # Rolling 통계 윈도우 (거래일)
SPI_LOOKBACK          = 60      # SPI rolling 윈도우
SPI_SIGMA_MULT        = 1.5     # SPI 임계치 배수
MIN_EVENT_GAP         = 5       # 최소 이벤트 간격 (거래일)
ESTIMATION_WINDOW     = 250     # Market Model 추정 윈도우
CAR_HORIZON           = 5       # K 평가용 CAR horizon
MIN_NON_NEUTRAL_RATIO = 0.25    # (Class0 + Class2) 최소 비율 — kospi_semi 특성 반영
K_LABEL_DEFAULT       = 1.0     # Samsung CAR → 3-class 레이블 임계치 (σ 배수)
SCORE_AUC_WEIGHT      = 0.5
SCORE_F1_WEIGHT       = 0.3
SCORE_BALANCE_WEIGHT  = 0.2
K_FALLBACK            = 1.5
TRAIN_RATIO           = 0.70
VAL_RATIO             = 0.15
TRAIN_END_DATE        = pd.Timestamp("2024-01-01")
VAL_END_DATE          = pd.Timestamp("2025-01-01")


# ─────────────────────────────────────────────────────────────
# Tier 2 이벤트 탐지 (06e 로직 인라인)
# ─────────────────────────────────────────────────────────────

def _detect_tier2_events(tier2_returns: pd.DataFrame, K: float) -> pd.DataFrame:
    by_date: dict[pd.Timestamp, list[dict]] = {}
    for col in tier2_returns.columns:
        s         = tier2_returns[col].dropna()
        roll_mean = s.rolling(LOOKBACK).mean()
        roll_std  = s.rolling(LOOKBACK).std()
        upper     = roll_mean + K * roll_std
        lower     = roll_mean - K * roll_std
        for date in s.index[s > upper]:
            by_date.setdefault(date, []).append(
                {"event_type": "tier2_positive", "col": col, "ret": float(s.loc[date])}
            )
        for date in s.index[s < lower]:
            by_date.setdefault(date, []).append(
                {"event_type": "tier2_negative", "col": col, "ret": float(s.loc[date])}
            )

    records = []
    for date, signals in sorted(by_date.items()):
        best = max(signals, key=lambda x: abs(x["ret"]))
        records.append({"date": date, "event_type": best["event_type"]})
    return pd.DataFrame(records)


def _detect_spi_events(spi: pd.Series) -> pd.DataFrame:
    roll_mean = spi.rolling(SPI_LOOKBACK).mean()
    roll_std  = spi.rolling(SPI_LOOKBACK).std()
    upper     = roll_mean + SPI_SIGMA_MULT * roll_std
    lower     = roll_mean - SPI_SIGMA_MULT * roll_std
    records = []
    for date in spi.index[spi > upper]:
        records.append({"date": date, "event_type": "spi_stress"})
    for date in spi.index[spi < lower]:
        records.append({"date": date, "event_type": "spi_relief"})
    return pd.DataFrame(records)


_TYPE_PRIORITY = ["tier2_positive", "tier2_negative", "spi_stress", "spi_relief"]


def _merge_and_filter(tier2_df: pd.DataFrame, spi_df: pd.DataFrame) -> pd.DataFrame:
    frames = [df for df in [tier2_df, spi_df] if not df.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "event_type"])
    combined = pd.concat(frames, ignore_index=True).sort_values("date")
    combined["_pri"] = combined["event_type"].map(
        lambda e: _TYPE_PRIORITY.index(e) if e in _TYPE_PRIORITY else len(_TYPE_PRIORITY)
    )
    combined = (combined
                .sort_values(["date", "_pri"])
                .drop_duplicates(subset=["date"], keep="first")
                .drop(columns=["_pri"])
                .reset_index(drop=True))
    # 최소 간격 필터
    keep = []
    last_date = None
    for _, row in combined.iterrows():
        if last_date is None or (row["date"] - last_date).days >= MIN_EVENT_GAP:
            keep.append(True)
            last_date = row["date"]
        else:
            keep.append(False)
    return combined[keep].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# Samsung CAR 계산 (06 로직 인라인)
# ─────────────────────────────────────────────────────────────

def _compute_car(
    event_date: pd.Timestamp,
    samsung_ret: pd.Series,
    kospi_ret: pd.Series,
    horizon: int = CAR_HORIZON,
) -> float | None:
    if event_date not in samsung_ret.index:
        return None
    idx       = samsung_ret.index.get_loc(event_date)
    est_start = max(0, idx - ESTIMATION_WINDOW)
    est_end   = max(0, idx - 10)
    if est_end - est_start < 30:
        return None

    sam_est = samsung_ret.iloc[est_start:est_end].values.reshape(-1, 1)
    kos_est = kospi_ret.iloc[est_start:est_end].values.reshape(-1, 1)
    valid   = ~(np.isnan(sam_est.flatten()) | np.isnan(kos_est.flatten()))
    if valid.sum() < 30:
        return None

    model = LinearRegression()
    model.fit(kos_est[valid], sam_est[valid])

    ev_start = idx + 1
    ev_end   = min(idx + horizon + 1, len(samsung_ret))
    if ev_end <= ev_start:
        return None

    sam_ev = samsung_ret.iloc[ev_start:ev_end].values.reshape(-1, 1)
    kos_ev = kospi_ret.iloc[ev_start:ev_end].values.reshape(-1, 1)
    valid_ev = ~(np.isnan(sam_ev.flatten()) | np.isnan(kos_ev.flatten()))
    if valid_ev.sum() == 0:
        return None

    ar = sam_ev[valid_ev].flatten() - model.predict(kos_ev[valid_ev]).flatten()
    return float(ar.sum())


# ─────────────────────────────────────────────────────────────
# 주어진 K로 이벤트 탐지 + Samsung CAR 레이블 생성
# ─────────────────────────────────────────────────────────────

def _build_car_df(
    K: float,
    tier2_returns: pd.DataFrame,
    spi: pd.Series,
    samsung_ret: pd.Series,
    kospi_ret: pd.Series,
    kospi_std: pd.Series,
) -> pd.DataFrame | None:
    """K값으로 Tier 2 이벤트 탐지 → Samsung CAR 계산 → 3-class 레이블 반환."""
    tier2_df = _detect_tier2_events(tier2_returns, K)
    spi_df   = _detect_spi_events(spi.reindex(tier2_returns.index).dropna()
                                  ) if not spi.empty else pd.DataFrame()
    event_df = _merge_and_filter(tier2_df, spi_df)

    if event_df.empty:
        return None

    median_std = float(kospi_std.dropna().median())
    records = []
    n_dates = len(samsung_ret)

    for _, ev in event_df.iterrows():
        d = ev["date"]
        if d not in samsung_ret.index:
            continue
        idx_pos = samsung_ret.index.get_loc(d)
        if idx_pos + CAR_HORIZON >= n_dates:
            continue

        car = _compute_car(d, samsung_ret, kospi_ret)
        if car is None:
            continue

        sigma_t = float(kospi_std.get(d, np.nan))
        if np.isnan(sigma_t) or sigma_t == 0:
            sigma_t = median_std

        tau   = K_LABEL_DEFAULT * sigma_t
        label = 2 if car > tau else (0 if car < -tau else 1)

        records.append({
            "date":      d,
            "event_type": ev["event_type"],
            "car":       car,
            "sigma_t":   sigma_t,
            "label":     label,
        })

    if not records:
        return None

    return pd.DataFrame(records)


# ─────────────────────────────────────────────────────────────
# 피처 조립 (t-1 기준, Data Leakage 방지)
# ─────────────────────────────────────────────────────────────

def _build_features(
    car_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    spi: pd.Series,
    kospi_std: pd.Series,
    tier2_ret_cols: list[str],
) -> pd.DataFrame:
    sam_ret = returns_df["samsung"] if "samsung" in returns_df.columns else pd.Series(dtype=float)

    rows: list[dict] = []
    valid_idx: list[int] = []

    for idx, ev in car_df.iterrows():
        d = ev["date"]
        if d not in returns_df.index:
            continue
        pos = returns_df.index.get_loc(d)
        if pos == 0:
            continue
        prev = returns_df.index[pos - 1]

        t2_ret = returns_df[tier2_ret_cols].loc[prev].mean() if tier2_ret_cols else np.nan
        rows.append({
            "sam_ret_t1"   : float(sam_ret.get(prev, np.nan)),
            "t2_avg_ret_t1": float(t2_ret) if not np.isnan(t2_ret) else np.nan,
            "spi_t1"       : float(spi.get(prev, np.nan)) if not spi.empty else np.nan,
            "kospi_std"    : float(kospi_std.get(d, np.nan)),
            "is_t2_pos"    : int(ev["event_type"] == "tier2_positive"),
            "is_t2_neg"    : int(ev["event_type"] == "tier2_negative"),
            "is_spi_stress": int(ev["event_type"] == "spi_stress"),
        })
        valid_idx.append(idx)

    return pd.DataFrame(rows, index=valid_idx)


# ─────────────────────────────────────────────────────────────
# 단일 K 평가
# ─────────────────────────────────────────────────────────────

def _evaluate_k(k: float, car_df: pd.DataFrame, feature_df: pd.DataFrame) -> dict | None:
    y_all = car_df.loc[feature_df.index, "label"].values
    X_all = feature_df.values

    counts = pd.Series(y_all).value_counts(normalize=True)
    non_neutral = float(counts.get(0, 0.0) + counts.get(2, 0.0))
    if non_neutral < MIN_NON_NEUTRAL_RATIO:
        return None

    dates   = pd.to_datetime(car_df.loc[feature_df.index, "date"])
    n_train = int((dates < TRAIN_END_DATE).sum())
    n_val   = int(((dates >= TRAIN_END_DATE) & (dates < VAL_END_DATE)).sum())
    if n_train < 5 or n_val == 0:
        n       = len(X_all)
        n_train = int(n * TRAIN_RATIO)
        n_val   = int(n * VAL_RATIO)
    if n_val == 0 or len(np.unique(y_all[:n_train])) < 2:
        return None

    X_tr, y_tr = X_all[:n_train],               y_all[:n_train]
    X_va, y_va = X_all[n_train:n_train+n_val],   y_all[n_train:n_train+n_val]

    clf = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1,
                        random_state=42, verbosity=0)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_va)
    y_prob = clf.predict_proba(X_va)

    f1 = float(f1_score(y_va, y_pred, average="macro", zero_division=0))

    classes = sorted(set(np.concatenate([y_tr, y_va])))
    try:
        if len(np.unique(y_va)) < 2:
            auc = 0.5
        elif len(classes) == 2:
            pos_idx = int(np.where(clf.classes_ == classes[1])[0][0])
            auc = float(roc_auc_score(y_va, y_prob[:, pos_idx]))
        else:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_va, classes=clf.classes_)
            auc   = float(roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        auc = 0.5

    class_dist    = np.bincount(y_all, minlength=3) / len(y_all)
    entropy       = -np.sum(class_dist * np.log(class_dist + 1e-10))
    balance_score = float(entropy / np.log(3))

    auc_eff = max(auc, 1.0 - auc)
    score   = (SCORE_AUC_WEIGHT * auc_eff
               + SCORE_F1_WEIGHT * f1
               + SCORE_BALANCE_WEIGHT * balance_score)

    return {
        "k"                : k,
        "n_events"         : len(car_df),
        "non_neutral_ratio": round(non_neutral, 4),
        "label_dist"       : {int(c): round(float(v), 4) for c, v in counts.items()},
        "f1_macro"         : round(f1, 4),
        "roc_auc"          : round(auc, 4),
        "roc_auc_eff"      : round(auc_eff, 4),
        "balance_score"    : round(balance_score, 4),
        "score"            : round(score, 4),
    }


# ─────────────────────────────────────────────────────────────
# labels.csv 재생성 (선택된 K 적용)
# ─────────────────────────────────────────────────────────────

def _rebuild_labels_csv(car_df: pd.DataFrame) -> pd.DataFrame:
    """최종 car_df로 labels.csv 전체를 재구성."""
    rows = []
    for _, ev in car_df.iterrows():
        rows.append({
            "date":             ev["date"],
            "event_type":       ev["event_type"],
            "CAR_5":            round(ev["car"], 6),
            "label":            int(ev["label"]),
            "sigma_t":          round(ev["sigma_t"], 6),
            "tau":              round(K_LABEL_DEFAULT * ev["sigma_t"], 6),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 메인
# ─────────────────────────────────────────────────────────────

def run() -> tuple[float, pd.DataFrame]:
    returns_df = pd.read_pickle(PROCESSED / "returns_df.pkl")
    meta_df    = pd.read_pickle(PROCESSED / "meta_df.pkl")

    derived_path = PROCESSED / "derived_indices.csv"
    spi = (pd.read_csv(derived_path, index_col=0, parse_dates=True).get("spi", pd.Series())
           if derived_path.exists() else pd.Series(dtype=float))

    kospi_col = next((c for c in ["kospi", "kospi_semi"] if c in returns_df.columns), None)
    kospi_ret = returns_df[kospi_col] if kospi_col else returns_df.get("samsung", pd.Series())
    kospi_std = kospi_ret.rolling(LOOKBACK).std()

    samsung_ret   = returns_df["samsung"] if "samsung" in returns_df.columns else pd.Series(dtype=float)
    tier2_codes   = meta_df.loc[meta_df["tier"] == 2, "종목코드"].dropna().tolist()
    tier2_ret_cols = [f"t2_{c}" for c in tier2_codes if f"t2_{c}" in returns_df.columns]
    tier2_returns  = returns_df[tier2_ret_cols]

    print(f"[06b] K 후보 평가 (Tier 2 이벤트 탐지 임계치)")
    print(f"{'k':>5}  {'n_events':>8}  {'non_neut':>8}  {'F1':>6}  {'AUC':>6}  {'balance':>7}  {'score':>6}")

    results: list[dict] = []
    best_car_df: pd.DataFrame | None = None

    for k in K_CANDIDATES:
        car_df = _build_car_df(k, tier2_returns, spi, samsung_ret, kospi_ret, kospi_std)
        if car_df is None or len(car_df) < 20:
            print(f"{k:>5.2f}  이벤트 수 부족 (< 20)")
            continue

        feature_df = _build_features(car_df, returns_df, spi, kospi_std, tier2_ret_cols)
        if feature_df.empty:
            print(f"{k:>5.2f}  피처 구성 실패")
            continue

        result = _evaluate_k(k, car_df, feature_df)
        if result is None:
            counts = pd.Series(car_df["label"].values).value_counts(normalize=True)
            non_neutral = float(counts.get(0, 0.0) + counts.get(2, 0.0))
            print(f"{k:>5.2f}  {len(car_df):>8}  필터 미통과 (non_neut={non_neutral:.1%})")
        else:
            results.append({**result, "_car_df": car_df})
            print(f"{k:>5.2f}  {result['n_events']:>8}  "
                  f"{result['non_neutral_ratio']:>7.1%}  "
                  f"{result['f1_macro']:>6.4f}  {result['roc_auc']:>6.4f}  "
                  f"{result['balance_score']:>7.4f}  {result['score']:>6.4f}")

    # 최적 K 선택
    if results:
        best = max(results, key=lambda r: r["score"])
        optimal_k  = best["k"]
        best_car_df = best.pop("_car_df")
        # _car_df 제거 후 다른 result에서도 제거
        for r in results:
            r.pop("_car_df", None)
        print(f"\n[06b] 최적 K = {optimal_k}  (Score={best['score']:.4f}) ←")
        if best["roc_auc"] < 0.55:
            print(f"⚠️ [06b] K={optimal_k}의 AUC={best['roc_auc']:.4f} < 0.55")
    else:
        optimal_k = K_FALLBACK
        best = {"k": optimal_k, "note": f"모든 후보 필터 미통과 → 기본값 K={K_FALLBACK}"}
        print(f"\n[06b] 모든 K 후보 필터 미통과 → K={K_FALLBACK} 사용")
        # fallback: K_FALLBACK으로 car_df 생성
        best_car_df = _build_car_df(
            optimal_k, tier2_returns, spi, samsung_ret, kospi_ret, kospi_std
        )

    # labels.csv 갱신 (06_label_generation.py가 06e 출력을 사용하므로 여기서는 참고용)
    if best_car_df is not None:
        # labels.csv는 06_label_generation.py가 덮어쓰므로 k_selection_result만 저장
        dist      = pd.Series(best_car_df["label"].values).value_counts().sort_index().to_dict()
        type_dist = best_car_df["event_type"].value_counts().to_dict()
        print(f"[06b] 레이블 분포    : {dist}  (0=하락, 1=보합, 2=상승)")
        print(f"[06b] event_type 분포: {type_dist}")
    else:
        dist = {}

    output = {
        "optimal_k"   : optimal_k,
        "label_dist"  : {str(cls): cnt for cls, cnt in dist.items()},
        "best"        : {k: v for k, v in best.items() if k != "_car_df"},
        "all_results" : [{k: v for k, v in r.items() if k != "_car_df"} for r in results],
        "note"        : "K는 Tier 2 이벤트 탐지 임계치 (Samsung CAR 기반 평가)",
    }
    with open(PROCESSED / "k_selection_result.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print("[06b] k_selection_result.json 저장 완료")
    print(f"[06b] ※ 최적 K={optimal_k}를 06e_tier2_event_detection.py에 적용하여 재실행하세요.")
    return optimal_k, best_car_df if best_car_df is not None else pd.DataFrame()


if __name__ == "__main__":
    run()
    print("[06b] 완료 → data/processed/k_selection_result.json 확인")
