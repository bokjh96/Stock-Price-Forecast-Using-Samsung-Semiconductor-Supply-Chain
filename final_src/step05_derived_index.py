# ============================================================
# Step 05 : 파생 지수 생성
# Origin  : src/05_derived_index.py
# Input   : data/processed/clean_df.pkl
#           data/processed/features_after_vif.pkl
#           data/processed/meta_df.pkl
# Output  : data/processed/derived_indices.csv
#           data/processed/pca_components.pkl
# Note    : SPI / SDI / GSM 3개 파생 지수 + AI 밸류체인 모멘텀 4종 생성
#           look-ahead 방지: scaler/PCA는 첫 2/3 구간에만 fit
# ============================================================

import pickle
from pathlib import Path
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

TRAIN_FRAC  = 2 / 3
ROLL_WINDOW = 252


def build_spi(clean_df: pd.DataFrame) -> pd.Series:
    """SPI — 공급망 압박 지수 (KOSPI 반도체 + Book-to-Bill)"""
    spi_candidates = {
        "kospi_semi": "kospi_semi",
        "semi_bb":    "semi_bb",
    }
    avail = {k: v for k, v in spi_candidates.items() if v in clean_df.columns}

    if not avail:
        print("[05-SPI] 구성 컬럼 없음 → SPI=0 더미 반환")
        return pd.Series(0.0, index=clean_df.index, name="spi")

    sub = clean_df[[v for v in avail.values()]].pct_change().dropna()

    roll_min = sub.rolling(ROLL_WINDOW, min_periods=20).min().shift(1)
    roll_max = sub.rolling(ROLL_WINDOW, min_periods=20).max().shift(1)
    X_scaled = (sub - roll_min) / (roll_max - roll_min + 1e-9)
    X_scaled.columns = list(avail.keys())
    X_scaled = X_scaled.dropna()

    spi = pd.Series(X_scaled.mean(axis=1), name="spi").reindex(clean_df.index)
    print(f"[05-SPI] 구성 컬럼: {list(avail.keys())}, 길이: {len(spi.dropna())}")
    return spi


def build_sdi(clean_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    """SDI — 수급 불균형 지수 (외국인순매수Z + 공매도잔량Z + 거래량Z)"""
    all_codes = meta_df["종목코드"].dropna().unique()
    sdi_dict = {}

    for code in all_codes:
        fb_col  = f"fb_{code}"
        ss_col  = f"ss_{code}"
        vol_col = f"vol_{code}"
        parts   = {}

        if fb_col in clean_df.columns:
            fb  = clean_df[fb_col].dropna()
            mu  = fb.rolling(ROLL_WINDOW, min_periods=20).mean().shift(1)
            sig = fb.rolling(ROLL_WINDOW, min_periods=20).std().shift(1)
            parts["foreign_z"] = (fb - mu) / (sig + 1e-9)

        if ss_col in clean_df.columns:
            ss  = clean_df[ss_col].dropna()
            mu  = ss.rolling(ROLL_WINDOW, min_periods=20).mean().shift(1)
            sig = ss.rolling(ROLL_WINDOW, min_periods=20).std().shift(1)
            parts["short_z"] = (ss - mu) / (sig + 1e-9)

        if vol_col in clean_df.columns:
            vol = clean_df[vol_col].dropna()
            mu  = vol.rolling(ROLL_WINDOW, min_periods=20).mean().shift(1)
            sig = vol.rolling(ROLL_WINDOW, min_periods=20).std().shift(1)
            parts["vol_z"] = (vol - mu) / (sig + 1e-9)

        if parts:
            sdi_s = sum(parts.values())
            sdi_s.name = f"sdi_{code}"
            sdi_dict[code] = sdi_s.reindex(clean_df.index)

    sdi_df = pd.DataFrame(sdi_dict, index=clean_df.index)
    sdi_df.columns = [f"sdi_{c}" for c in sdi_df.columns]
    print(f"[05-SDI] 기업별 SDI 생성: {sdi_df.shape[1]}개")
    return sdi_df


GSM_EV_THRESHOLD = 0.6

_GSM_PRIORITY: list[tuple[str, str]] = [
    ("kospi_semi_return", "kospi_semi"),
    ("sox_ret",     "sox"),
    ("vix_chg",     "vix"),
    ("copper_ret",  "copper"),
    ("us10y_chg",   "us_10y"),
    ("usd_krw_chg", "usd_krw"),
]


def _select_gsm_features(available: dict, n_train: int) -> tuple[list[str], int]:
    from itertools import combinations
    cols = [k for k in [p[0] for p in _GSM_PRIORITY] if k in available]
    if len(cols) < 2:
        return cols, 1

    sub_df   = pd.DataFrame(available).dropna()
    train_df = sub_df.iloc[:n_train]
    best_pass: list[tuple[float, list[str]]] = []
    best_any:  tuple[float, list[str]] = (0.0, [])

    for r in range(2, len(cols) + 1):
        for combo in combinations(cols, r):
            X_train = train_df[list(combo)].values
            if len(X_train) < 100:
                continue
            ev = (PCA(n_components=1)
                  .fit(StandardScaler().fit_transform(X_train))
                  .explained_variance_ratio_[0])
            if ev >= GSM_EV_THRESHOLD:
                best_pass.append((ev, list(combo)))
            if ev > best_any[0]:
                best_any = (ev, list(combo))

    if best_pass:
        return max(best_pass, key=lambda t: (len(t[1]), t[0]))[1], 1

    best_cols = best_any[1] if best_any[1] else cols
    print(f"[05-GSM] PCA 설명분산 {best_any[0]:.3f} < {GSM_EV_THRESHOLD} → 2성분으로 확장")
    return best_cols, 2


def build_gsm(clean_df: pd.DataFrame) -> tuple[pd.DataFrame | pd.Series, object]:
    """GSM — 글로벌 반도체 모멘텀 (PCA 1성분)"""
    available = {
        name: clean_df[col].pct_change()
        for name, col in _GSM_PRIORITY
        if col in clean_df.columns
    }

    if not available:
        print("[05-GSM] 구성 컬럼 없음 → GSM=0 더미 반환")
        return pd.Series(0.0, index=clean_df.index, name="gsm"), None

    sub_full = pd.DataFrame(available).dropna()
    n_train  = max(int(len(sub_full) * TRAIN_FRAC), 100)

    selected, n_comp = _select_gsm_features(available, n_train)
    if not selected:
        return pd.Series(0.0, index=clean_df.index, name="gsm"), None

    sub       = pd.DataFrame({k: available[k] for k in selected}).dropna()
    sub_train = sub.iloc[:n_train]

    scaler = StandardScaler()
    pca    = PCA(n_components=n_comp)
    scaler.fit(sub_train)
    pca.fit(scaler.transform(sub_train))
    scores    = pca.transform(scaler.transform(sub))
    explained = pca.explained_variance_ratio_[0]

    print(f"[05-GSM] 선택 컬럼: {selected}")
    print(f"[05-GSM] PCA 설명분산: {explained:.3f}")

    pca_artifact = {
        "scaler": scaler, "pca": pca,
        "explained_variance": explained,
        "features": selected, "n_components": n_comp,
    }

    if n_comp == 2:
        gsm_1 = pd.Series(scores[:, 0], index=sub.index, name="gsm_1").reindex(clean_df.index)
        gsm_2 = pd.Series(scores[:, 1], index=sub.index, name="gsm_2").reindex(clean_df.index)
        return pd.concat([gsm_1, gsm_2], axis=1), pca_artifact

    gsm = pd.Series(scores[:, 0], index=sub.index, name="gsm").reindex(clean_df.index)
    return gsm, pca_artifact


def build_ai_momentum(clean_df: pd.DataFrame) -> pd.DataFrame:
    """AI 밸류체인 모멘텀 + 스프레드 4종
       cloud_big4_ret, k_hbm_ret, spread_ai_polarization, spread_nvda_disconnect
    """
    idx    = clean_df.index
    result = pd.DataFrame(index=idx)

    def _ret(col: str):
        return clean_df[col].pct_change() if col in clean_df.columns else None

    big4_cols = [c for c in ["aig_msft", "aig_googl", "aig_amzn", "aig_meta"]
                 if c in clean_df.columns]
    result["cloud_big4_ret"] = (clean_df[big4_cols].pct_change().mean(axis=1)
                                if big4_cols else 0.0)

    khbm_cols = [c for c in ["khbm_042700", "khbm_007660", "khbm_058470", "khbm_095340"]
                 if c in clean_df.columns]
    result["k_hbm_ret"] = (clean_df[khbm_cols].pct_change().mean(axis=1)
                           if khbm_cols else 0.0)

    kospi_ret = _ret("kospi_semi")
    result["spread_ai_polarization"] = (result["k_hbm_ret"] - kospi_ret
                                        if kospi_ret is not None else 0.0)

    nvda_ret = _ret("aig_nvda")
    dram_ret = _ret("dram")
    result["spread_nvda_disconnect"] = (nvda_ret - dram_ret
                                        if nvda_ret is not None and dram_ret is not None
                                        else 0.0)

    avail = [c for c in result.columns if result[c].abs().sum() > 0]
    print(f"[05-AI] 생성 완료: {avail}")
    return result


def run():
    clean_df = pd.read_pickle(PROCESSED / "clean_df.pkl")
    meta_df  = pd.read_pickle(PROCESSED / "meta_df.pkl")

    spi              = build_spi(clean_df)
    sdi_df           = build_sdi(clean_df, meta_df)
    gsm_result, pca_ = build_gsm(clean_df)
    ai_mom           = build_ai_momentum(clean_df)

    derived = pd.DataFrame(index=clean_df.index)
    derived["spi"] = spi
    if isinstance(gsm_result, pd.DataFrame):
        for col in gsm_result.columns:
            derived[col] = gsm_result[col]
    else:
        derived["gsm"] = gsm_result
    for col in sdi_df.columns:
        derived[col] = sdi_df[col]
    for col in ai_mom.columns:
        derived[col] = ai_mom[col]

    derived.to_csv(PROCESSED / "derived_indices.csv", encoding="utf-8-sig")

    pca_artifact = {"gsm": pca_} if pca_ else {}
    with open(PROCESSED / "pca_components.pkl", "wb") as f:
        pickle.dump(pca_artifact, f)

    print(f"[05] 파생 지수 컬럼 수  : {derived.shape[1]}")
    print(f"[05] 인덱스 길이        : {len(derived)}")
    return derived


if __name__ == "__main__":
    run()
    print("[05] 완료 → data/processed/derived_indices.csv 확인")