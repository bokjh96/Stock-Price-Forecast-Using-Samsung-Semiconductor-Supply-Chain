# ============================================================
# Script : 00_data_loader.py
# Input  : data/raw/ CSV 17개
# Output : data/processed/master_df.pkl
#          data/processed/returns_df.pkl
#          data/processed/meta_df.pkl
# Note   : t=0 기준 = Tier 2 Up-day / SPI 임계치 돌파
#          X는 t-1 데이터만 사용 (Data Leakage 방지)
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

RAW       = Path(__file__).parent.parent / "data" / "raw"
PROCESSED = Path(__file__).parent.parent / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# 한국 거래일 달력 — KOSPI 기준
# ─────────────────────────────────────────────────────────────

def get_kr_trading_days() -> pd.DatetimeIndex:
    """samsung_price.csv 날짜를 기준 달력으로 사용."""
    path = RAW / "samsung_price.csv"
    if not path.exists():
        raise FileNotFoundError(f"기준 파일 없음: {path}\ncollect_data.py 먼저 실행하세요.")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df.index


# ─────────────────────────────────────────────────────────────
# 개별 CSV 로더
# ─────────────────────────────────────────────────────────────

def _read_csv(path: Path, value_col: str = "close") -> pd.Series:
    """단일 컬럼 시계열 CSV 로드. 컬럼명은 소문자 통일."""
    if not path.exists():
        return pd.Series(dtype=float, name=path.stem)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower().strip() for c in df.columns]
    col = value_col if value_col in df.columns else df.columns[0]
    s = df[col].copy()
    s.name = path.stem
    return s


def _read_wide_csv(path: Path) -> pd.DataFrame:
    """wide format CSV (날짜 × 종목코드) 로드."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


# ─────────────────────────────────────────────────────────────
# 주가 → log return
# ─────────────────────────────────────────────────────────────

def to_log_return(price: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    # 거래정지일 거래량 0 → NaN 처리 후 계산 (log(0) = -inf 방지)
    safe = price.replace(0, np.nan)
    return np.log(safe / safe.shift(1))


# ─────────────────────────────────────────────────────────────
# 메인 로더
# ─────────────────────────────────────────────────────────────

def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trading_days = get_kr_trading_days()

    # ── 주가 ──────────────────────────────────────────────────
    samsung_raw = _read_csv(RAW / "samsung_price.csv", "close")
    tier1_raw   = _read_wide_csv(RAW / "tier1_prices.csv")
    tier2_raw   = _read_wide_csv(RAW / "tier2_prices.csv")

    # ── 반도체 지수 ───────────────────────────────────────────
    sox          = _read_csv(RAW / "sox_index.csv")
    kospi_semi   = _read_csv(RAW / "kospi_semiconductor.csv")
    # dram/nand: Micron(MU)/WDC 주가 — DRAM/NAND 현물가 대리변수.
    # 피어 오염 문제로 04_vif_check.py 에서 메인 피처 제외.
    # master_df/returns_df 에는 유지 → 09_robustness_check.py 에서 포함/제외 비교.
    dram         = _read_csv(RAW / "dram_spot_price.csv")
    nand         = _read_csv(RAW / "nand_spot_price.csv")

    # ── 매크로 ────────────────────────────────────────────────
    usd_krw      = _read_csv(RAW / "usd_krw.csv")
    us_10y       = _read_csv(RAW / "us_10y_yield.csv")
    vix          = _read_csv(RAW / "vix.csv")
    copper       = _read_csv(RAW / "copper_futures.csv")

    # ── 수급 (wide) ───────────────────────────────────────────
    foreign_buy  = _read_wide_csv(RAW / "foreign_net_buy.csv")
    inst_buy     = _read_wide_csv(RAW / "institution_net_buy.csv")
    short_sell   = _read_wide_csv(RAW / "short_sell_ratio.csv")
    volume       = _read_wide_csv(RAW / "volume_data.csv")

    # ── 공급망 특화 ───────────────────────────────────────────
    semi_bb       = _read_csv(RAW / "semi_book_bill.csv")
    short_ban     = _read_csv(RAW / "short_ban_dummy.csv")

    # ── AI 밸류체인 (Task 1 prepare_proxies.py 산출) ──────────
    ai_global_raw = _read_wide_csv(RAW / "ai_global_prices.csv")   # 글로벌: US 시장
    k_hbm_raw     = _read_wide_csv(RAW / "k_hbm_prices.csv")       # 국내: KR 시장

    # ─────────────────────────────────────────────────────────
    # 거래일 달력 기준으로 reindex → ffill(limit=5)
    # ─────────────────────────────────────────────────────────
    def align(s: pd.Series | pd.DataFrame, limit: int | None = 5) -> pd.Series | pd.DataFrame:
        """거래일 기준 reindex. limit=None이면 ffill 미적용(더미 변수용)."""
        if s.empty:
            return s
        aligned = s.reindex(trading_days)
        return aligned if limit is None else aligned.ffill(limit=limit)

    samsung_p = align(samsung_raw)

    # Tier wide format: 거래일 정렬
    tier1_p = align(tier1_raw) if not tier1_raw.empty else pd.DataFrame(index=trading_days)
    tier2_p = align(tier2_raw) if not tier2_raw.empty else pd.DataFrame(index=trading_days)

    # 주간/월간 데이터는 limit=20 으로 더 넉넉하게
    # ── 미국/글로벌 지표: reindex+ffill 후 shift(1) 로 한/미 시차 보정 ──
    # 한국 T일 장마감(15:30 KST) 시점에 미국 T일 장은 미개장(23:30 KST).
    # 따라서 T일에 사용 가능한 미국 데이터는 T-1 종가뿐 → shift(1) 필수.
    sox_a       = align(sox,       limit=10).shift(1)
    dram_a      = align(dram,      limit=20).shift(1)   # Micron(MU)
    nand_a      = align(nand,      limit=20).shift(1)   # WDC
    usd_krw_a   = align(usd_krw,   limit=5).shift(1)
    us_10y_a    = align(us_10y,    limit=5).shift(1)
    vix_a       = align(vix,       limit=5).shift(1)
    copper_a    = align(copper,    limit=5).shift(1)

    # ── 한국 지표: shift 없이 그대로 ──────────────────────────
    kospi_semi_a  = align(kospi_semi, limit=10)
    semi_bb_a     = align(semi_bb,    limit=30)
    short_ban_a   = align(short_ban,  limit=None)       # 더미: ffill 없이 당일 값 사용

    foreign_buy_a = align(foreign_buy) if not foreign_buy.empty  else pd.DataFrame(index=trading_days)
    inst_buy_a    = align(inst_buy)    if not inst_buy.empty     else pd.DataFrame(index=trading_days)
    short_sell_a  = align(short_sell)  if not short_sell.empty   else pd.DataFrame(index=trading_days)
    volume_a      = align(volume)      if not volume.empty        else pd.DataFrame(index=trading_days)

    # ── AI 밸류체인: 글로벌=shift(1), 국내=no shift ─────────
    ai_global_a = (align(ai_global_raw).shift(1)        # 미국 시장 → 1거래일 지연
                   if not ai_global_raw.empty
                   else pd.DataFrame(index=trading_days))
    k_hbm_a     = (align(k_hbm_raw)                    # 한국 시장 → shift 없음
                   if not k_hbm_raw.empty
                   else pd.DataFrame(index=trading_days))

    # ─────────────────────────────────────────────────────────
    # master_df: 원본 가격 기반 병합
    # ─────────────────────────────────────────────────────────
    master_parts = {
        "samsung":    samsung_p,
        "sox":        sox_a,
        "kospi_semi": kospi_semi_a,
        "dram":       dram_a,
        "nand":       nand_a,
        "usd_krw":    usd_krw_a,
        "us_10y":     us_10y_a,
        "vix":        vix_a,
        "copper":     copper_a,
        "semi_bb":    semi_bb_a,
        "short_ban":  short_ban_a,   # 공매도 금지 기간 더미 (0/1)
    }
    master_df = pd.DataFrame(master_parts, index=trading_days)

    # wide format 붙이기: 컬럼명에 prefix 추가
    for df_wide, prefix in [
        (tier1_p,      "t1_"),
        (tier2_p,      "t2_"),
        (foreign_buy_a,"fb_"),
        (inst_buy_a,   "ib_"),
        (short_sell_a, "ss_"),
        (volume_a,     "vol_"),
        (ai_global_a,  "aig_"),   # AI 글로벌 (US, shift 적용됨): aig_nvda, aig_tsm ...
        (k_hbm_a,      "khbm_"),  # 국내 HBM 밸류체인: khbm_042700 ...
    ]:
        if not df_wide.empty:
            df_wide.columns = [f"{prefix}{c}" for c in df_wide.columns]
            master_df = master_df.join(df_wide, how="left")

    master_df.index.name = "date"

    # ─────────────────────────────────────────────────────────
    # returns_df: log return 변환
    # ─────────────────────────────────────────────────────────
    # 더미/수급 컬럼은 log return 변환 제외
    _no_return = ("fb_", "ib_", "ss_", "short_ban")
    price_cols     = [c for c in master_df.columns if not c.startswith(_no_return)]
    non_price_cols = [c for c in master_df.columns if c.startswith(_no_return)]

    returns_price = to_log_return(master_df[price_cols])
    returns_df = pd.concat([returns_price, master_df[non_price_cols]], axis=1)
    returns_df.index.name = "date"

    # ─────────────────────────────────────────────────────────
    # meta_df: 기업 코드 · Tier · 업종 매핑
    # ─────────────────────────────────────────────────────────
    supply_chain_path = RAW / "supply_chain_list.csv"
    if supply_chain_path.exists():
        meta_df = pd.read_csv(supply_chain_path, dtype={"종목코드": str})
    else:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).parent.parent))
        from company_data import COMPANIES  # noqa: E402
        meta_df = pd.DataFrame(COMPANIES)

    # ─────────────────────────────────────────────────────────
    # 저장
    # ─────────────────────────────────────────────────────────
    master_df.to_pickle(PROCESSED / "master_df.pkl")
    returns_df.to_pickle(PROCESSED / "returns_df.pkl")
    meta_df.to_pickle(PROCESSED / "meta_df.pkl")

    unlisted = meta_df[meta_df["listed"].eq(False)] if "listed" in meta_df.columns else meta_df[meta_df["종목코드"].isna()]
    listed_cnt = len(meta_df) - len(unlisted)

    print(f"[00] master_df  : {master_df.shape}")
    print(f"[00] returns_df : {returns_df.shape}")
    print(f"[00] meta_df    : {meta_df.shape}  (상장 {listed_cnt}개 / 비상장 {len(unlisted)}개 / {unlisted['기업명'].tolist()})")
    return master_df, returns_df, meta_df


if __name__ == "__main__":
    load_all()
    print("[00] 완료 → data/processed/ 확인")
