# ============================================================
# Step 03 : 데이터 로더
# Origin  : src/00_data_loader.py
# Input   : data/raw/ CSV 17개
# Output  : data/processed/master_df.pkl
#           data/processed/returns_df.pkl
#           data/processed/meta_df.pkl
# Note    : 미국 데이터는 한/미 시차 보정으로 shift(1) 적용
#           더미 변수(공매도 금지)는 ffill 없이 당일 값 사용
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd

ROOT      = Path(__file__).parent.parent
RAW       = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


def get_kr_trading_days() -> pd.DatetimeIndex:
    path = RAW / "samsung_price.csv"
    if not path.exists():
        raise FileNotFoundError(f"기준 파일 없음: {path}\nstep01 먼저 실행하세요.")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df.index


def _read_csv(path: Path, value_col: str = "close") -> pd.Series:
    if not path.exists():
        return pd.Series(dtype=float, name=path.stem)
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower().strip() for c in df.columns]
    col = value_col if value_col in df.columns else df.columns[0]
    s = df[col].copy()
    s.name = path.stem
    return s


def _read_wide_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def to_log_return(price: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    safe = price.replace(0, np.nan)
    return np.log(safe / safe.shift(1))


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trading_days = get_kr_trading_days()

    samsung_raw = _read_csv(RAW / "samsung_price.csv", "close")
    tier1_raw   = _read_wide_csv(RAW / "tier1_prices.csv")
    tier2_raw   = _read_wide_csv(RAW / "tier2_prices.csv")

    sox          = _read_csv(RAW / "sox_index.csv")
    kospi_semi   = _read_csv(RAW / "kospi_semiconductor.csv")
    dram         = _read_csv(RAW / "dram_spot_price.csv")
    nand         = _read_csv(RAW / "nand_spot_price.csv")

    usd_krw      = _read_csv(RAW / "usd_krw.csv")
    us_10y       = _read_csv(RAW / "us_10y_yield.csv")
    vix          = _read_csv(RAW / "vix.csv")
    copper       = _read_csv(RAW / "copper_futures.csv")

    foreign_buy  = _read_wide_csv(RAW / "foreign_net_buy.csv")
    inst_buy     = _read_wide_csv(RAW / "institution_net_buy.csv")
    short_sell   = _read_wide_csv(RAW / "short_sell_ratio.csv")
    volume       = _read_wide_csv(RAW / "volume_data.csv")

    semi_bb      = _read_csv(RAW / "semi_book_bill.csv")
    short_ban    = _read_csv(RAW / "short_ban_dummy.csv")

    ai_global_raw = _read_wide_csv(RAW / "ai_global_prices.csv")
    k_hbm_raw     = _read_wide_csv(RAW / "k_hbm_prices.csv")

    def align(s: pd.Series | pd.DataFrame, limit: int | None = 5) -> pd.Series | pd.DataFrame:
        if s.empty:
            return s
        aligned = s.reindex(trading_days)
        return aligned if limit is None else aligned.ffill(limit=limit)

    samsung_p = align(samsung_raw)
    tier1_p   = align(tier1_raw) if not tier1_raw.empty else pd.DataFrame(index=trading_days)
    tier2_p   = align(tier2_raw) if not tier2_raw.empty else pd.DataFrame(index=trading_days)

    # 미국/글로벌 지표: shift(1) 한/미 시차 보정
    sox_a     = align(sox,     limit=10).shift(1)
    dram_a    = align(dram,    limit=20).shift(1)
    nand_a    = align(nand,    limit=20).shift(1)
    usd_krw_a = align(usd_krw, limit=5).shift(1)
    us_10y_a  = align(us_10y,  limit=5).shift(1)
    vix_a     = align(vix,     limit=5).shift(1)
    copper_a  = align(copper,  limit=5).shift(1)

    # 한국 지표: shift 없음
    kospi_semi_a = align(kospi_semi, limit=10)
    semi_bb_a    = align(semi_bb,    limit=30)
    short_ban_a  = align(short_ban,  limit=None)

    foreign_buy_a = align(foreign_buy) if not foreign_buy.empty else pd.DataFrame(index=trading_days)
    inst_buy_a    = align(inst_buy)    if not inst_buy.empty    else pd.DataFrame(index=trading_days)
    short_sell_a  = align(short_sell)  if not short_sell.empty  else pd.DataFrame(index=trading_days)
    volume_a      = align(volume)      if not volume.empty       else pd.DataFrame(index=trading_days)

    ai_global_a = (align(ai_global_raw).shift(1)
                   if not ai_global_raw.empty
                   else pd.DataFrame(index=trading_days))
    k_hbm_a     = (align(k_hbm_raw)
                   if not k_hbm_raw.empty
                   else pd.DataFrame(index=trading_days))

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
        "short_ban":  short_ban_a,
    }
    master_df = pd.DataFrame(master_parts, index=trading_days)

    for df_wide, prefix in [
        (tier1_p,      "t1_"),
        (tier2_p,      "t2_"),
        (foreign_buy_a,"fb_"),
        (inst_buy_a,   "ib_"),
        (short_sell_a, "ss_"),
        (volume_a,     "vol_"),
        (ai_global_a,  "aig_"),
        (k_hbm_a,      "khbm_"),
    ]:
        if not df_wide.empty:
            df_wide.columns = [f"{prefix}{c}" for c in df_wide.columns]
            master_df = master_df.join(df_wide, how="left")

    master_df.index.name = "date"

    _no_return = ("fb_", "ib_", "ss_", "short_ban")
    price_cols     = [c for c in master_df.columns if not c.startswith(_no_return)]
    non_price_cols = [c for c in master_df.columns if c.startswith(_no_return)]

    returns_price = to_log_return(master_df[price_cols])
    returns_df    = pd.concat([returns_price, master_df[non_price_cols]], axis=1)
    returns_df.index.name = "date"

    supply_chain_path = RAW / "supply_chain_list.csv"
    if supply_chain_path.exists():
        meta_df = pd.read_csv(supply_chain_path, dtype={"종목코드": str})
    else:
        import sys
        sys.path.insert(0, str(ROOT))
        from company_data import COMPANIES
        meta_df = pd.DataFrame(COMPANIES)

    master_df.to_pickle(PROCESSED / "master_df.pkl")
    returns_df.to_pickle(PROCESSED / "returns_df.pkl")
    meta_df.to_pickle(PROCESSED / "meta_df.pkl")

    unlisted   = meta_df[meta_df["listed"].eq(False)] if "listed" in meta_df.columns else meta_df[meta_df["종목코드"].isna()]
    listed_cnt = len(meta_df) - len(unlisted)

    print(f"[03] master_df  : {master_df.shape}")
    print(f"[03] returns_df : {returns_df.shape}")
    print(f"[03] meta_df    : {meta_df.shape}  (상장 {listed_cnt}개 / 비상장 {len(unlisted)}개)")
    return master_df, returns_df, meta_df


if __name__ == "__main__":
    load_all()
    print("[03] 완료 → data/processed/ 확인")