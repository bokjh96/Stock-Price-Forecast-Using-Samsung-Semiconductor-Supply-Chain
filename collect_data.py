# ============================================================
# Script : collect_data.py
# Input  : company_data.py (종목코드 목록)
# Output : data/raw/ 하위 CSV 파일들
# Note   : 자동 수집 가능한 데이터만 처리.
#          DRAM/NAND/SEMI/웨이퍼는 수동 다운로드 필요 (안내 출력).
# ============================================================

import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from company_data import COMPANIES, UNIQUE_TICKERS, UNLISTED

RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

START = "2019-01-01"
END   = "2025-12-31"

# ─────────────────────────────────────────────────────────────
# 1. 주가 수집 — FinanceDataReader (한국 주식)
# ─────────────────────────────────────────────────────────────

def collect_kr_prices():
    try:
        import FinanceDataReader as fdr
    except ImportError:
        print("[ERROR] finance-datareader 미설치: pip install finance-datareader")
        return

    samsung_code = "005930"
    tier1_codes = [c["종목코드"] for c in COMPANIES if c["tier"] == 1 and c["종목코드"]]
    tier2_codes = [c["종목코드"] for c in COMPANIES if c["tier"] == 2 and c["종목코드"]]

    # 삼성전자 OHLCV
    print("[1/4] 삼성전자 주가 수집 중...")
    df = fdr.DataReader(samsung_code, START, END)
    df.index.name = "date"
    df.columns = [c.lower() for c in df.columns]
    df["log_return"] = (df["close"] / df["close"].shift(1)).apply(
        lambda x: __import__("numpy").log(x)
    )
    df.to_csv(RAW / "samsung_price.csv")
    print(f"  → samsung_price.csv 저장 ({len(df)}행)")

    # Tier 1 wide format
    print("[2/4] Tier 1 주가 수집 중...")
    frames = {}
    for code in tqdm(tier1_codes, desc="Tier1"):
        try:
            tmp = fdr.DataReader(code, START, END)["Close"]
            tmp.name = code
            frames[code] = tmp
            time.sleep(0.3)
        except Exception as e:
            print(f"  [WARN] {code} 실패: {e}")
    if frames:
        wide = pd.DataFrame(frames)
        wide.index.name = "date"
        wide.to_csv(RAW / "tier1_prices.csv")
        print(f"  → tier1_prices.csv 저장 ({len(wide)}행 × {len(wide.columns)}종목)")

    # Tier 2 wide format
    print("[3/4] Tier 2 주가 수집 중...")
    frames = {}
    for code in tqdm(tier2_codes, desc="Tier2"):
        try:
            tmp = fdr.DataReader(code, START, END)["Close"]
            tmp.name = code
            frames[code] = tmp
            time.sleep(0.3)
        except Exception as e:
            print(f"  [WARN] {code} 실패: {e}")
    if frames:
        wide = pd.DataFrame(frames)
        wide.index.name = "date"
        wide.to_csv(RAW / "tier2_prices.csv")
        print(f"  → tier2_prices.csv 저장 ({len(wide)}행 × {len(wide.columns)}종목)")

    # supply_chain_list
    print("[4/4] supply_chain_list.csv 저장 중...")
    rows = []
    for c in COMPANIES:
        rows.append({
            "종목코드": c["종목코드"],
            "기업명":   c["기업명"],
            "tier":     c["tier"],
            "대분류":   c["대분류"],
            "분류":     c["분류"],
            "역할":     c["역할"],
            "listed":   c.get("listed", True),
        })
    pd.DataFrame(rows).to_csv(RAW / "supply_chain_list.csv", index=False, encoding="utf-8-sig")
    print("  → supply_chain_list.csv 저장")


# ─────────────────────────────────────────────────────────────
# 2. 글로벌 매크로 수집 — yfinance
# ─────────────────────────────────────────────────────────────

def collect_macro():
    print("\n[매크로 지표 수집 — yfinance]")
    targets = {
        "sox_index":       "^SOX",
        "vix":             "^VIX",
        "usd_krw":         "KRW=X",
        "us_10y_yield":    "^TNX",
        "copper_futures":  "HG=F",
    }
    for name, ticker in targets.items():
        try:
            df = yf.download(ticker, start=START, end=END, progress=False)
            if df.empty:
                print(f"  [WARN] {name} ({ticker}) 데이터 없음")
                continue
            close = df[["Close"]].copy()
            close.columns = ["close"]
            close.index.name = "date"
            close.to_csv(RAW / f"{name}.csv")
            print(f"  → {name}.csv 저장 ({len(close)}행)")
            time.sleep(0.5)
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")


# ─────────────────────────────────────────────────────────────
# 3. 수급 지표 수집 — pykrx
# ─────────────────────────────────────────────────────────────

def collect_supply_demand():
    try:
        from pykrx import stock
    except ImportError:
        print("[ERROR] pykrx 미설치: pip install pykrx")
        return

    print("\n[수급 지표 수집 — pykrx]")
    if UNLISTED:
        print(f"  비상장 기업 제외 (주가 없음): {UNLISTED}")
    all_codes = [c["종목코드"] for c in COMPANIES if c["종목코드"] and c.get("listed", True)]

    # 날짜를 pykrx 형식으로
    start_str = START.replace("-", "")
    end_str   = END.replace("-", "")

    foreign_frames = {}
    inst_frames    = {}
    short_frames   = {}
    vol_frames     = {}

    for code in tqdm(all_codes, desc="pykrx 수급"):
        try:
            # 외국인/기관 순매수
            df_inv = stock.get_market_trading_value_by_date(
                start_str, end_str, code
            )
            if not df_inv.empty:
                foreign_frames[code] = df_inv.get("외국인합계", pd.Series(dtype=float))
                inst_frames[code]    = df_inv.get("기관합계",   pd.Series(dtype=float))

            # 공매도 잔량
            df_short = stock.get_shorting_balance_by_date(
                start_str, end_str, code
            )
            if not df_short.empty and "잔량" in df_short.columns:
                short_frames[code] = df_short["잔량"]

            # 거래량
            df_vol = stock.get_market_ohlcv_by_date(
                start_str, end_str, code
            )
            if not df_vol.empty and "거래량" in df_vol.columns:
                vol_frames[code] = df_vol["거래량"]

            time.sleep(0.5)
        except Exception as e:
            print(f"  [WARN] {code}: {e}")

    def save_wide(frames: dict, filename: str):
        if not frames:
            return
        df = pd.DataFrame(frames)
        df.index.name = "date"
        df.to_csv(RAW / filename)
        print(f"  → {filename} 저장 ({df.shape})")

    save_wide(foreign_frames, "foreign_net_buy.csv")
    save_wide(inst_frames,    "institution_net_buy.csv")
    save_wide(short_frames,   "short_sell_ratio.csv")
    save_wide(vol_frames,     "volume_data.csv")

    # KOSPI 반도체 업종지수 (코드 1028) — TIGER ETF 대신 KRX 공식 업종지수 사용
    print("  KOSPI 반도체 업종지수 수집 중...")
    try:
        idx_df = stock.get_index_ohlcv_by_date(start_str, end_str, "1028")
        if not idx_df.empty:
            close = idx_df[["종가"]].rename(columns={"종가": "close"})
            close.index.name = "date"
            close.to_csv(RAW / "kospi_semiconductor.csv")
            print(f"  → kospi_semiconductor.csv 저장 ({len(close)}행, KRX 업종지수 1028)")
        else:
            print("  [WARN] KOSPI 반도체 업종지수 데이터 없음")
    except Exception as e:
        print(f"  [ERROR] KOSPI 반도체 업종지수: {e}")

    # 공매도 금지 기간 더미 (금융위원회 공시 기준)
    print("  공매도 금지 더미 생성 중...")
    SHORT_BAN_PERIODS = [
        ("2020-03-16", "2021-05-02"),   # COVID-19 전면 금지
        ("2023-11-06", "2025-03-31"),   # 제도개선 유예
    ]
    biz_days  = pd.date_range(START, END, freq="B")
    ban_series = pd.Series(0, index=biz_days, dtype=int, name="short_ban")
    for s, e_ in SHORT_BAN_PERIODS:
        ban_series[s:e_] = 1
    ban_series.index.name = "date"
    ban_series.to_csv(RAW / "short_ban_dummy.csv")
    print(f"  → short_ban_dummy.csv 저장 (금지 기간 {ban_series.sum()}일)")


# ─────────────────────────────────────────────────────────────
# 4. 수동 수집 필요 항목 안내
# ─────────────────────────────────────────────────────────────

def print_manual_guide():
    print("""
══════════════════════════════════════════════════════════════
  수동 다운로드 필요 항목 (data/raw/ 에 저장)
══════════════════════════════════════════════════════════════

1. dram_spot_price.csv
   컬럼: date, close
   출처: TrendForce (trendforce.com) → 수동 CSV 다운로드
   대안: Investing.com "DDR4 8Gb spot" 검색 후 Historical Data 다운로드
   주의: 주간 갱신 → 00_data_loader 에서 ffill 처리됨

2. nand_spot_price.csv
   컬럼: date, close
   출처: TrendForce 또는 DRAMeXchange

3. semi_book_bill.csv
   컬럼: date, close  (월간)
   출처: semi.org → Industry Research → Book-to-Bill Report
   주의: 월간 데이터 → ffill 처리됨

4. samsung_dependency.csv  (선택)
   컬럼: 종목코드, 의존도(0~1), 기준연도
   출처: DART 사업보고서 수동 파싱

══════════════════════════════════════════════════════════════
""")


# ─────────────────────────────────────────────────────────────
# 실행
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    collect_kr_prices()
    collect_macro()
    collect_supply_demand()
    print_manual_guide()
    print("\n[완료] data/raw/ 확인 후 수동 파일을 추가하세요.")
