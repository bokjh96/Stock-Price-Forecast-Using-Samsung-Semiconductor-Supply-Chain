# ============================================================
# Step 02 : 프록시 데이터 준비
# Origin  : prepare_proxies.py (프로젝트 루트)
# Input   : download_collect/{dram,nand,semi_book_bill}_proxy.csv
# Output  : data/raw/{dram_spot_price,nand_spot_price,semi_book_bill,
#                     kospi_semiconductor}.csv
#           data/raw/ai_global_prices.csv
#           data/raw/k_hbm_prices.csv
#
# 원본 데이터를 구할 수 없는 4개 지표를 Yahoo Finance 대체 지표로 교체.
#   DRAM 현물가       → Micron Technology     (MU)
#   NAND 현물가       → Western Digital       (WDC)
#   Book-to-Bill     → Applied Materials     (AMAT)
#   KOSPI 반도체 지수 → TIGER 반도체 ETF      (091160.KS)
# ============================================================

from pathlib import Path

import pandas as pd
import yfinance as yf

_ROOT  = Path(__file__).parent.parent   # bts_project/
_SRC   = _ROOT / "download_collect"
_DST   = _ROOT / "data" / "raw"
_START = "2019-01-01"
_END   = "2025-12-31"

_PROXY_SPECS: list[tuple[str, str, str]] = [
    ("dram_proxy.csv",          "dram_spot_price.csv",  "MU"),
    ("nand_proxy.csv",          "nand_spot_price.csv",  "WDC"),
    ("semi_book_bill_proxy.csv","semi_book_bill.csv",   "AMAT"),
]

_DOWNLOAD_SPECS: list[tuple[str, str, str]] = [
    ("kospi_semiconductor.csv", "091160.KS", "TIGER 반도체 ETF (KRX 반도체 지수 추종)"),
]


def _extract_close_from_csv(src: Path, ticker: str) -> pd.DataFrame:
    raw = pd.read_csv(src, header=[0, 1], index_col=0, parse_dates=True)
    close = raw[("Close", ticker)].rename("close")
    close.index = pd.to_datetime(close.index).normalize()
    close.index.name = "date"
    return close.dropna().to_frame()


def _download_close(ticker: str) -> pd.DataFrame:
    raw = yf.download(ticker, start=_START, end=_END, progress=False, auto_adjust=True)
    close_raw = raw["Close"]
    if isinstance(close_raw, pd.DataFrame):
        close_raw = close_raw.iloc[:, 0]
    close = close_raw.copy()
    close.name = "close"
    close.index = pd.to_datetime(close.index).normalize()
    close.index.name = "date"
    return close.dropna().to_frame()


def _save(df: pd.DataFrame, dst: Path) -> None:
    df.to_csv(dst, encoding="utf-8")


def _convert(src_name: str, dst_name: str, ticker: str) -> None:
    src = _SRC / src_name
    dst = _DST / dst_name
    if not src.exists():
        print(f"  [SKIP] {src_name} 파일 없음")
        return
    df = _extract_close_from_csv(src, ticker)
    _save(df, dst)
    print(f"  [OK]   {src_name:<30} → {dst_name}  ({len(df)}행, {ticker})")


def _download(dst_name: str, ticker: str, description: str) -> None:
    dst = _DST / dst_name
    df = _download_close(ticker)
    if df.empty:
        print(f"  [WARN] {ticker} 데이터 없음")
        return
    _save(df, dst)
    print(f"  [OK]   {ticker:<15} -> {dst_name}  ({len(df)} rows, {description})")


_AI_GLOBAL_TICKERS = ["NVDA", "TSM", "AVGO", "MRVL", "MSFT", "GOOGL", "AMZN", "META"]
_K_HBM_CODES       = ["042700", "007660", "058470", "095340"]


def _download_ai_global_prices() -> None:
    dst = _DST / "ai_global_prices.csv"
    print(f"  글로벌 AI 밸류체인 수집 중: {_AI_GLOBAL_TICKERS}")
    raw = yf.download(_AI_GLOBAL_TICKERS, start=_START, end=_END, progress=False, auto_adjust=True)
    close = raw["Close"].copy()
    close.columns = [str(c).lower() for c in close.columns]
    close.index = pd.to_datetime(close.index).normalize()
    close.index.name = "date"
    close = close.dropna(how="all")
    _save(close, dst)
    print(f"  [OK]   ai_global_prices.csv  ({len(close)}행, {list(close.columns)})")


def _download_k_hbm_prices() -> None:
    try:
        import FinanceDataReader as fdr
    except ImportError:
        print("  [SKIP] finance-datareader 미설치: uv pip install finance-datareader")
        return

    dst = _DST / "k_hbm_prices.csv"
    print(f"  국내 HBM 밸류체인 수집 중: {_K_HBM_CODES}")
    data = {}
    for code in _K_HBM_CODES:
        try:
            df = fdr.DataReader(code, _START, _END)
            data[code] = df["Close"].rename(code)
            print(f"    {code}: {len(df)}행")
        except Exception as e:
            print(f"    [WARN] {code} 수집 실패: {e}")

    if not data:
        print("  [WARN] 국내 HBM 주가 수집 실패 — k_hbm_prices.csv 미생성")
        return

    result = pd.DataFrame(data)
    result.index = pd.to_datetime(result.index).normalize()
    result.index.name = "date"
    result = result.dropna(how="all")
    _save(result, dst)
    print(f"  [OK]   k_hbm_prices.csv  ({len(result)}행, {list(result.columns)})")


def main() -> None:
    _DST.mkdir(parents=True, exist_ok=True)

    print("=== [1/3] 기존 CSV 변환 (download_collect/ → data/raw/) ===")
    for src_name, dst_name, ticker in _PROXY_SPECS:
        _convert(src_name, dst_name, ticker)

    print("\n=== [2/3] 신규 다운로드 (yfinance → data/raw/) ===")
    for dst_name, ticker, description in _DOWNLOAD_SPECS:
        _download(dst_name, ticker, description)

    print("\n=== [3/3] AI 밸류체인 수집 (글로벌 + 국내 HBM) ===")
    _download_ai_global_prices()
    _download_k_hbm_prices()

    print("\n완료 → data/raw/ 확인")


if __name__ == "__main__":
    main()