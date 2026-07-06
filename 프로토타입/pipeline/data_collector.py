"""
pipeline/data_collector.py — v8 외부 데이터 수집 모듈

수집 대상:
  1. KRX 가격·거래량·수급 → pykrx
  2. 글로벌 매크로 (SOX, VIX, USD/KRW, 10Y금리) → yfinance
  3. D램/낸드 현물가, SEMI B/B 비율 → 수동 CSV (data/raw/)
  4. KOSPI 반도체 업종 지수 → pykrx

오프라인 우선 (캐시 CSV 존재 시 API 호출 생략).
API 실패 시 0-filled DataFrame 반환 + 경고 출력.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "load_node_raw",
    "load_macro_daily",
    "load_dram_prices",
    "load_semi_bb",
    "load_kospi_sector",
    "collect_all",
    "RawDataBundle",
]

# ── 상수 ──────────────────────────────────────────────────────────────────────

_PYKRX_SECTOR_CODE = "1호3"           # KOSPI 반도체 업종 코드
_KRX_SHORT_URL     = "https://short.krx.co.kr"  # 공매도 데이터 출처 (참고)


# ── 데이터 번들 ───────────────────────────────────────────────────────────────

class RawDataBundle:
    """
    모든 원본 데이터를 담는 컨테이너.

    Attributes:
        node_raw  : date × ticker 멀티인덱스 DataFrame (OHLCV + 기존 파생 피처)
        macro     : date × [SOX, VIX, USD_KRW, rate_level] DataFrame
        dram      : date × [dram_close, nand_close, wafer_close, neon_close]
        semi_bb   : date × [bb_ratio] (SEMI 장비수주 B/B 비율, 월간 → forward-fill)
        sector    : date × [sector_close] (KOSPI 반도체 업종)
    """

    def __init__(
        self,
        node_raw: pd.DataFrame,
        macro:    pd.DataFrame,
        dram:     pd.DataFrame,
        semi_bb:  pd.DataFrame,
        sector:   pd.DataFrame,
    ) -> None:
        self.node_raw = node_raw
        self.macro    = macro
        self.dram     = dram
        self.semi_bb  = semi_bb
        self.sector   = sector


# ── 1. 노드 원본 데이터 (node_features_filled.csv) ──────────────────────────

def load_node_raw(path: Path) -> pd.DataFrame:
    """
    node_features_filled.csv 로드.

    반환 형태: MultiIndex (date, ticker) DataFrame.
    이미 포함된 파생 컬럼(변동성_20일, RSI, BB_상단, BB_하단, 외국인순매수_Z, 기관순매수 등)을
    feature_builder_v8 에서 그대로 활용.
    """
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")

    # 날짜 컬럼 통일
    date_col = df["날짜"] if "날짜" in df.columns else df.get("Date", pd.Series())
    df["date"] = pd.to_datetime(date_col)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    return df


# ── 2. 매크로 데이터 ─────────────────────────────────────────────────────────

def load_macro_daily(
    data_dir: Path,
    start:    str = "2018-01-01",
    end:      str = "2025-12-31",
    *,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    SOX 수익률, VIX 수준값, USD/KRW 수익률, 미국 10년물 금리를 일별로 반환.

    우선순위:
      1. data_dir / macro_daily.csv 캐시 파일
      2. yfinance API 실시간 수집 후 캐시 저장
      3. 수집 실패 시 0-filled DataFrame 반환

    Returns:
        DataFrame with columns: [SOX_ret, VIX_level, USD_KRW_ret, rate_level, rate_change]
    """
    cache = data_dir / "macro_daily.csv"

    if use_cache and cache.exists():
        df = pd.read_csv(cache, encoding="utf-8-sig", index_col=0, parse_dates=True)
        df.index.name = "date"
        return df

    df = _fetch_macro_yfinance(start, end)

    if not df.empty:
        df.to_csv(cache, encoding="utf-8-sig")
        print(f"  [data_collector] 매크로 데이터 저장: {cache}")
    else:
        warnings.warn(
            "매크로 데이터 수집 실패. macro_daily.csv를 수동으로 준비하거나 "
            "data_collector.py의 _fetch_macro_yfinance()를 수정하세요. "
            "현재 세션에서는 0-filled 값을 사용합니다.",
            UserWarning,
            stacklevel=2,
        )

    return df


def _fetch_macro_yfinance(start: str, end: str) -> pd.DataFrame:
    """yfinance로 매크로 데이터 수집 (실패 시 빈 DataFrame)."""
    try:
        import yfinance as yf

        raw = yf.download(
            ["^SOX", "^VIX", "KRW=X", "^TNX"],
            start=start, end=end,
            auto_adjust=True, progress=False,
        )["Close"]

        raw.index = pd.to_datetime(raw.index)
        raw.index.name = "date"

        out = pd.DataFrame(index=raw.index)
        out["SOX_ret"]      = raw["^SOX"].pct_change()
        out["SOX_level"]    = raw["^SOX"]
        out["VIX_level"]    = raw["^VIX"]
        out["USD_KRW_ret"]  = np.log(raw["KRW=X"] / raw["KRW=X"].shift(1))
        out["rate_level"]   = raw["^TNX"] / 100.0   # % → 소수
        out["rate_change"]  = out["rate_level"].diff()

        return out.fillna(method="ffill").dropna(how="all")

    except Exception as exc:
        warnings.warn(f"yfinance 수집 실패: {exc}", UserWarning, stacklevel=3)
        idx = pd.date_range(start, end, freq="B")
        return pd.DataFrame(0.0, index=idx, columns=[
            "SOX_ret", "SOX_level", "VIX_level",
            "USD_KRW_ret", "rate_level", "rate_change",
        ])


# ── 3. D램/낸드/웨이퍼/네온 가격 ────────────────────────────────────────────

def load_dram_prices(data_dir: Path) -> pd.DataFrame:
    """
    D램·낸드·웨이퍼·네온 가격 데이터 로드.

    파일 형식: data/raw/dram_prices.csv
      columns: [date, dram_close, nand_close, wafer_close, neon_close]

    수동 수집 방법:
      - D램: DRAMeXchange (https://www.dramexchange.com)
      - 낸드: TrendForce
      - 웨이퍼: SEMI wafer shipment
      - 네온: 현물가 (Bloomberg / ICIS)
    주간 데이터 → forward-fill → 일별 변환.

    Returns:
        DataFrame with date index and 4 price return columns.
        데이터 없을 시 0-filled DataFrame.
    """
    path = data_dir / "dram_prices.csv"
    required_cols = ["dram_close", "nand_close", "wafer_close", "neon_close"]

    if not path.exists():
        warnings.warn(
            "dram_prices.csv 없음. SPI 지수의 D램·낸드·웨이퍼·네온 컴포넌트가 0으로 처리됩니다. "
            "DRAMeXchange/TrendForce에서 수동 수집 후 data/raw/dram_prices.csv로 저장하세요.",
            UserWarning, stacklevel=2,
        )
        return _empty_df(required_cols)

    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"], index_col="date")
    df = df.reindex(columns=required_cols, fill_value=np.nan)
    df = df.sort_index().fillna(method="ffill")  # 주간 → 일별 forward-fill
    return df


# ── 4. SEMI 장비수주 B/B 비율 ────────────────────────────────────────────────

def load_semi_bb(data_dir: Path) -> pd.DataFrame:
    """
    SEMI 장비수주 Book-to-Bill 비율 로드 (월간 → forward-fill).

    파일 형식: data/raw/semi_bb_ratio.csv
      columns: [date, bb_ratio]
    date: 월 첫날 (YYYY-MM-01)

    수집 방법: SEMI 공식 월간 보고서 (https://www.semi.org)
    1.0 이상 = 수주 > 출하 (수요 증가 신호).

    Returns:
        일별 DataFrame (월간 → forward-fill), columns: [bb_ratio]
    """
    path = data_dir / "semi_bb_ratio.csv"

    if not path.exists():
        warnings.warn(
            "semi_bb_ratio.csv 없음. semi_bb 피처가 0으로 처리됩니다. "
            "SEMI 공식 사이트에서 월간 B/B 비율을 수집하여 저장하세요.",
            UserWarning, stacklevel=2,
        )
        return _empty_df(["bb_ratio"])

    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"], index_col="date")
    df = df.sort_index()[["bb_ratio"]].fillna(method="ffill")
    return df


# ── 5. KOSPI 반도체 업종 지수 ─────────────────────────────────────────────────

def load_kospi_sector(
    data_dir: Path,
    start: str = "2018-01-01",
    end:   str = "2025-12-31",
    *,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    KOSPI 반도체 업종 지수 일별 종가 로드.

    우선순위:
      1. data/raw/kospi_semiconductor.csv
      2. pykrx API → 캐시 저장
      3. 실패 시 0-filled

    Returns:
        DataFrame with date index, columns: [sector_close, sector_ret]
    """
    cache = data_dir / "kospi_semiconductor.csv"

    if use_cache and cache.exists():
        df = pd.read_csv(cache, encoding="utf-8-sig", index_col=0, parse_dates=True)
        df.index.name = "date"
        return df

    df = _fetch_sector_pykrx(start, end)

    if not df.empty:
        df.to_csv(cache, encoding="utf-8-sig")
        print(f"  [data_collector] KOSPI 반도체 업종 저장: {cache}")
    else:
        warnings.warn(
            "KOSPI 반도체 업종 데이터 수집 실패. sector_ret 피처가 0으로 처리됩니다. "
            "pykrx 설치 확인: pip install pykrx",
            UserWarning, stacklevel=2,
        )

    return df


def _fetch_sector_pykrx(start: str, end: str) -> pd.DataFrame:
    """pykrx로 KOSPI 반도체 업종 지수 수집."""
    try:
        from pykrx import stock as krx

        start_str = start.replace("-", "")
        end_str   = end.replace("-", "")

        # KOSPI 반도체 업종 코드: 1호3
        raw = krx.get_index_ohlcv_by_date(start_str, end_str, "1호3")
        raw.index = pd.to_datetime(raw.index)
        raw.index.name = "date"

        out = pd.DataFrame(index=raw.index)
        out["sector_close"] = raw["종가"]
        out["sector_ret"]   = np.log(raw["종가"] / raw["종가"].shift(1))
        return out.dropna(how="all")

    except Exception as exc:
        warnings.warn(f"pykrx 업종 수집 실패: {exc}", UserWarning, stacklevel=3)
        idx = pd.date_range(start, end, freq="B")
        return pd.DataFrame(0.0, index=idx, columns=["sector_close", "sector_ret"])


# ── 6. 전체 수집 통합 ─────────────────────────────────────────────────────────

def collect_all(
    data_dir:  Path,
    start:     str = "2018-01-01",
    end:       str = "2025-12-31",
    use_cache: bool = True,
) -> RawDataBundle:
    """
    모든 원본 데이터를 수집하여 RawDataBundle로 반환.

    Args:
        data_dir:  data/raw/ 디렉터리
        start/end: 수집 기간 (캐시 없을 시 API 호출)
        use_cache: True면 기존 캐시 CSV 우선 사용

    Returns:
        RawDataBundle (feature_builder_v8 입력)
    """
    print("  [data_collector] 데이터 수집 시작...")

    node_raw = load_node_raw(data_dir / "node_features_filled.csv")
    macro    = load_macro_daily(data_dir, start, end, use_cache=use_cache)
    dram     = load_dram_prices(data_dir)
    semi_bb  = load_semi_bb(data_dir)
    sector   = load_kospi_sector(data_dir, start, end, use_cache=use_cache)

    print(f"  [data_collector] 완료: node={len(node_raw):,}행, "
          f"macro={len(macro):,}일, dram={len(dram):,}일, "
          f"sector={len(sector):,}일")

    return RawDataBundle(
        node_raw=node_raw,
        macro=macro,
        dram=dram,
        semi_bb=semi_bb,
        sector=sector,
    )


# ── 유틸리티 ──────────────────────────────────────────────────────────────────

def _empty_df(columns: list[str]) -> pd.DataFrame:
    """빈 DataFrame 반환 (API 실패 시 기본값)."""
    idx = pd.date_range("2018-01-01", "2025-12-31", freq="B")
    return pd.DataFrame(0.0, index=idx, columns=columns)


def rolling_zscore(series: pd.Series, window: int = 60) -> pd.Series:
    """60일 롤링 Z-score (feature_builder_v8 에서도 호출)."""
    mu  = series.rolling(window, min_periods=window // 2).mean()
    sig = series.rolling(window, min_periods=window // 2).std().replace(0, 1)
    return (series - mu) / sig
