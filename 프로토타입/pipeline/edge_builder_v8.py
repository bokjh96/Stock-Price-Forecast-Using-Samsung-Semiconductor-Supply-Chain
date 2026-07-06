"""
pipeline/edge_builder_v8.py — v8 엣지 피처 빌더

2개 엣지 피처:
  sales_dep : DART 기반 삼성향 매출 의존도 (Top-down 가중치)
  corr_60d  : 60일 롤링 수익률 상관 — Granger 유의 엣지만 채택

spillover 제거 이유:
  - 이벤트 2개(n=60 샘플)로 30-변수 VAR 추정은 자유도 부족
  - 전체 샘플 GFEVD는 leakage 위험 → 신뢰성 낮음
  - Granger-filtered corr_60d가 인과 방향성을 충분히 대리

설계 원칙:
  - as_of_date 기준 이전 데이터만 사용 (leakage 차단)
  - Granger 인과성 검정 + 상관계수 0.4 이상 이중 필터
  - 데이터 없으면 0으로 채움 (명시적 경고)
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

from importlib.util import find_spec
import numpy as np
import pandas as pd

from config import EDGES, GRANGER_PARAMS

__all__ = ["EdgeRecordV8", "build_edges_v8", "load_sales_dep"]


# ── 결과 컨테이너 ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EdgeRecordV8:
    source:    str
    target:    str
    sales_dep: float   # 0~1 삼성향 매출 의존도
    corr_60d:  float   # 60일 롤링 상관 (Granger 유의 시만 채택, 아니면 0)


# ── 메인 API ──────────────────────────────────────────────────────────────────

def build_edges_v8(
    node_raw_df:    pd.DataFrame,   # node_features_filled.csv long format
    as_of_date:     str,            # 이 날짜 이전 데이터만 사용
    data_dir:       Path,
    samsung_ticker: str = "005930",
    output_json:    Path | None = None,
) -> list[EdgeRecordV8]:
    """
    2개 엣지 피처를 config.EDGES에 정의된 35개 엣지에 대해 계산.

    Args:
        node_raw_df:   long-format 노드 원본 데이터
        as_of_date:    이벤트 날짜 (이전 데이터만 사용)
        data_dir:      data/raw/ 경로
        output_json:   지정 시 JSON으로 저장

    Returns:
        EdgeRecordV8 리스트 (config.EDGES 순서와 동일)
    """
    cutoff = pd.Timestamp(as_of_date)

    # 로그수익률 피벗 (date × ticker)
    ret_pivot = _build_ret_pivot(node_raw_df, cutoff)

    # DART 매출 의존도 — as_of_date 기준 이전 보고서만 사용
    sales_dep_map = load_sales_dep(data_dir, samsung_ticker, as_of_date)

    # Granger 필터 상관계수
    corr_map = _build_granger_corr(ret_pivot)

    records: list[EdgeRecordV8] = []
    raw_out: list[dict]         = []

    for src, tgt, *_ in EDGES:
        sd  = float(sales_dep_map.get(src, 0.0))
        cor = float(corr_map.get((src, tgt), 0.0))

        rec = EdgeRecordV8(
            source=src, target=tgt,
            sales_dep=round(sd, 6),
            corr_60d=round(cor, 6),
        )
        records.append(rec)
        raw_out.append({
            "source":    rec.source,
            "target":    rec.target,
            "sales_dep": rec.sales_dep,
            "corr_60d":  rec.corr_60d,
        })

    if output_json is not None:
        output_json.write_text(
            json.dumps(raw_out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  [edge_builder_v8] 저장: {output_json}")

    return records


# ── 1. DART 매출 의존도 ───────────────────────────────────────────────────────

def load_sales_dep(
    data_dir:       Path,
    samsung_ticker: str = "005930",
    as_of_date:     str | None = None,
) -> dict[str, float]:
    """
    DART 기반 삼성향 매출 의존도 로드.

    파일 형식: data/raw/dart_sales_dep.csv
      columns: [ticker, samsung_dep, report_date]
        ticker:      종목코드 (문자열)
        samsung_dep: 0~1 (삼성전자향 매출 비율)
        report_date: DART 보고서 제출일 (YYYY-MM-DD) — 분기별 갱신 시점

      report_date 컬럼이 없으면 시간 필터링 없이 전체 데이터 사용 (경고 출력).

    시간 필터링 (M10 조치):
      as_of_date 지정 시, report_date < as_of_date 인 보고서만 사용.
      티커별로 가장 최근 보고서 1건을 채택 → leakage 없는 point-in-time 값.

    DART 보고서 갱신 시점 (참고):
      사업보고서: 3월 말 / 반기보고서: 8월 말 / 분기보고서: 5월·11월

    수집 방법:
      DART API: https://opendart.fss.or.kr/
      → 사업보고서 → 매출처별 현황 → 삼성전자 비중

    Returns:
        {ticker: sales_dep_ratio} 딕셔너리
    """
    path = data_dir / "dart_sales_dep.csv"

    if not path.exists():
        warnings.warn(
            "dart_sales_dep.csv 없음. sales_dep 피처가 0으로 처리됩니다. "
            "DART API (https://opendart.fss.or.kr)에서 매출처별 현황을 수집하세요. "
            "컬럼: [ticker, samsung_dep, report_date] — report_date는 보고서 제출일.",
            UserWarning, stacklevel=2,
        )
        return {}

    df = pd.read_csv(path, encoding="utf-8-sig")
    df["ticker"] = df["ticker"].astype(str)

    if "ticker" not in df.columns or "samsung_dep" not in df.columns:
        warnings.warn("dart_sales_dep.csv 컬럼 누락 (ticker, samsung_dep 필요)", UserWarning)
        return {}

    # ── 시간 필터링 (as_of_date 기준 이전 보고서만) ──────────────────────────
    if as_of_date is not None and "report_date" in df.columns:
        cutoff = pd.Timestamp(as_of_date)
        df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
        df = df[df["report_date"] < cutoff]

        if df.empty:
            warnings.warn(
                f"dart_sales_dep.csv: {as_of_date} 이전 보고서 없음. "
                "sales_dep=0 처리. dart_sales_dep.csv에 report_date 컬럼을 확인하세요.",
                UserWarning, stacklevel=2,
            )
            result: dict[str, float] = {}
            result[samsung_ticker] = 1.0
            return result

        # 티커별 가장 최근 보고서 1건 채택
        df = df.sort_values("report_date").groupby("ticker", sort=False).last().reset_index()

    elif as_of_date is not None and "report_date" not in df.columns:
        warnings.warn(
            "dart_sales_dep.csv에 report_date 컬럼이 없습니다. "
            "시간 필터링 없이 전체 데이터를 사용합니다. "
            "M10 조치 완전 적용을 위해 report_date 컬럼을 추가하세요.",
            UserWarning, stacklevel=2,
        )

    # 삼성전자 자신의 의존도는 1.0 (Tier0)
    result = dict(zip(df["ticker"], df["samsung_dep"].clip(0, 1)))
    result[samsung_ticker] = 1.0

    return result


# ── 2. Granger 필터 60일 롤링 상관 ───────────────────────────────────────────

def _build_granger_corr(ret_pivot: pd.DataFrame) -> dict[tuple[str, str], float]:
    """
    Granger 인과성 검정 통과 엣지에 한해 60일 롤링 상관계수 반환.

    이중 필터:
      1. Granger p-value < GRANGER_PARAMS['alpha']
      2. 상관계수 절댓값 > GRANGER_PARAMS['corr_min']

    통과하지 못한 엣지: corr_60d = 0.0
    """
    if find_spec("statsmodels") is None:
        warnings.warn("statsmodels 없음. corr_60d=0으로 처리됩니다. pip install statsmodels", UserWarning)
        return {}

    max_lag  = GRANGER_PARAMS["max_lag"]
    alpha    = GRANGER_PARAMS["alpha"]
    corr_min = GRANGER_PARAMS["corr_min"]

    corr_map: dict[tuple[str, str], float] = {}

    for src, tgt, *_ in EDGES:
        if src not in ret_pivot.columns or tgt not in ret_pivot.columns:
            continue

        pair_df = ret_pivot[[tgt, src]].dropna()  # [y, x] 순서
        if len(pair_df) < max_lag * 2 + 10:
            continue

        # Granger 인과성: src → tgt
        granger_pass = _granger_test(pair_df.values, max_lag, alpha)

        # 60일 롤링 상관 마지막 값
        corr = float(pair_df[tgt].iloc[-60:].corr(pair_df[src].iloc[-60:]))

        if granger_pass and abs(corr) >= corr_min:
            corr_map[(src, tgt)] = corr
        else:
            corr_map[(src, tgt)] = 0.0

    return corr_map


def _granger_test(arr: np.ndarray, max_lag: int, alpha: float) -> bool:
    """
    Granger 인과성 검정 — 어떤 lag에서라도 p < alpha 이면 True.
    arr: [n × 2] (col0=y, col1=x), x가 y를 Granger-유발하는지 검정.
    """
    try:
        from statsmodels.tsa.stattools import grangercausalitytests
        result = grangercausalitytests(arr, maxlag=max_lag, verbose=False)
        for lag in range(1, max_lag + 1):
            p = result[lag][0]["ssr_ftest"][1]
            if p < alpha:
                return True
        return False
    except Exception:
        return False


# ── 보조 함수 ─────────────────────────────────────────────────────────────────

def _build_ret_pivot(node_raw: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """node_raw → date × ticker 로그수익률 피벗 (cutoff 이전)."""
    df = node_raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] < cutoff]

    if "로그수익률" not in df.columns:
        df = df.sort_values(["ticker", "date"])
        df["로그수익률"] = df.groupby("ticker")["종가"].transform(
            lambda s: np.log(s / s.shift(1))
        )

    pivot = df.pivot_table(index="date", columns="ticker", values="로그수익률")
    return pivot.sort_index()
