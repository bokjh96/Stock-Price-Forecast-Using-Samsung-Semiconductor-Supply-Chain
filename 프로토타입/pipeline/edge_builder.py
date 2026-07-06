from __future__ import annotations

import dataclasses as _dc
import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import COMPANIES  # ticker→country 매핑 (E04 통화 정규화용)

__all__ = ["EdgeRecord", "REQUIRED_KEYS", "load_edges", "rebuild_edges"]

# Ticker → 국가 코드 (E04 FX 보정에서 fx_rates 딕셔너리 키로 사용)
_TICKER_COUNTRY: dict[str, str] = {c["ticker"]: c["country"] for c in COMPANIES}


@dataclass(frozen=True)
class EdgeRecord:
    source:               str
    target:               str
    E01_spillover_weight: float   # GFEVD 변동성 전이 가중치
    E04_cap_ratio:        float   # USD 기준 시총 비율 min/max ∈ (0, 1]
    E06_rolling_corr_250: float   # 250일 롤링 수익률 상관
    E07_edge_type:        int = 0  # 0=공급망(supply), 1=경쟁(compete)
    # E02 제거: supply_edges_csv 기반 엣지는 항상 1.0 → 변별력 없음 → E07로 대체


# 기본값 없는 필수 필드만 자동 파생 (E07_edge_type default=0 은 선택 필드)
REQUIRED_KEYS: tuple[str, ...] = tuple(
    f.name for f in _dc.fields(EdgeRecord)
    if f.default is _dc.MISSING and f.default_factory is _dc.MISSING
)


def load_edges(path: Path) -> list[EdgeRecord]:
    """
    Load and validate edge records from edge_features_final.json.

    Backward compatibility:
      - E02_rel_sign: present in old JSON → silently ignored (deprecated).
      - E07_edge_type: optional → defaults to 0 (supply).

    Raises:
        KeyError: if any record is missing required E01/E04/E06 keys.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        raw = raw.get("edges", [])

    records: list[EdgeRecord] = []
    for i, rec in enumerate(raw):
        missing = [k for k in REQUIRED_KEYS if k not in rec]
        if missing:
            raise KeyError(
                f"Edge record #{i} ({rec.get('source')}→{rec.get('target')}) "
                f"missing keys: {missing}. Run rebuild_edges() to regenerate."
            )
        records.append(
            EdgeRecord(
                source=str(rec["source"]),
                target=str(rec["target"]),
                E01_spillover_weight=float(rec["E01_spillover_weight"]),
                E04_cap_ratio=float(rec["E04_cap_ratio"]),
                E06_rolling_corr_250=float(rec["E06_rolling_corr_250"]),
                E07_edge_type=int(rec.get("E07_edge_type", 0)),
            )
        )
    return records


def rebuild_edges(
    spillover_csv:    Path,
    node_feat_csv:    Path,
    supply_edges_csv: Path,
    output_json:      Path,
    as_of_date:       str | None = None,
    fx_rates:         dict[str, float] | None = None,
) -> list[EdgeRecord]:
    """
    Recompute E01/E04/E06/E07 edge features from source CSVs and write output JSON.
    E02 제거됨 (항상 1.0, 변별력 없음 — E07_edge_type으로 대체).

    E01: row-normalised GFEVD spillover weight.
         ⚠ Lookahead Bias 경고: 전체 샘플로 계산된 spillover_csv 사용 시 leakage 발생.
           이벤트별 rolling GFEVD 완전 차단을 위해:
             rebuild_edges(spillover_csv=per_event_gfevd.csv, as_of_date=event_date)
           per_event_gfevd.csv 는 pipeline/spillover.py 에서 as_of_date 이전 250일로 산출.

    E04: min(USD_cap_src, USD_cap_tgt) / max(USD_cap_src, USD_cap_tgt) ∈ (0, 1].
         fx_rates 미제공 시 로컬 통화 log-cap 그대로 사용 (교차 통화 비교 부정확).
         fx_rates 예시: {"KR": 1/1350, "JP": 1/150, "US": 1.0, "NL": 1.08}

    E06: 250-day rolling return correlation (as_of_date 이전 데이터만 사용).

    E07: 0=supply, 1=compete (supply_edges_csv의 relation_type 컬럼 기준).

    Args:
        as_of_date: ISO 날짜. E04·E06은 이 날짜 이전 데이터만 사용 — leakage 방지.
        fx_rates:   국가코드 → USD 환산 배율. None이면 FX 보정 없이 계산.
    """
    sp_df   = pd.read_csv(spillover_csv, index_col=0, encoding="utf-8-sig")
    sp_norm = sp_df.div(sp_df.sum(axis=1), axis=0).fillna(0.0)

    nf = pd.read_csv(node_feat_csv, low_memory=False, encoding="utf-8-sig")
    date_col = nf["날짜"] if "날짜" in nf.columns else pd.Series(dtype="object")
    alt_col  = nf["Date"] if "Date" in nf.columns else pd.Series(dtype="object")
    nf["date_unified"] = pd.to_datetime(date_col.fillna(alt_col))
    nf = nf.sort_values("date_unified")

    if as_of_date is not None:
        nf = nf[nf["date_unified"] < pd.Timestamp(as_of_date)]

    cap_latest = nf.groupby("ticker")["시가총액_로그"].last()
    ret_pivot  = nf.pivot_table(index="date_unified", columns="ticker", values="로그수익률")

    se = pd.read_csv(supply_edges_csv, encoding="utf-8-sig")

    records: list[EdgeRecord] = []
    raw_out: list[dict]       = []

    for _, row in se.iterrows():
        src, tgt = str(row["source"]), str(row["target"])

        e01 = (
            float(sp_norm.loc[src, tgt])
            if src in sp_norm.index and tgt in sp_norm.columns
            else 0.0
        )

        src_log = float(cap_latest.get(src, 0.0))
        tgt_log = float(cap_latest.get(tgt, 0.0))

        if fx_rates is not None:
            # log(cap × fx) = log(cap) + log(fx) → 통화를 USD 기준으로 통일
            fx_src = fx_rates.get(_TICKER_COUNTRY.get(src, "KR"), 1.0)
            fx_tgt = fx_rates.get(_TICKER_COUNTRY.get(tgt, "KR"), 1.0)
            src_log = src_log + (math.log(fx_src) if fx_src > 0 else 0.0)
            tgt_log = tgt_log + (math.log(fx_tgt) if fx_tgt > 0 else 0.0)

        # exp(min_log - max_log) = min_cap / max_cap  →  정확한 비율 [0, 1]
        if max(src_log, tgt_log) > 0:
            e04 = round(math.exp(min(src_log, tgt_log) - max(src_log, tgt_log)), 6)
        else:
            e04 = 0.0

        if src in ret_pivot.columns and tgt in ret_pivot.columns:
            corr = ret_pivot[src].iloc[-250:].corr(ret_pivot[tgt].iloc[-250:])
            e06  = 0.0 if math.isnan(corr) else float(corr)
        else:
            e06 = 0.0

        relation_type = str(row.get("relation_type", "supply"))
        e07 = 1 if relation_type == "경쟁" else 0

        rec = EdgeRecord(
            source=src,
            target=tgt,
            E01_spillover_weight=round(e01, 6),
            E04_cap_ratio=e04,
            E06_rolling_corr_250=round(e06, 6),
            E07_edge_type=e07,
        )
        records.append(rec)
        raw_out.append({
            "source":               rec.source,
            "target":               rec.target,
            "E01_spillover_weight": rec.E01_spillover_weight,
            "E04_cap_ratio":        rec.E04_cap_ratio,
            "E06_rolling_corr_250": rec.E06_rolling_corr_250,
            "E07_edge_type":        rec.E07_edge_type,
        })

    output_json.write_text(
        json.dumps(raw_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return records
