"""
config.py — 삼성전자 반도체 공급망 GAT 모델 설정
분석 범위: 삼성전자(Tier0) + 29개 협력사 (Tier1: 24개, Tier2: 5개)
"""

# ============================================================
# 1. 기업 목록 (30개: 삼성전자 + 29개 협력사)
# ============================================================
COMPANIES = [
    # ── Tier 0: 분석 대상 핵심 기업 ──────────────────────────────────────────
    {"ticker": "005930", "name": "삼성전자",          "tier": 0, "sector": "반도체",       "country": "KR", "exchange": "KOSPI"},
    # ── Tier 1: 해외 장비 (5개) ──────────────────────────────────────────────
    {"ticker": "ASML",   "name": "ASML",             "tier": 1, "sector": "반도체장비",   "country": "NL", "exchange": "NASDAQ"},
    {"ticker": "AMAT",   "name": "Applied Materials", "tier": 1, "sector": "반도체장비",  "country": "US", "exchange": "NASDAQ"},
    {"ticker": "LRCX",   "name": "Lam Research",      "tier": 1, "sector": "반도체장비",  "country": "US", "exchange": "NASDAQ"},
    {"ticker": "KLAC",   "name": "KLA",               "tier": 1, "sector": "반도체장비",  "country": "US", "exchange": "NASDAQ"},
    {"ticker": "8035",   "name": "Tokyo Electron",     "tier": 1, "sector": "반도체장비",  "country": "JP", "exchange": "TSE"},
    # ── Tier 1: 해외 소재 (6개) ──────────────────────────────────────────────
    {"ticker": "4063",   "name": "Shin-Etsu Chemical", "tier": 1, "sector": "반도체소재",  "country": "JP", "exchange": "TSE"},
    {"ticker": "3436",   "name": "Sumco",              "tier": 1, "sector": "반도체소재",  "country": "JP", "exchange": "TSE"},
    {"ticker": "4185",   "name": "JSR",                "tier": 1, "sector": "반도체소재",  "country": "JP", "exchange": "TSE"},
    {"ticker": "4186",   "name": "TOK",                "tier": 1, "sector": "반도체소재",  "country": "JP", "exchange": "TSE"},
    {"ticker": "APD",    "name": "Air Products",       "tier": 1, "sector": "반도체소재",  "country": "US", "exchange": "NYSE"},
    {"ticker": "4062",   "name": "Ibiden",             "tier": 1, "sector": "반도체소재",  "country": "JP", "exchange": "TSE"},
    # ── Tier 1: 국내 소재 (5개) ──────────────────────────────────────────────
    {"ticker": "357780", "name": "솔브레인",          "tier": 1, "sector": "반도체소재",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "005290", "name": "동진쎄미켐",        "tier": 1, "sector": "반도체소재",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "093370", "name": "후성",              "tier": 1, "sector": "반도체소재",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "281820", "name": "케이씨텍",          "tier": 1, "sector": "반도체소재",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "101490", "name": "에스앤에스텍",      "tier": 1, "sector": "반도체소재",   "country": "KR", "exchange": "KOSDAQ"},
    # ── Tier 1: 국내 장비 (5개) ──────────────────────────────────────────────
    {"ticker": "042700", "name": "한미반도체",        "tier": 1, "sector": "반도체장비",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "240810", "name": "원익IPS",           "tier": 1, "sector": "반도체장비",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "319660", "name": "피에스케이",        "tier": 1, "sector": "반도체장비",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "403870", "name": "HPSP",              "tier": 1, "sector": "반도체장비",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "083310", "name": "엘오티베큠",        "tier": 1, "sector": "반도체장비",   "country": "KR", "exchange": "KOSDAQ"},
    # ── Tier 1: 국내 부품·후공정 (3개) ───────────────────────────────────────
    {"ticker": "183300", "name": "코미코",            "tier": 1, "sector": "반도체부품",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "353200", "name": "대덕전자",          "tier": 1, "sector": "반도체부품",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "036540", "name": "SFA반도체",         "tier": 1, "sector": "반도체후공정", "country": "KR", "exchange": "KOSDAQ"},
    # ── Tier 2: 국내 부품·기판 (5개) ─────────────────────────────────────────
    {"ticker": "064760", "name": "티씨케이",          "tier": 2, "sector": "반도체부품",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "166090", "name": "하나머티리얼즈",    "tier": 2, "sector": "반도체부품",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "101160", "name": "월덱스",            "tier": 2, "sector": "반도체부품",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "007660", "name": "이수페타시스",      "tier": 2, "sector": "반도체기판",   "country": "KR", "exchange": "KOSDAQ"},
    {"ticker": "222800", "name": "심텍",              "tier": 2, "sector": "반도체기판",   "country": "KR", "exchange": "KOSDAQ"},
]

TICKER_TO_NAME: dict[str, str] = {c["ticker"]: c["name"] for c in COMPANIES}
TICKER_TO_TIER: dict[str, int] = {c["ticker"]: c["tier"] for c in COMPANIES}
TICKER_LIST:    list[str]      = [c["ticker"] for c in COMPANIES]
NUM_NODES:      int            = len(COMPANIES)  # 30


# ============================================================
# 2. 엣지 정의 (공급망 방향: supplier → 삼성전자)
# 형식: (source, target, 관계유형, 설명)
# ============================================================
EDGES: list[tuple] = [
    # ── Tier1 해외장비 → 삼성전자 (5개) ─────────────────────────────────────
    ("ASML",   "005930", "장비", "EUV·DUV 노광장비"),
    ("AMAT",   "005930", "장비", "CVD·PVD·이온주입"),
    ("LRCX",   "005930", "장비", "식각·증착"),
    ("KLAC",   "005930", "장비", "계측·검사"),
    ("8035",   "005930", "장비", "코터·디벨로퍼·식각"),
    # ── Tier1 해외소재 → 삼성전자 (6개) ─────────────────────────────────────
    ("4063",   "005930", "소재", "실리콘 웨이퍼 (세계 1위)"),
    ("3436",   "005930", "소재", "실리콘 웨이퍼 (세계 2위)"),
    ("4185",   "005930", "소재", "EUV 포토레지스트"),
    ("4186",   "005930", "소재", "ArF/EUV 포토레지스트"),
    ("APD",    "005930", "소재", "NF3·WF6 특수가스"),
    ("4062",   "005930", "소재", "FC-BGA 기판 (HBM)"),
    # ── Tier1 국내소재 → 삼성전자 (5개) ─────────────────────────────────────
    ("357780", "005930", "소재", "식각액·세정액"),
    ("005290", "005930", "소재", "포토레지스트·현상액"),
    ("093370", "005930", "소재", "특수가스 NF3·WF6"),
    ("281820", "005930", "소재", "CMP 슬러리"),
    ("101490", "005930", "소재", "블랭크 마스크"),
    # ── Tier1 국내장비 → 삼성전자 (5개) ─────────────────────────────────────
    ("042700", "005930", "장비", "다이본더·TC본더"),
    ("240810", "005930", "장비", "CVD·ALD 증착"),
    ("319660", "005930", "장비", "에싱·스트립"),
    ("403870", "005930", "장비", "고압 어닐링"),
    ("083310", "005930", "장비", "진공펌프·배기"),
    # ── Tier1 국내부품·후공정 → 삼성전자 (3개) ───────────────────────────────
    ("183300", "005930", "부품",   "세정·코팅 파츠"),
    ("353200", "005930", "부품",   "반도체 PCB·기판"),
    ("036540", "005930", "후공정", "테스트·패키징"),
    # ── Tier2 → Tier1 / 삼성전자 (11개) ─────────────────────────────────────
    ("064760", "042700", "부품", "SiC 링·파츠"),
    ("064760", "240810", "부품", "SiC 링·파츠"),
    ("064760", "005930", "부품", "SiC 소모품"),
    ("166090", "240810", "부품", "실리콘 링·전극"),
    ("166090", "005930", "부품", "실리콘 소모품"),
    ("101160", "240810", "부품", "석영·세라믹 파츠"),
    ("101160", "319660", "부품", "석영 파츠"),
    ("007660", "005930", "기판", "MLB 인쇄회로기판"),
    ("007660", "353200", "기판", "고다층 PCB"),
    ("222800", "005930", "기판", "FC-BGA·패키지기판"),
    ("222800", "353200", "기판", "기판 소재"),
]

NUM_EDGES: int = len(EDGES)  # 35


# ============================================================
# 3. 노드 피처 (Single Source of Truth)
# pipeline/feature_builder.py 가 이 목록을 직접 import
# ============================================================
# 변경 이력:
#   v3: 외국인순매수_Z 제거 — KRX 전용. 해외 종목(TSE/NASDAQ)은 0으로 채워져 노이즈.
NODE_FEAT_COLS: list[str] = [
    "로그수익률",    # ln(Pt/Pt-1)  단기 모멘텀
    "MA_20",        # 종가/MA20    중기 추세
    "RSI",          # RSI(14)      과매수/과매도 (z-score 예외 처리 필요 — M05 참조)
    "CVaR_60",      # 60일 CVaR    꼬리 위험
    "하락비율",      # 60일 하락빈도  CVaR와 중복성 있음 (M04 참조)
    "Garman_Klass", # 20일 OHLC 변동성
    "Tier",         # 0/1/2 공급망 위계 (범주형 → 연속형 사용 주의 — M06 참조)
    "레버리지",      # 총부채/총자산 (GAAP 불일치 주의 — M03 참조)
    "설비비중",      # 유형자산/총자산 (GAAP 불일치 주의 — M03 참조)
    "시가총액_로그", # ln(시가총액) (통화 혼재 주의 — M01 참조)
]


# ============================================================
# 4. 이벤트 정의 (CAR 분석 + 학습/테스트 분할 기준)
# ============================================================
EVENTS: list[dict[str, str]] = [
    {"name": "일본 수출규제",   "date": "2019-07-01"},  # Train
    {"name": "우크라이나 전쟁", "date": "2022-02-24"},  # Train
    {"name": "엔캐리 급락",     "date": "2024-08-05"},  # Test (out-of-sample)
]

CAR_PARAMS: dict = {
    "estimation_window":   120,              # 정상수익률 추정기간 (거래일)
    "estimation_gap":       10,              # 추정기간↔이벤트 간격 (오염 방지)
    "event_post":            5,              # 예측 호라이즌 (t+1~t+5)
    "min_estimation":       60,              # OLS 최소 관측치
    "normal_return_model": "market_model",  # Market Model OLS
    "market_index":        "SP500_KST",     # 벤치마크 (한국 거래시간 환산)
}


# ============================================================
# 5. 학습 기간 / 방법론 상수
# ============================================================
TRAIN_PERIOD: dict[str, str] = {"start": "2019-01-01", "end": "2025-12-31"}

# Pre-training 후보 이벤트 (데이터 수집 후 활성화)
MACRO_SHOCK_EVENTS: list[dict[str, str]] = [
    # {"name": "코로나 쇼크",    "date": "2020-03-09"},
    # {"name": "FOMC 금리 충격", "date": "2022-05-05"},
    # {"name": "SVB 파산 충격",  "date": "2023-03-10"},
]

SPILLOVER_METHOD: str = "Diebold-Yilmaz-2012-GFEVD"


# ============================================================
# 6. 파일 경로 (data/raw/ 기준)
# ============================================================
from dataclasses import dataclass as _dc


@_dc(frozen=True)
class DataPaths:
    node_features: str = "node_features_filled.csv"
    car_detailed:  str = "car_detailed.csv"
    car_results:   str = "car_results.csv"
    edge_features: str = "edge_features_final.json"
    spillover:     str = "spillover_matrix.csv"
    supply_edges:  str = "supply_chain_edges.csv"
    rolling_tsi:   str = "rolling_tsi.csv"


DATA_PATHS = DataPaths()


# ============================================================
# 7. 유틸리티
# ============================================================
def get_edge_index() -> tuple[list[int], list[int]]:
    """config.EDGES → PyG edge_index 형식 [2, E]"""
    t2i = {t: i for i, t in enumerate(TICKER_LIST)}
    src_list, tgt_list = [], []
    for src, tgt, *_ in EDGES:
        if src in t2i and tgt in t2i:
            src_list.append(t2i[src])
            tgt_list.append(t2i[tgt])
    return src_list, tgt_list


def print_summary() -> None:
    print("=" * 60)
    print("  CITRAS — 삼성전자 반도체 공급망 GAT 모델")
    print("=" * 60)
    print(f"  노드 (기업):  {NUM_NODES}개  (Tier0: 1, Tier1: 24, Tier2: 5)")
    print(f"  엣지 (공급):  {NUM_EDGES}개")
    print(f"  노드 피처:    {len(NODE_FEAT_COLS)}개")
    print(f"  이벤트:       {len(EVENTS)}개  (Train: 2, Test: 1)")
    print("=" * 60)
    for c in COMPANIES:
        tier = f"Tier{c['tier']}"
        print(f"  {c['ticker']:8s}  {c['name']:20s}  {tier}  {c['sector']}")


if __name__ == "__main__":
    print_summary()


# ============================================================
# 8. v8 파이프라인 상수
# ============================================================

# 테스트 세트 잠금 (True = 학습/개발 중 접근 불가, False = 단 1회 최종 평가)
LOCK_TEST: bool = True
TEST_CUTOFF: str = "2024-01-01"   # 이 날짜 이후 = Test set (엔캐리 급락 포함)

# 공매도 금지 기간 (한국 시장 특수성 — 해당 기간 short_ratio = 0)
SHORT_BAN_PERIODS: list[tuple[str, str]] = [
    ("2020-03-16", "2021-05-02"),   # COVID-19 조치
    ("2023-11-06", "2024-06-30"),   # 2023-2024 금지
]

# v8 노드 피처 (19개: 15개 베이스 + 3개 파생 지수 + 1개 제도 더미)
NODE_FEAT_COLS_V8: list[str] = [
    # ── 가격·수익률 (1~3) ────────────────────────────────────────
    "log_ret",        # ln(Pt-1/Pt-2)          캠벨·로·맥킨레이(1997)
    "vol_20d",        # 20일 롤링 std           안데르센 et al.(2003)
    "vol_ratio",      # 거래량/20일평균거래량   로·왕(2000)
    # ── 기술 지표 (4~6) ──────────────────────────────────────────
    "RSI_14",         # RSI(14) 0~1             제가디쉬·티트만(1993)
    "MACD_hist",      # MACD - Signal           머피(1999)
    "BB_pos",         # (Close-하단)/(상단-하단) 볼린저(2002)
    # ── 수급 지표 (7~10) ─────────────────────────────────────────
    "foreign_z",      # 외국인 순매수 60일 Z    그린블라트·한(2005)
    "inst_z",         # 기관 순매수 60일 Z      코디아·수브라마니암(2004)
    "short_ratio",    # 공매도 잔량 비율        디더 et al.(2002)
    "short_ban_flag", # 공매도 금지 기간 더미 (0/1) — 제도적 0과 실제 0 구분
    # ── 산업·매크로 (11~16) ──────────────────────────────────────
    "dram_ret",       # D램 현물가 변화율        ARIMAX(2025)
    "sector_ret",     # KOSPI 반도체 업종 수익률 파마(1970)
    "semi_bb",        # SEMI 장비수주 B/B 비율   SEMI 공식
    "fx_ret",         # 원달러 환율 변화율       도밍게즈·테사르(2006)
    "VIX_level",      # VIX 수준값              웰리(2000)
    "rate_level",     # 미국 10년물 금리(수준)   파마·프렌치(1992)
    # ── 파생 지수 (17~19) ────────────────────────────────────────
    "KSM",            # 한국형 반도체 모멘텀 지수
    "SPI",            # 공급망 압박 지수
    "FII",            # 수급 불균형 지수
]

# v8 엣지 피처 (2개 — spillover 제거: 소규모 이벤트 샘플에서 VAR 추정 불안정)
EDGE_FEAT_COLS_V8: list[str] = [
    "sales_dep",   # DART 기반 삼성향 매출 의존도
    "corr_60d",    # 60일 롤링 상관 (Granger 유의 엣지만)
]

# 매크로 데이터 티커 (yfinance)
MACRO_TICKERS_YF: dict[str, str] = {
    "SOX":     "^SOX",     # 필라델피아 반도체 지수
    "VIX":     "^VIX",     # CBOE 변동성 지수
    "USD_KRW": "KRW=X",    # 원달러 환율
    "TNX":     "^TNX",     # 미국 10년물 금리 (× 0.01 = %)
}

# SPI 구성 가중치
SPI_WEIGHTS: dict[str, float] = {
    "dram_ret":  0.4,
    "nand_ret":  0.2,
    "wafer_ret": 0.2,
    "neon_ret":  0.2,
}

# KSM 구성 가중치
KSM_WEIGHTS: dict[str, float] = {
    "sox_lag2":   0.3,    # SOX 수익률 (t-2, 미국→한국 시차 보정)
    "sector_ret": 0.5,    # KOSPI 반도체 업종 (t-1)
    "neg_fx_ret": 0.2,    # 원화 강세 = 수출 기업 음의 기여 → (-1)
}

# Market Model 파라미터 (CAR 계산)
MARKET_MODEL_PARAMS: dict = {
    "estimation_window": 120,   # 추정 기간 거래일
    "estimation_gap":     10,   # 추정 기간↔이벤트 간격
    "event_post":          5,   # 예측 호라이즌
    "min_obs":            60,   # OLS 최소 관측치
}

# 동적 레이블링 임계값 스케일러 — τ(t) = LABEL_K × vol_20d(t-1)
LABEL_K: float = 1.0

# Granger 인과성 검정 파라미터
GRANGER_PARAMS: dict = {
    "max_lag":      5,     # 최대 시차
    "alpha":      0.05,    # 유의 수준
    "corr_min":   0.40,    # 상관계수 하한선 (이중 필터)
}

# DataPaths v8 확장
@_dc(frozen=True)
class DataPathsV8:
    node_features: str = "node_features_filled.csv"
    car_detailed:  str = "car_detailed.csv"
    edge_features: str = "edge_features_final.json"
    supply_edges:  str = "supply_chain_edges.csv"
    spillover:     str = "spillover_matrix.csv"
    global_idx:    str = "global_indices_kst.csv"
    all_prices:    str = "all_prices.csv"
    # v8 추가 (수동 수집 필요)
    dram_prices:   str = "dram_prices.csv"         # DRAMeXchange / TrendForce
    semi_bb:       str = "semi_bb_ratio.csv"       # SEMI B/B Ratio
    kospi_sector:  str = "kospi_semiconductor.csv" # KOSPI 반도체 업종 일별
    macro_daily:   str = "macro_daily.csv"         # VIX, USD/KRW, 10Y rate
    dart_sales:    str = "dart_sales_dep.csv"      # DART 매출 의존도


DATA_PATHS_V8 = DataPathsV8()
