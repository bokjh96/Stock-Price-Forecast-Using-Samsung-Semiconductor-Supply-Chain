# CITRAS v8 — 삼성전자 반도체 공급망 리스크 예측 시스템

> **C**onnected **I**ndustry **T**ier-**R**isk **A**nalysis **S**ystem  
> "공급망 충격 이벤트 발생 시, 삼성전자와 협력사들의 주가가 며칠 뒤에 어떻게 움직이는가?"

---

## 핵심 질문

```
삼성전자에 충격이 오면, Tier-1·Tier-2 협력사들은 언제, 얼마나 영향받는가?
→ 이벤트 후 t+1 ~ t+5 거래일의 주가 방향(하락/보합/상승)과 누적 AR을 예측
```

---

## Bottom-up 설계 원칙

> Tier 2(하위 협력사) 또는 공급 충격 지표가 **먼저** 이상 신호를 보내고,  
> Tier 1과 삼성전자가 **시차를 두고** 반응하는 경로를 추적한다.  
> **삼성전자는 예측 대상(레이블)** 이며, 협력사는 입력 신호다.

```
이벤트 트리거: SPI 급락 / SOX 충격 / FII 이탈  (삼성 AR이 아님)
                              │
Tier 2 신호 ──────────────────┤
     ↓                        ↓
  GAT Layer 1 (Tier2 → Tier1 메시지)
     ↓
  GAT Layer 2 (Tier1 → Samsung 메시지)
     ↓
  삼성전자 노드 임베딩 → t+1~t+5 방향 예측 (0=하락/1=보합/2=상승)
```

## 모델 구조

삼성전자 공급망을 **30개 노드(기업) × 35개 엣지(supplier→Samsung)**로 표현한 그래프에서  
**2-Layer GAT** 가 하위 공급망 신호를 삼성전자 노드까지 전파한다.

```
노드 피처 (19차원) ──┐
                       ├──▶ EdgeEncoder ──▶ GAT Layer 1 ──▶ GAT Layer 2 ──▶ Samsung 노드 임베딩
엣지 피처  (2차원)  ──┘     (Tier2→Tier1→Samsung)                               │
                                                                             t+1 ~ t+5
                                                                      삼성전자 방향 예측만
```

**→ 다이어그램**: [docs/citras_architecture_v8.mmd](docs/citras_architecture_v8.mmd)  
**→ 파이프라인 전체 흐름**: [docs/citras_pipeline_v8.mmd](docs/citras_pipeline_v8.mmd)

---

## 피처 구성

### 노드 피처 (18개)

| 그룹 | 피처 | 설명 |
|------|------|------|
| 가격·수익률 | `log_ret`, `vol_20d`, `vol_ratio` | 로그수익률·변동성·거래량비율 |
| 기술 지표 | `RSI_14`, `MACD_hist`, `BB_pos` | RSI·MACD 히스토그램·볼린저밴드 위치 |
| 자금 흐름 | `foreign_z`, `inst_z`, `short_ratio`, `short_ban_flag` | 외국인·기관 Z-Score·공매도비율·공매도금지 더미 |
| 산업·공급망 | `dram_ret`, `sector_ret`, `semi_bb` | DRAM가격·반도체섹터·SEMI B/B비율 |
| 매크로 | `fx_ret`, `VIX_level`, `rate_level` | USD/KRW·VIX·미국10Y금리 |
| 합성 지수 | `KSM`, `SPI`, `FII` | 한국반도체모멘텀·공급압박·외국인강도 |

**합성 지수 계산식:**
```
KSM = 0.3×SOX(t-2) + 0.5×KOSPI반도체(t-1) - 0.2×fx_ret(t-1)
SPI = 0.4×Z(dram) + 0.2×Z(nand) + 0.2×Z(wafer) + 0.2×Z(neon)
FII = foreign_z - 0.5×short_ratio
```

### 엣지 피처 (2개)

| 피처 | 설명 | 필터 |
|------|------|------|
| `sales_dep` | DART 기준 삼성향 매출 의존도 (0~1) | Tier0=1.0 고정 |
| `corr_60d` | 60일 롤링 수익률 상관계수 | Granger p<0.05 **AND** \|r\|>0.4 이중 필터 |

> **Spillover 미사용 이유**: 30변수 VAR을 n=60 샘플로 추정하면 자유도 부족(파라미터 4,500개 > 샘플 60개).  
> 또한 전체 기간 GFEVD는 테스트 이벤트 leakage 위험. Granger-filtered corr_60d가 인과 방향성을 충분히 대리한다.

**→ 피처 논리 모순 상세 분석**: [docs/feature_analysis_v8.md](docs/feature_analysis_v8.md)

---

## 이벤트 설계

### 이벤트 유형 (Bottom-up 트리거)

| 타입 | 조건 | 의미 |
|------|------|------|
| A | SPI Z < -1.5σ **또는** Tier 2 평균 AR 이탈 | 공급망 하단 충격 (삼성 AR 아님) |
| B | SOX Z > 2.0 | 글로벌 반도체 수요 충격 |
| C | FII < -2σ (외국인 대규모 이탈) | 공급망 수요 위축 신호 |

> **삭제됨**: 기존 Type A(삼성 AR > 1.5σ)는 top-down 트리거이므로 제거.

### 3중 통계 검증

이벤트로 채택되려면 다음 3가지를 모두 통과해야 한다:

```
① t-test: p < 0.05 (CAR ≠ 0)
② Wilcoxon: p < 0.05 (비모수 확인)
③ Placebo: 랜덤 1,000번 시뮬레이션 중 실제 효과보다 큰 경우 < 5%
```

### LOCK_TEST 원칙

```python
TRAIN_EVENTS_V8 = ["일본 수출규제(2019-07-04)", "우크라이나 전쟁(2022-02-24)"]
TEST_EVENT_V8   = "엔캐리 급락(2024-08-05)"   # ← 학습 완료 전 완전 차단
TEST_CUTOFF     = "2024-01-01"
```

테스트 이벤트(엔캐리 급락)는 최종 평가 단계에서만 언락된다.

---

## 동적 레이블링

고정 임계값 대신 **변동성 적응형 임계값**을 사용한다:

```
τ(t) = LABEL_K × vol_20d(t-1)     # config.py: LABEL_K = 1.0

주가 변화 > +τ(t)  →  레이블 2 (상승)
주가 변화 < -τ(t)  →  레이블 0 (하락)
그 외              →  레이블 1 (보합)
```

저변동성 구간에서는 작은 움직임도 의미 있는 신호로 포착한다.

---

## 멀티모델 피처 합의

3개 모델 각각의 Top-10 피처에서 **2개 이상 모델에 공통 등장**한 피처를 "실제 시장 패턴"으로 확정한다.

```
LassoCV (|계수|)  ──┐
XGBoost (|SHAP|)  ──├──▶ Consensus Features
GAT (Gradient×Input) ──┘   (2+ 모델 공통)
```

---

## 시각화 색상 규칙 (엄격 준수)

```
수익 / 상승 / Gain  =  빨간색  #E53935
손실 / 하락 / Loss  =  파란색  #1565C0
보합               =  회색    #9E9E9E
```

이 규칙은 한국 주식 시장 관행(상승=빨강, 하락=파랑)을 따른다.

---

## 프로젝트 구조

```
citrus_project/
├── config.py                    # 전역 상수 (EDGES, GRANGER_PARAMS, LABEL_K 등)
├── pipeline/
│   ├── data_collector.py        # 원시 데이터 수집 (pykrx · yfinance · 수동 CSV)
│   ├── feature_builder_v8.py   # 노드 18피처 빌더
│   ├── edge_builder_v8.py      # 엣지 2피처 빌더 (Granger 필터)
│   └── event_detector.py       # 이벤트 감지 · 3중 검증 · 동적 레이블링
├── model/
│   ├── gat_model.py            # CITRASGATModel (EdgeEncoder + GAT + HorizonDualHead)
│   ├── trainer_v8.py           # v8 학습 파이프라인 (7단계)
│   └── baseline_models.py      # LassoCV · XGBoost · Consensus · 시각화
├── data/
│   └── raw/
│       ├── node_features_filled.csv   # 30종목 OHLCV + 파생 컬럼
│       ├── dart_sales_dep.csv         # DART 매출처별 현황 [ticker, samsung_dep]
│       ├── dram_prices.csv            # DRAMeXchange 가격 이력
│       ├── semi_bb.csv                # SEMI 장비 B/B비율
│       └── macro_daily.csv            # (캐시) yfinance 매크로 데이터
└── docs/
    ├── citras_pipeline_v8.mmd         # 7단계 파이프라인 다이어그램
    ├── citras_architecture_v8.mmd     # 모델 아키텍처 다이어그램
    └── feature_analysis_v8.md         # 피처 논리 모순 분석 (M01~M13)
```

---

## 수동으로 준비해야 하는 데이터

| 파일 | 출처 | 컬럼 |
|------|------|------|
| `dart_sales_dep.csv` | [DART API](https://opendart.fss.or.kr) → 사업보고서 → 매출처별 현황 | `ticker`, `samsung_dep`, `report_date` |
| `dram_prices.csv` | DRAMeXchange / TrendForce | `date`, `dram_1gb`, `nand_128gb` |
| `semi_bb.csv` | SEMI (www.semi.org) 월간 보고서 | `date`, `bb_ratio` |

자동 수집(`yfinance`, `pykrx`)이 실패하면 0으로 채워진 데이터프레임이 반환되며 경고가 출력된다.

---

## 실행 방법

```python
from pathlib import Path
from model import run_v8
from model.gat_model import CITRASConfig

cfg = CITRASConfig(
    node_feat_dim = 18,
    edge_feat_dim = 2,
    hidden_dim    = 64,
    heads         = 4,
    num_classes   = 3,
    horizons      = [1, 2, 3, 4, 5],
    dropout       = 0.3,
)

result = run_v8(
    data_dir       = Path("data/raw"),
    checkpoint_dir = Path("checkpoints"),
    cfg            = cfg,
    use_cache      = True,
    run_baselines  = True,
)

print(f"테스트 정확도: {result.test_accuracy}")
print(f"합의 피처:    {result.consensus}")
```

---

## 환경 설정

```bash
conda activate stock_env
pip install torch torch-geometric statsmodels xgboost shap pykrx yfinance scikit-learn
```
