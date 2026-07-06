# CITRAS v8 피처 분석 — 논리 모순 검토

> 분석 기준일: 2026-04-29  
> 피처 구성: 노드 18개 + 엣지 2개 (합계 20개)

---

## 1. 노드 피처 목록 (18개)

### 그룹 A — 가격·수익률 (3개)

| # | 이름 | 정의 | 데이터 출처 |
|---|------|------|------------|
| 1 | `log_ret` | ln(P_t / P_{t-1}) | node_features_filled.csv · 로그수익률 |
| 2 | `vol_20d` | 20일 롤링 수익률 표준편차 | node_features_filled.csv · 변동성_20일 |
| 3 | `vol_ratio` | 당일 거래량 / 20일 평균 거래량 (clip -5~5) | node_features_filled.csv · 거래량증가율 |

### 그룹 B — 기술 지표 (3개)

| # | 이름 | 정의 | 데이터 출처 |
|---|------|------|------------|
| 4 | `RSI_14` | RSI / 100 → 0~1 정규화 | node_features_filled.csv · RSI |
| 5 | `MACD_hist` | MACD 히스토그램 (EMA12 - EMA26 - Signal9) | 종가에서 직접 계산 |
| 6 | `BB_pos` | (종가 - BB하단) / (BB상단 - BB하단) → 0~1 | node_features_filled.csv |

### 그룹 C — 자금 흐름 (3개)

| # | 이름 | 정의 | 데이터 출처 |
|---|------|------|------------|
| 7 | `foreign_z` | 외국인 순매수 60일 Z-Score | node_features_filled.csv · 외국인순매수_Z |
| 8 | `inst_z` | 기관 순매수 60일 Z-Score | node_features_filled.csv · 기관순매수 (직접 계산) |
| 9 | `short_ratio` | 공매도 잔고 / 유동 시가총액 | 공매도 금지 구간 0 처리 |

### 그룹 D — 산업·공급망 (3개)

| # | 이름 | 정의 | 데이터 출처 |
|---|------|------|------------|
| 10 | `dram_ret` | DRAM 현물가격 로그수익률 | DRAMeXchange 수동 CSV |
| 11 | `sector_ret` | KOSPI 반도체 섹터 수익률 | pykrx "1호3" |
| 12 | `semi_bb` | SEMI 장비 Book-to-Bill 비율 | SEMI 수동 CSV |

### 그룹 E — 매크로 (3개)

| # | 이름 | 정의 | 데이터 출처 |
|---|------|------|------------|
| 13 | `fx_ret` | USD/KRW 로그수익률 | yfinance KRW=X |
| 14 | `VIX_level` | CBOE VIX 지수 수준 | yfinance ^VIX |
| 15 | `rate_level` | 미국 10Y 국채 수익률 | yfinance ^TNX |

### 그룹 F — 합성 지수 (3개)

| # | 이름 | 정의 |
|---|------|------|
| 16 | `KSM` | 0.3·SOX(t-2) + 0.5·sector_ret(t-1) - 0.2·fx_ret(t-1) |
| 17 | `SPI` | 0.4·Z(dram) + 0.2·Z(nand) + 0.2·Z(wafer) + 0.2·Z(neon) |
| 18 | `FII` | foreign_z - 0.5·short_ratio |

---

## 2. 엣지 피처 목록 (2개)

| # | 이름 | 정의 | 필터 |
|---|------|------|------|
| 1 | `sales_dep` | DART 기준 삼성향 매출 의존도 (0~1) | Tier0=1.0, Tier1∈[0.3,0.7], Tier2∈[0,0.3] |
| 2 | `corr_60d` | 직전 60일 롤링 수익률 상관계수 | Granger p<0.05 AND \|r\|>0.4, 미통과=0.0 |

---

## 3. 논리 모순 분석

### ✅ M01 — `log_ret` vs `vol_20d` 중복 정보 우려

**결론: 문제 없음**

`log_ret`은 스칼라(시점 수익률), `vol_20d`은 분산 통계량. 수익률 크기와 변동성은 직교하지 않으나 이론상 독립적 정보를 보유한다(ARCH 효과). GAT의 어텐션은 이 두 피처를 별도 차원으로 처리하므로 중복 문제가 없다.

---

### ✅ M02 — `vol_ratio`가 거래량인가 변동성인가?

**결론: 명칭 혼동이나 내용은 일관됨**

`vol_ratio` = 거래량비율(Volume Ratio)이며 `vol_20d` = 가격변동성(Volatility). 이름의 `vol` 접두사가 다른 의미로 사용되어 혼동을 유발할 수 있으나, 실제 계산식과 출처 컬럼이 명확히 구분된다(`거래량증가율` vs `변동성_20일`).

**권고**: 향후 `vol_ratio` → `turnover_ratio`로 리네이밍 권장.

---

### ✅ M03 — RSI가 이미 정규화된 것을 다시 Z-Score하는 이중 정규화

**결론: 문제 없음**

`RSI_14 = RSI / 100`으로 [0,1] 스케일링. 이후 snapshot 단계에서 `(x - mean) / std` Z-Score가 적용되면 RSI는 [-3,3] 범위로 재스케일링된다. 이중 변환이지만 GAT 입력에서 스케일 통일이 목적이므로 논리적으로 일관된다.

---

### ✅ M04 — `short_ratio`의 공매도 금지 구간 0 처리 (수정 완료)

**결론: `short_ban_flag` 더미 피처 추가로 해결**

공매도 금지 기간(`2020-03-16~2021-05-02`, `2023-11-06~2024-06-30`)에 `short_ratio=0`으로 처리하면 제도적 0과 실제 0이 구분되지 않는 문제가 있었다.

**적용된 수정**:
- `config.py`: `NODE_FEAT_COLS_V8`에 `"short_ban_flag"` 추가 (18 → 19 피처)
- `feature_builder_v8.py`: `_apply_short_ban_features()`가 금지 기간에 `short_ratio=0`, `short_ban_flag=1.0` 동시 설정
- GAT가 `short_ban_flag=1`인 행은 `short_ratio=0`이 규제 때문임을 학습 가능

**FII 편향 완화**: `FII = foreign_z - 0.5·short_ratio`에서 금지 기간의 과대 추정을 모델이 `short_ban_flag`로 보정할 수 있게 됨.

---

### ✅ M05 — `MACD_hist`의 leakage 위험

**결론: 문제 없음**

`MACD_hist`는 `feature_builder_v8.py`에서 `shift(1)` 처리 후 스냅샷에 포함된다. 즉 이벤트 당일(as_of_date) 값이 아닌 전일 기준으로 입력된다. Leakage 없음.

---

### ⚠️ M06 — `KSM`의 가중치 근거 미약

**결론: 실증 근거 필요**

`KSM = 0.3·SOX(t-2) + 0.5·sector_ret(t-1) - 0.2·fx_ret(t-1)` 가중치(0.3, 0.5, 0.2)는 연구자 판단에 의한 고정값이다. 실제 최적 가중치는 기간·시장 국면에 따라 달라질 수 있다.

**영향**: 고정 가중치 합성지수는 in-sample에서 과도하게 최적화되었을 경우 look-ahead bias가 될 수 있다. 단, 가중치가 학습 데이터로부터 추정된 것이 아니라 사전 지식(prior knowledge) 기반이므로 leakage는 아님.

**권고**: 가중치를 훈련 이벤트로 OLS 또는 Ridge로 추정하고 고정, 테스트에서는 그 값을 그대로 사용하는 방식이 더 엄밀함.

---

### ✅ M07 — `SPI`에서 NAND·Wafer·Neon 가격 데이터 수집 어려움

**결론: 설계 상 인지된 데이터 가용성 한계**

`SPI = 0.4·Z(dram) + 0.2·Z(nand) + 0.2·Z(wafer) + 0.2·Z(neon)`. NAND·웨이퍼·네온 가격은 공개 API가 없어 수동 CSV 필요. 데이터 없을 경우 해당 항목 Z-Score를 0으로 대체, `SPI ≈ 0.4·Z(dram)`으로 축소된다.

**경고 처리**: `feature_builder_v8.py`에서 결측 시 `warnings.warn()` 명시.

---

### ✅ M08 — `FII = foreign_z - 0.5·short_ratio` 부호 논리

**결론: 일관됨**

- `foreign_z` 양수 = 외국인 순매수 강함 → 강세 신호
- `short_ratio` 높음 = 공매도 잔고 많음 → 약세 신호
- 따라서 FII 높을수록 = 외국인 매수 강하고 공매도 적음 = 강세

부호와 해석이 일치한다.

---

### ✅ M09 — 엣지 피처 `corr_60d` 방향성 문제

**결론: Granger 필터로 인과 방향 확보**

단순 상관계수는 방향이 없으나(r(src,tgt) = r(tgt,src)), Granger 검정은 **src → tgt** 방향으로 수행된다. 즉 `corr_60d`는 인과성이 검증된 방향의 상관만 채택, 역방향은 0.0으로 처리된다. 방향성 엣지로서 의미 있음.

---

### ✅ M10 — `sales_dep`과 `corr_60d`의 시간 불일치 (수정 완료)

**결론: `load_sales_dep`에 point-in-time 필터링 추가로 해결**

- `sales_dep`: DART 연간 사업보고서 기준 (정적, 연 1~4회 갱신)
- `corr_60d`: 이벤트 as_of_date 기준 직전 60일 (동적)

**적용된 수정**:
- `dart_sales_dep.csv` 포맷에 `report_date` 컬럼 추가 (DART 보고서 제출일)
- `load_sales_dep(data_dir, samsung_ticker, as_of_date)`:  
  `report_date < as_of_date`인 행만 필터링 → 티커별 최신 보고서 1건 채택
- `build_edges_v8()`이 `as_of_date`를 `load_sales_dep`에 전달

**결과**: 이벤트 시점 기준 실제로 공개된 마지막 DART 보고서 값만 사용. Leakage 없는 point-in-time sales_dep.

**CSV 갱신 주의**: `dart_sales_dep.csv`에 동일 ticker 행이 여러 개 있을 수 있음(분기별). 갱신 시 이전 행을 삭제하지 말고 새 행(`report_date` 포함)을 추가할 것.

| DART 보고서 종류 | 제출 시점 | report_date 예시 |
|----------------|----------|-----------------|
| 사업보고서 (연간) | 3월 말 | 2023-03-31 |
| 분기보고서 (1Q) | 5월 중순 | 2023-05-15 |
| 반기보고서 | 8월 말 | 2023-08-14 |
| 분기보고서 (3Q) | 11월 중순 | 2023-11-14 |

---

### ✅ M11 — Spillover 제거의 정당성

**결론: 통계적으로 올바른 선택**

VAR(Vector Auto Regression) 기반 GFEVD(Generalized Forecast Error Variance Decomposition)는 다음 조건이 필요하다:
- 변수 수(k) << 샘플 수(T) — 자유도 확보
- 추정 기간 ≠ 평가 기간 — Leakage 방지

현재 구성: k=30(노드), lag=5 → 파라미터 수 = 30×30×5 = 4,500, 학습 샘플 n=60 → 심각한 자유도 부족. 또한 전체 기간 GFEVD는 테스트 이벤트 정보가 혼입되어 leakage가 발생한다. **Spillover 제거는 올바른 설계 결정이다.**

---

### ⚠️ M12 — 동적 레이블링 τ(t)=k×vol_20d의 k 값 미고정

**결론: 구현에서 명확히 해야 함**

`τ(t) = k × vol_20d(t-1)`에서 k 값이 config.py에 정의되지 않았다. 코드에서 임의로 설정될 경우 재현성이 깨질 수 있다.

**권고**: `config.py`에 `LABEL_K: float = 1.0` 추가 후 `event_detector.py`에서 해당 상수를 참조하도록 고정.

---

### ✅ M13 — LOCK_TEST 메커니즘의 완전성

**결론: 올바르게 구현됨**

- `TEST_CUTOFF = "2024-01-01"` 이후 이벤트는 학습 루프에 완전히 배제
- `build_event_set()`에서 `is_test=True` 플래그로 분리
- `run_v8()`에서 `TRAIN_EVENTS_V8` 리스트로만 학습
- 최종 `_evaluate_test()`에서만 테스트 이벤트 언락

의도치 않은 정보 유출 경로 없음.

---

## 4. 논리 모순 요약표

| ID | 피처/설계 | 심각도 | 상태 | 권고 조치 |
|----|----------|--------|------|----------|
| M01 | log_ret vs vol_20d | 낮음 | ✅ 문제 없음 | — |
| M02 | vol_ratio 명칭 혼동 | 낮음 | ⚠️ 주의 | `turnover_ratio`로 리네이밍 |
| M03 | RSI 이중 정규화 | 낮음 | ✅ 문제 없음 | — |
| M04 | short_ratio 공매도 금지 0처리 | 중간 | ✅ 수정 완료 | `short_ban_flag` 더미 추가 (19피처) |
| M05 | MACD_hist leakage | 낮음 | ✅ 문제 없음 | — |
| M06 | KSM 가중치 근거 | 중간 | ⚠️ 주의 | OLS로 사전 추정 후 고정 |
| M07 | SPI 원자재 데이터 결측 | 낮음 | ✅ 경고 처리됨 | 수동 CSV 갱신 |
| M08 | FII 부호 논리 | 낮음 | ✅ 문제 없음 | — |
| M09 | corr_60d 방향성 | 낮음 | ✅ 문제 없음 | — |
| M10 | sales_dep 시간 불일치 | 중간 | ✅ 수정 완료 | point-in-time 필터링 + report_date 컬럼 |
| M11 | Spillover 제거 | 낮음 | ✅ 올바른 결정 | — |
| M12 | τ(t) k 값 미고정 | **높음** | ⚠️ 수정 필요 | config.py에 LABEL_K 추가 |
| M13 | LOCK_TEST 완전성 | 낮음 | ✅ 문제 없음 | — |

---

## 5. 즉시 수정 필요 항목

### M12 수정 — config.py에 LABEL_K 추가

```python
# config.py 에 추가
LABEL_K: float = 1.0   # τ(t) = LABEL_K × vol_20d(t-1)
```

`event_detector.py` 내 동적 레이블링 함수에서:

```python
from config import LABEL_K
tau = LABEL_K * vol_20d_prev
```

### M02 수정 — vol_ratio 명칭 (선택적)

향후 v9에서 피처 이름 `vol_ratio` → `turnover_ratio`로 변경 권장. 현재 CSV 컬럼명(`거래량증가율`)과의 매핑 주석 추가 최소한.
