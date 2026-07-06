# CITRAS 피처 분석
## 선행연구 근거 · 행/열 구조 · 논리적 모순

> 분석 범위: 삼성전자(Tier0) + 29개 협력사 = 30개 기업  
> 데이터: `node_features_filled.csv`, `edge_features_final.json`

---

## 1. 행렬 구조 — 행과 열에 무엇을 놓는가

### 1.1 노드 피처 행렬 `x` [N × F]

```
         로그수익률  MA_20   RSI   CVaR_60  하락비율  Garman_Klass  Tier  레버리지  설비비중  시가총액_로그
005930     0.12    1.03   0.61   -0.028    0.42      0.0031       0     0.34     0.27      33.4
ASML       0.08    1.05   0.70   -0.019    0.35      0.0021       1     0.18     0.31      26.5
AMAT       0.03    1.01   0.55   -0.024    0.38      0.0025       1     0.22     0.33      25.9
064760    -0.02    0.98   0.48   -0.033    0.46      0.0029       2     0.41     0.38      28.1
...
```

| 축 | 의미 | 크기 | 소스 |
|----|------|------|------|
| **행 (Row)** | 종목(ticker) — 이벤트 t-1 기준 스냅샷 1행 | N = 30 | `build_snapshot()` |
| **열 (Column)** | 피처 — `NODE_FEAT_COLS` 10개 | F = 10 | `node_features_filled.csv` |
| **값** | z-score 정규화 완료 (mean=0, std=1) | float32 | `_zscore()` |

> **핵심**: 이벤트 1개 = 행렬 1장. 학습 이벤트 2개 = x 행렬 2장.  
> 일반적인 딥러닝(배치 × 샘플)과 달리 **그래프 전체가 1개 샘플**이다.

---

### 1.2 엣지 피처 행렬 `edge_attr` [E × D]

```
              E01_spillover  E04_cap_ratio  E06_corr_250  E07_edge_type
ASML→005930      0.003          0.044          0.068          0.0
AMAT→005930      0.003          0.033          0.084          0.0
4063→005930      0.004          0.021          0.091          0.0
064760→042700    0.001          0.012          0.073          0.0
...
```

| 축 | 의미 | 크기 | 소스 |
|----|------|------|------|
| **행 (Row)** | 엣지(공급망 관계 1쌍) | E = 35 | `edge_features_final.json` |
| **열 (Column)** | 엣지 피처 4개 | D = 4 | `edge_builder.py` |
| **값** | 미정규화 (EdgeEncoder 내부에서 압축) | float32 | `load_edges()` |

> EdgeEncoder: [E × 4] → Linear(4→16) → ELU → Linear(16→1) → **[E × 1]** 스칼라 → GATConv 입력

---

### 1.3 레이블 행렬 `y` / `y_reg` [N × H]

```
         t+1   t+2   t+3   t+4   t+5        AR값(y_reg)
005930    0     0     1     2     2          -0.018 / -0.009 / +0.003 / +0.008 / +0.011
ASML      1     0     0     1     1          -0.003 / -0.015 / -0.012 / +0.002 / +0.001
064760    1     1     0     0     1           ...
```

| 축 | 의미 | 크기 |
|----|------|------|
| **행 (Row)** | 종목(ticker) — x와 동일 순서 필수 | N = 30 |
| **열 (Column)** | 예측 호라이즌 t+1 ~ t+5 | H = 5 |
| **y** | 클래스 정수 0=하락 / 1=보합 / 2=상승 | int64 |
| **y_reg** | 실수 AR 값 (회귀 헤드용) | float32 |

---

### 1.4 전체 데이터 흐름

```
이벤트 1개 → 그래프 1개

[N×10] x
[2×35] edge_index   →  GATConv×3  →  [N×64] 노드 임베딩
[35×4] edge_attr

[N×64] 임베딩  →  HorizonDualHead×5
                      ↓             ↓
               [N×3] logits     [N] AR 예측
                      ↓             ↓
               CrossEntropyLoss   HuberLoss(δ=0.02)
```

---

## 2. 노드 피처 10개 — 선행연구 근거

### N01. 로그수익률 `로그수익률` = ln(Pt / Pt-1)

| 논문 | 기여 |
|------|------|
| Fama (1965) *Random Walks in Stock Market Prices* | 로그수익률의 정규성 근사 — 금융 수익률 표준 표현 |
| MacKinlay (1997) *Event Studies in Economics and Finance*, JEL | AR = Ri - (αi + βi·Rm) — 이벤트 연구의 핵심 |
| Gu, Kelly & Xiu (2020) *Empirical Asset Pricing via ML*, RFS | 94개 ML 피처 중 최상위 예측력 피처 |

**역할**: 이벤트 직전 단기 모멘텀. t-1 수익률이 t+1 반응 방향을 부분적으로 선행.

---

### N02. 이동평균 비율 `MA_20` = 종가 / 20일 이동평균

| 논문 | 기여 |
|------|------|
| Brock, Lakonishok & LeBaron (1992) *Simple Technical Trading Rules*, JF | MA 기반 신호의 통계적 유의성 (1897–1986 실증) |
| Han, Zhou & Zhu (2016) *A Trend Factor*, JFE | MA 비율이 단면 수익률 예측에 유의 |
| Gu et al. (2020) | mom1m~mom12m 모멘텀 피처셋에 포함 |

**역할**: 중기(20일) 추세 대비 현재 위치. >1 = 상승 추세, <1 = 하락 추세.

---

### N03. RSI `RSI` = 14일 RSI (0~1 스케일)

| 논문 | 기여 |
|------|------|
| Wilder (1978) *New Concepts in Technical Trading Systems* | RSI 원조 — 과매수(>0.7) / 과매도(<0.3) 신호 |
| Jegadeesh & Titman (1993) *Returns to Buying Winners*, JF | 단기 모멘텀 효과 — RSI의 이론적 기반 |

**역할**: 과매수 상태에서 충격 발생 시 추가 하락 확률↑.  
**주의**: z-score 재적용 시 과매수/과매도 절대 경계값 의미 소실 → M05 참조.

---

### N04. CVaR `CVaR_60` = 60일 롤링 CVaR(5%)

| 논문 | 기여 |
|------|------|
| Rockafellar & Uryasev (2000) *Optimization of CVaR*, Journal of Risk | CVaR의 수학적 정의 + 코히어런트 리스크 측도 |
| Ang et al. (2006) *The Cross-Section of Volatility and Expected Returns*, JF | 하방 위험이 높은 종목이 충격에 더 취약 |

**역할**: 꼬리 위험. CVaR 큰 기업 = 하락장 손실 폭 큼 = 충격 민감도↑.

---

### N05. 하락비율 `하락비율` = 60일 중 음수 수익률 비율

| 논문 | 기여 |
|------|------|
| Sortino & van der Meer (1991) *Post-Modern Portfolio Theory* | 하방 편차 개념 — 하락 빈도 기반 위험 |
| Bawa & Lindenberg (1977) *Capital Market Equilibrium in MLPM* | Lower Partial Moment 수학적 프레임워크 |

**역할**: CVaR_60이 하락 크기를 측정한다면, 하락비율은 하락 빈도를 측정.  
**주의**: CVaR_60과 높은 상관 → 중복성 문제 (M04 참조).

---

### N06. Garman-Klass 변동성 `Garman_Klass` = 20일 OHLC 변동성

| 논문 | 기여 |
|------|------|
| Garman & Klass (1980) *On the Estimation of Security Price Volatilities*, JBusiness | OHLC 기반 변동성. Close-to-close 대비 약 5배 효율적 |
| Yang & Zhang (2000) *Drift-Independent Volatility Estimation*, JBusiness | Drift 편향 제거 개선판 |

**역할**: 단기 가격 진폭. 고변동성 종목이 충격 후 더 크게 움직임.

---

### N07. Tier `Tier` = 0 / 1 / 2 (공급망 위계)

| 논문 | 기여 |
|------|------|
| Choi & Krause (2006) *Complexity of Supply Chains*, JOM | Tier 구조가 충격 전파 경로를 결정 |
| Zsidisin (2003) *A Grounded Definition of Supply Risk* | Tier별 공급 리스크 차별화 |
| Kleindorfer & Saad (2005) *Managing Disruption Risks*, POM | 위계가 낮을수록(핵심에 가까울수록) 선행 반응 |

**역할**: Tier0(삼성전자)이 충격 흡수 → Tier1 → Tier2 순 지연 전파 패턴.  
**주의**: 범주형을 연속형으로 사용 — 암묵적 등간격 가정 (M06 참조).

---

### N08. 레버리지 `레버리지` = 총부채 / 총자산

| 논문 | 기여 |
|------|------|
| Bhandari (1988) *Debt/Equity Ratio and Expected Stock Returns*, JF | 레버리지↑ → 기대수익률↑ (위험 보상) |
| Fama & French (1992) *The Cross-Section of Expected Stock Returns*, JF | 3-factor에 내재된 레버리지 효과 |
| Altman (1968) *Financial Ratios and Corporate Bankruptcy*, JF | Z-score의 핵심 구성 요소 |

**역할**: 재무 취약성. 고레버리지 기업은 공급 충격 시 재무적 압박 가중.  
**주의**: GAAP 불일치 (M03 참조).

---

### N09. 설비비중 `설비비중` = 유형자산 / 총자산

| 논문 | 기여 |
|------|------|
| Cooper, Gulen & Schill (2008) *Asset Growth and the Cross-Section of Stock Returns*, JF | 자본집약도와 미래 수익률의 음(-)의 관계 |
| Penman, Richardson & Tuna (2007) *The Book-to-Price Effect*, JAR | 자산 구성이 수익률 예측력 차별화 |

**반도체 특화 근거**: 높은 설비비중 = 높은 운영 레버리지 = 매출 감소 시 수익 하락 폭 증폭.  
삼성전자·협력사의 FAB 투자 집약도가 충격 민감도에 직결.  
**주의**: GAAP 불일치 (M03 참조).

---

### N10. 시가총액 로그 `시가총액_로그` = ln(시가총액)

| 논문 | 기여 |
|------|------|
| Banz (1981) *The Relationship Between Return and Market Value*, JFE | 소형주 프리미엄 — size effect |
| Fama & French (1992) | SMB(Small Minus Big) 팩터 |
| Gabaix (2011) *The Granular Origins of Aggregate Fluctuations*, Econometrica | 대기업이 거시 충격 전파에 핵심 역할 |

**역할**: 규모 = 시장 영향력 + 충격 흡수 능력. 삼성전자는 규모가 압도적으로 커 충격 완화 가능.  
**주의**: 통화 혼재 (M01 참조).

---

## 3. 엣지 피처 4개 — 선행연구 근거

### E01. GFEVD 변동성 전이 `E01_spillover_weight`

| 논문 | 기여 |
|------|------|
| Diebold & Yilmaz (2012) *Better to Give than to Receive*, Int'l J. Forecasting | GFEVD 기반 방향성 변동성 전이 측정 |
| Pesaran & Shin (1998) *Generalised Impulse Response Analysis*, Econ Letters | 변수 순서 무관한 GFEVD 공식 |
| Billio et al. (2012) *Econometric Measures of Connectedness*, JFE | 그랜저 인과성 기반 금융 시스템 연결성 |

**역할**: 공급사 수익률 충격이 삼성 수익률 변동의 몇 %를 설명하는가.

---

### E04. 시가총액 비율 `E04_cap_ratio` = min(cap_i, cap_j) / max(cap_i, cap_j)

| 논문 | 기여 |
|------|------|
| Pfeffer & Salancik (1978) *The External Control of Organizations* | 자원의존이론 — 규모 비대칭이 협상력 결정 |
| Crook & Combs (2007) *Bargaining Power in Supply Chains*, JOM | 공급사/구매사 규모 비율과 교섭력 |

**역할**: 경제적 규모 비대칭. 비율 낮을수록(삼성 >> 공급사) 삼성의 협상력 압도적.  
**주의**: 교차 통화 비율 (M02 참조).

---

### E06. 250일 롤링 수익률 상관 `E06_rolling_corr_250`

| 논문 | 기여 |
|------|------|
| Longin & Solnik (2001) *Extreme Correlation of International Equity Markets*, JF | 하락장에서 상관이 급등하는 co-movement 현상 |
| Forbes & Rigobon (2002) *No Contagion, Only Interdependence*, JF | 상관 기반 전염(contagion) 구분 방법론 |
| Onnela et al. (2003) *Dynamic Asset Trees and Black Monday*, Physica A | 주식 상관 네트워크의 동적 변화 |

**역할**: 공급사-삼성 수익률 공동 움직임. 상관↑ → 충격 동시 전파 가능성↑.  
**주의**: 로컬 통화 수익률 기반 — FX 변동 혼입 (M10 참조).

---

### E07. 엣지 타입 `E07_edge_type` = 0 (공급망) / 1 (경쟁)

| 논문 | 기여 |
|------|------|
| Dyer & Singh (1998) *The Relational View*, AMR | 공급자 vs 경쟁자 관계의 이질적 가치 창출 |
| Zhang et al. (2019) *Heterogeneous Graph Neural Network*, KDD | 엣지 타입 이질성 모델링 (HetGNN) |

**역할**: EdgeEncoder가 공급망 엣지(0)와 경쟁 엣지(1)에 서로 다른 가중치 학습.  
**현황**: 현재 공급망 엣지만 35개 (경쟁 엣지 없음) → E07은 모두 0.0 → 사실상 상수.

---

## 4. 피처 논리적 모순 분석

### 심각도 기준

| 기호 | 의미 |
|------|------|
| 🔴 HIGH | 피처 값 자체가 비교 불가 또는 틀림 |
| 🟠 MEDIUM | 정보가 부분 유효하나 구조적 편향 |
| 🟡 LOW | 성능 저하 가능하나 치명적 문제 없음 |

---

### [M01] 🔴 시가총액 통화 혼재 — `시가총액_로그`

**문제**

```
삼성전자   시총 ≈ 450조 KRW  →  ln(4.5×10¹⁴) ≈ 33.7
ASML       시총 ≈ €250B EUR  →  ln(2.5×10¹⁴) ≈ 33.2  (EUR 기준으로 기록 시)
ASML       시총 ≈ $270B USD  →  ln(2.7×10¹¹) ≈ 26.2  (USD 환산 시)
```

어떤 통화로 기록했는지에 따라 같은 기업의 피처값이 7.0이나 차이.
**모델이 통화 차이를 기업 규모 차이로 잘못 학습한다.**

**수정 방법**
```python
# 모든 기업 시총을 USD로 환산 후 로그 취득
fx = {"KR": 1/1350, "JP": 1/150, "US": 1.0, "NL": 1/1.08}
df["시가총액_USD"] = df.apply(
    lambda r: r["시가총액"] * fx.get(r["country"], 1.0), axis=1
)
df["시가총액_USD_로그"] = np.log(df["시가총액_USD"])
```

---

### [M02] 🔴 E04_cap_ratio 교차 통화 비율

**문제**

```
E04 = min(삼성_KRW, ASML_EUR) / max(삼성_KRW, ASML_EUR)
→ 분자·분모 통화가 다름
→ 원/유로 환율 변화만으로 비율이 바뀜 (실제 규모 변화 없음)
```

**확인**: edge_features_final.json에서 `ASML→005930` E04 = 0.044.  
USD 환산 시 ASML($270B) vs 삼성($330B) → 실제 비율 ≈ 0.82 (현재 값과 19배 차이).

**수정 방법**: `rebuild_edges(fx_rates={"KR":1/1350,"JP":1/150,"US":1.0,"NL":1/1.08})` 재실행.  
파라미터는 이미 구현됨. **데이터 재생성만 필요.**

---

### [M03] 🟠 재무 피처 GAAP 불일치 — `레버리지`, `설비비중`

**문제**

| 기업 그룹 | 회계기준 | 주요 차이 |
|-----------|----------|-----------|
| 삼성·국내 협력사 (19개) | **K-IFRS** | IFRS 16: 운용리스 부채 자본화 의무 |
| Tokyo Electron, Shin-Etsu 등 (5개 일본) | **J-GAAP** (일부 IFRS) | 운용리스 부외 처리 가능 → 부채 과소계상 |
| ASML, Air Products (2개) | **IFRS** | J-GAAP과 다르나 K-IFRS와 유사 |
| Applied Materials, Lam Research, KLA (3개) | **US GAAP** | R&D 비용화 → 총자산 과소 → 레버리지 과대 |

같은 "총부채/총자산"이지만 계산 기준이 다름.

**단기 수정안**: 일본 기업(Tier에 "JP"인 기업)의 재무 피처를 전체 평균으로 대체.  
**장기 수정안**: IFRS 기준 재무 데이터 수집 (WRDS, Bloomberg).

---

### [M04] 🟠 변동성 피처 3중 중복 — `CVaR_60`, `하락비율`, `Garman_Klass`

**문제**

| 피처 | 측정 대상 | 기간 | 방법 |
|------|-----------|------|------|
| CVaR_60 | 하락 **크기** (tail loss) | 60일 | Close-to-close return |
| 하락비율 | 하락 **빈도** | 60일 | Close-to-close return |
| Garman_Klass | 전체 **진폭** | 20일 | OHLC range |

세 피처 간 상관계수는 일반적으로 0.65~0.80 추정.

**영향**: 신경망에서 다중공선성의 직접 영향은 선형 모델보다 적으나,
10개 피처 중 3개가 유사 정보를 전달하면 나머지 7개 피처 학습 효율 감소.

**수정 권고**: `CVaR_60` 또는 `하락비율` 중 하나 제거.  
Garman_Klass가 OHLC 기반으로 정보 효율이 가장 높으므로 유지 권장.

```python
# 검증 방법
df[['CVaR_60','하락비율','Garman_Klass']].corr()
```

---

### [M05] 🟠 RSI z-score 재정규화 — 과매수/과매도 의미 손실

**문제**

```python
# RSI는 이미 [0, 1] 범위로 정의된 지표
# build_snapshot() 안에서 _zscore() 일괄 적용

rsi_원래값 = 0.75  # 과매수 신호 (>0.7)
rsi_zscore  = (0.75 - mean_rsi) / std_rsi  # 예: 1.3 → 과매수 경계 사라짐
```

기술적 분석에서 RSI의 핵심은 **절대값 임계점** (70/30선)인데,
z-score 이후 그 정보가 사라져 단순 순위 정보만 남음.

**수정 방법**: `_zscore()` 내부에서 RSI 열 제외.

```python
def _zscore(df: pd.DataFrame) -> pd.DataFrame:
    no_zscore = ["RSI"]  # 이미 [0,1] 정규화된 피처
    std = df.drop(columns=no_zscore).std().replace(0.0, 1.0)
    normalized = (df.drop(columns=no_zscore) - df.drop(columns=no_zscore).mean()) / std
    return pd.concat([normalized, df[no_zscore]], axis=1)[df.columns]
```

---

### [M06] 🟠 Tier 범주형 → 연속형 오용

**문제**

```
Tier 값: 0, 1, 2  →  GATConv Linear 레이어에 연속형으로 입력
암묵적 가정: Tier2 = 2 × Tier1 = 2 × (Tier0 + 1)
실제 의미: 위계 순서만 있음 (등간격 아님)
```

**수정 방법**: One-hot encoding.

```python
# Tier 1차원 → 3차원 One-hot
# NODE_FEAT_COLS에서 "Tier" 제거 후
# feature_builder에서 pd.get_dummies(df["Tier"], prefix="Tier") 추가
# node_feat_dim: 10 → 12
```

---

### [M07] 🟡 재무 피처와 시장 피처의 시간 불일치

**문제**

| 피처 그룹 | 갱신 주기 | 이벤트 t-1 기준 |
|-----------|-----------|-----------------|
| 로그수익률, MA_20, RSI, CVaR_60, 하락비율, Garman_Klass | 일별 | 전일 값 |
| 레버리지, 설비비중 | 분기/연간 | 가장 최근 보고서 |

2024-08-05 엔캐리 급락 이벤트:
- 일별 피처: 2024-08-02 기준
- 재무 피처: 2024 Q1 보고서 (2024-03-31) → **약 4개월 lag**

3월 이벤트 vs 8월 이벤트에서 재무 피처의 신선도 불균일.

**수정 방법**: 이벤트 시점 기준 가장 최근 분기 보고서 날짜 명시적 추적.

---

### [M08] 🟡 E01 전체 샘플 leakage

**문제**

```
spillover_matrix.csv 생성 기간: 추정 2018–2025 (전체)
2019년 이벤트에 적용되는 E01: 2022, 2024년 데이터 포함
→ 이벤트 이후 정보가 이벤트 피처로 사용됨
```

**수정 방법**: `rebuild_edges(as_of_date="2019-07-01")` 이벤트별 재실행.  
파라미터 이미 구현됨. **재생성만 필요.**

---

### [M09] 🟡 E06 수익률 상관에 FX 변동 혼입

**문제**

```python
# KRW 기준 삼성 vs JPY 기준 Tokyo Electron 수익률 상관
corr = ret_pivot["005930"].corr(ret_pivot["8035"])
# KRW/JPY 환율 급변 기간 → 순수 비즈니스 상관과 무관한 FX 효과 혼입
```

2024년 엔캐리 급락: JPY 급등 → 일본 기업 KRW 환산 수익률 급등 → 삼성과 상관 왜곡.

**수정 방법**: USD 헤지 수익률로 상관 재계산.

---

### [M10] 🟡 E07_edge_type 사실상 상수

**문제**

`edge_features_final.json` 35개 엣지 모두 공급망 엣지 → `E07_edge_type = 0`.  
경쟁 엣지(삼성↔다른 팹리스)가 없어 E07은 변별력 없음.

**현황**: EdgeEncoder는 E07을 입력받아 압축하지만, 모든 값이 0이라 학습 효과 없음.  
**수정 방법**: 공급망 엣지에 추가로 경쟁사(인텔, 마이크론 등) 또는 고객사(애플, 퀄컴 등) 엣지 추가.

---

## 5. 미사용 피처 — CSV에 있으나 미활용

### 5.1 node_features_filled.csv 추가 가능 컬럼

| 컬럼 | 설명 | 추가 가치 | 우선순위 |
|------|------|-----------|----------|
| `변동성_20일` | 20일 Close-to-close 표준편차 | **σ(t) 동적 레이블링 직접 활용** | 🔴 즉시 |
| `거래량증가율` | 거래량 변화율 | 이벤트 전 정보 거래자 신호 | 🟠 권장 |
| `BB_상단`, `BB_하단` | 볼린저밴드 | BB 위치 = `(종가-하단)/(상단-하단)` | 🟡 선택 |

### 5.2 edge_features_final.json 미사용 필드

| 필드 | 실제값 분포 | 활용 여부 | 판단 |
|------|-------------|-----------|------|
| `ind_sim` | 모두 0.6 (상수) | ❌ 미사용 | **상수 → 제거 권고** |
| `tier_dist` | {1, 2} | ❌ 미사용 | Tier1 직접 공급(1) vs Tier2 간접(2) 구분 → **추가 검토 권장** |

---

## 6. 수정 우선순위 로드맵

| 순위 | 모순 | 작업 | 난이도 |
|------|------|------|--------|
| 1 | M02: E04 교차 통화 | `rebuild_edges(fx_rates={...})` | 🟢 즉시 가능 |
| 2 | M08: E01 Leakage | 이벤트별 `rebuild_edges(as_of_date=...)` | 🟢 즉시 가능 |
| 3 | M04: 변동성 중복 | `CVaR_60` 또는 `하락비율` 제거 | 🟢 즉시 가능 |
| 4 | M05: RSI z-score | `_zscore()` RSI 예외 처리 | 🟢 즉시 가능 |
| 5 | M06: Tier One-hot | 피처 전처리 + node_feat_dim 10→12 | 🟡 중간 |
| 6 | M10: E07 상수 | 경쟁사/고객사 엣지 추가 데이터 | 🟠 데이터 수집 |
| 7 | M01: 시가총액 통화 | CSV에 시가총액_USD_로그 컬럼 추가 | 🔴 데이터 재수집 |
| 8 | M03: GAAP 불일치 | IFRS 기준 재무 데이터 수집 | 🔴 데이터 재수집 |
| 9 | M07: 시간 불일치 | 분기별 재무 날짜 추적 로직 | 🟡 중간 |
| 10 | M09: E06 FX 혼입 | USD 헤지 수익률 기반 상관 재계산 | 🔴 FX 데이터 |

---

## 7. 권고 피처셋

### 현행 유지 (즉시 적용 권고 수정 포함)

```python
NODE_FEAT_COLS = [
    "로그수익률",     # 단기 모멘텀 — 유지
    "MA_20",         # 중기 추세 — 유지
    "RSI",           # 과매수/과매도 — z-score 예외 처리 필요 (M05)
    "Garman_Klass",  # OHLC 변동성 — 유지 (CVaR_60 또는 하락비율 제거 후)
    # "CVaR_60",     # ← 제거 권고 (Garman_Klass와 중복 — M04)
    "하락비율",       # 유지하되 CVaR_60 제거 시 역할 분리됨
    "Tier",          # One-hot 전환 권고 (M06) — 단기 유지
    "레버리지",       # GAAP 이슈 인지 후 유지 (M03)
    "설비비중",       # GAAP 이슈 인지 후 유지 (M03)
    "시가총액_로그",  # 통화 혼재 인지 후 유지 (M01)
]
```

### 이상적 (데이터 정비 후)

```python
NODE_FEAT_COLS_IDEAL = [
    "로그수익률",          # 단기 모멘텀
    "MA_20",              # 중기 추세
    "RSI",                # z-score 예외 처리 적용
    "Garman_Klass",       # 변동성 (CVaR/하락비율 통합)
    "거래량증가율",         # 이벤트 전 이상 거래 신호
    "Tier_0","Tier_1","Tier_2",  # One-hot (3차원)
    "레버리지",             # IFRS 통일 기준
    "설비비중",             # IFRS 통일 기준
    "시가총액_USD_로그",    # USD 환산 후 로그
]
# → node_feat_dim: 10 → 12 (Tier One-hot 포함)
```

---

## 참고 문헌

| 분류 | 논문 |
|------|------|
| 수익률·이벤트 연구 | Fama (1965); Black & Scholes (1973); MacKinlay (1997) JEL |
| 기술적 지표 | Wilder (1978); Brock et al. (1992) JF; Jegadeesh & Titman (1993) JF |
| 변동성 추정 | Garman & Klass (1980) JBusiness; Yang & Zhang (2000) JBusiness |
| 하방 위험 | Bawa & Lindenberg (1977); Sortino & van der Meer (1991); Rockafellar & Uryasev (2000) |
| 단면 수익률 | Ang et al. (2006) JF; Banz (1981) JFE; Fama & French (1992) JF |
| ML 피처 | Gu, Kelly & Xiu (2020) RFS |
| 재무 레버리지 | Bhandari (1988) JF; Altman (1968) JF; Cooper et al. (2008) JF |
| 공급망 위계 | Choi & Krause (2006) JOM; Zsidisin (2003); Kleindorfer & Saad (2005) POM |
| 네트워크·Spillover | Diebold & Yilmaz (2012); Pesaran & Shin (1998); Billio et al. (2012) JFE |
| 엣지 이질성 | Dyer & Singh (1998) AMR; Zhang et al. (2019) KDD |
| 공급망 교섭력 | Pfeffer & Salancik (1978); Crook & Combs (2007) JOM |
| 수익률 상관 | Longin & Solnik (2001) JF; Forbes & Rigobon (2002) JF |
| 불확실성 보정 | Guo et al. (2017) ICML (Temperature Scaling); Gal & Ghahramani (2016) ICML (MC Dropout) |
