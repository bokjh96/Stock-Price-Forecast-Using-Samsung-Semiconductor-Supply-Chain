# BTS Project — 현재 작업 상태 (2026-05-05, CITRAS-PIVOT 기준)

> 이 파일은 프로젝트를 처음 보는 사람이 현재 상태를 파악하고 이어받을 수 있도록 작성되었습니다.

---

## 1. 프로젝트 한 줄 요약

삼성전자 + SK하이닉스 반도체 공급망(Tier2 → 이중 앵커) 충격 전파 경로를 **LogisticRegression (L1/L2)**으로 예측하는 프로젝트.
CAR_60 기반 Market Model 레이블, 4-Fold Walk-forward CV, 21D 앵커-중립 피처.

---

## 2. 환경 설정

```bash
# Python 버전: 3.13 (uv 관리)
uv sync          # 의존성 설치
# 실행 시 반드시 PYTHONIOENCODING=utf-8 환경변수 설정 (Windows cp949 인코딩 문제)
$env:PYTHONIOENCODING="utf-8"; uv run python src/07j_linear_modeling.py
```

---

## 3. CITRAS-PIVOT 파이프라인 현황

### 실행 순서

```bash
python collect_data.py
python prepare_proxies.py           # AI 글로벌(8종) + 국내 HBM(4종)
python src/00_data_loader.py        # shift(1) 적용, 131컬럼
python src/01_preprocessing.py      # clean_df
python src/05_derived_index.py      # AI 모멘텀 4종 포함 (60컬럼)
python src/06f_dual_anchor_labels.py             # 이중 앵커 레이블 530건
python src/07i_feature_engineering_linear.py     # 21D 피처
python src/07j_linear_modeling.py                # LR 모델링
python src/08_walk_forward_cv_linear.py          # 4-Fold Walk-forward CV
```

### 스크립트별 실행 상태

| 스크립트 | 상태 | 산출물 |
|----------|:----:|--------|
| `collect_data.py` | ✅ 완료 | data/raw/ 원본 CSV |
| `prepare_proxies.py` | ✅ 완료 | ai_global_prices.csv, k_hbm_prices.csv |
| `src/00_data_loader.py` | ✅ 완료 | master_df.pkl (131컬럼), returns_df.pkl |
| `src/01_preprocessing.py` | ✅ 완료 | clean_df.pkl |
| `src/05_derived_index.py` | ✅ 완료 | derived_indices.csv (60컬럼, AI 4종 포함) |
| `src/06f_dual_anchor_labels.py` | ✅ 완료 | labels_binary_h60_dual.csv (530건) |
| `src/07i_feature_engineering_linear.py` | ✅ 완료 | features_linear_flat.pkl (21D) |
| `src/07j_linear_modeling.py` | ✅ 완료 | linear_model_result.json |
| `src/08_walk_forward_cv_linear.py` | ✅ 완료 | walk_forward_cv_linear_summary.json |

---

## 4. 현재 확정된 결과

### Walk-forward CV (PHASE3, Leak-free, 양성 49.8%)

| Fold | Val 기간 | AUC | MCC |
|------|---------|-----|-----|
| 1 | 2021 | 0.5291 | -0.015 |
| 2 | 2022 | **0.5990** | **+0.112** |
| 3 | 2023 | 0.2890 | -0.203 |
| 4 | 2024 | **0.5880** | **+0.116** |
| **평균** | | **0.5013** | -- |
| **Fold 3 제외** | | **0.5720** | **+0.071** |

### 07j 단일 모델 (PHASE3)

| 지표 | 값 | 판정 |
|------|-----|------|
| Test AUC | 0.4178 | FAIL |
| Test MCC | 0.0000 | FAIL |
| Best HP | L1, C=0.001 | 퇴화 (계수 전부 0) |

### 피처 중요도 상위 (PHASE2 07j)

| 순위 | 피처 | 설명 |
|------|------|------|
| 1 | graph_direct_sdi_mean | 공급망 수급 불균형 지수 |
| 2 | mac_usd_krw | 원/달러 환율 |
| 3 | mac_aig_tsm | TSMC 수익률 (AI 피처) |
| 4 | mac_short_ban | 공매도 금지 더미 |
| 5 | mac_spread_nvda_disconnect | NVDA-DRAM 스프레드 |

---

## 5. 핵심 진단 결과

- **2023 체제전환 확정**: Fold 3(2023 Val) 양성 비율 26.6% vs Train 55.9% → 신호-레이블 관계 역전
- **07j 퇴화 원인**: C=0.001 L1 정규화가 계수 전부 0으로 만들어 predict_proba 상수 0.5 반환
- **신뢰 가능한 지표**: WF CV Fold 2 (AUC=0.599, MCC=+0.112), Fold 4 (AUC=0.588, MCC=+0.116)

---

## 6. 잔존 과제 (다음 단계 후보)

| 과제 | 설명 | 우선순위 |
|------|------|---------|
| 2023H2+ only 모델 | 2023 체제전환 이후 데이터로만 Train → Fold 3 제외 AUC=0.572 조건 충족 | 높음 |
| 추가 앵커 | POSCO인터내셔널 등 소재 앵커 추가 → 이벤트 800+ 확보 | 중간 |
| 팩터 로테이션 추적 | WF 롤링에서 AI 피처 계수 상승 모니터링 | 낮음 |

---

## 7. 주요 산출물 경로

| 파일 | 내용 |
|------|------|
| `data/processed/labels_binary_h60_dual.csv` | 이중 앵커 레이블 530건 (Samsung K=3.5, Hynix K=5.0) |
| `data/processed/features_linear_flat.pkl` | 21D 피처 (anchor 3 + graph 4 + macro 14) |
| `data/processed/linear_model_result.json` | 07j LR 결과 (AUC, MCC, 피처 중요도, 연도별 breakdown) |
| `results/walk_forward_cv_linear_summary.json` | 4-Fold WF CV 결과 |
| `data/raw/ai_global_prices.csv` | NVDA/TSM/AVGO/MRVL/MSFT/GOOGL/AMZN/META 가격 |
| `data/raw/k_hbm_prices.csv` | 국내 HBM 4종 가격 |

---

## 8. 설계 결정 확정 사항

- GAT 폐기: Holdout AUC=0.4506, Wilcoxon p=0.92
- 앵커: Samsung(005930) + SK하이닉스(000660)
- 레이블: CAR_60, Market Model, Samsung K=3.5, Hynix K=5.0
- US 데이터: shift(1) 필수 (한/미 시차 보정)
- 피처: 21D = anchor 3 + graph 4 + macro 14
- Purging: 경계 ±45일 제거 (CAR_60 윈도우 겹침 방지)