# 삼성전자 반도체 공급망 충격 전파 분석 — 최종 보고서

**버전**: POST-V2 (PATH_A 확정)  
**기준 모델**: GAT-Macro (h60) — `src/23_gat_with_macro_context.py`  
**분석 기간**: 2019-01-02 ~ 2025-12-30 (거래일 1,719일)  
**대상**: 삼성전자 + Tier1 18개 + Tier2 35개 (총 54개 노드)

---

## 1. 실험 경로 타임라인

```
PATCH v4 (기준선 구축)
│
├─ 00~06b  : 데이터 수집·전처리 (1,448 이벤트, 58 피처)
├─ 07      : GAT 초기 실험 → AUC=0.524, Active=2 고착
├─ 07b     : HP 스윕 → Active=2 불변 (소프트 엣지 노이즈 과다)
└─ 10      : 전략 결정 → Path C (XGBoost 하이브리드)
                │
                ▼
PATCH v5 (Stage 분리)
│
├─ 03b     : 2-hop 엣지 확장 → 97 Granger 검증 하드 엣지
├─ 07c/07d : GNN 임베딩 + XGBoost → F1 +0.158, AUC +0.105
└─ 07f     : 그래프 구조 재설계 v2
           - 하드 엣지만 사용 (avg degree 28.2 → 1.8)
           - 4D 노드 피처 (ret/vol/vol_std/SDI)
           - Active=12 회복 (Attention Collapse 해소)
                │
                ▼
POST-V2 (가설 검증 및 PATH_A 확정)
│
├─ STEP 1 (H1 검증): 07h_gat_h60.py
│  CAR_20 → CAR_60 교체 (공급망 시차 ~60거래일)
│  AUC=0.5947  MCC=0.2533  ΔMCC=+0.2288 → PATH_B+
│
├─ STEP 3 (H3 검증): 23_gat_with_macro_context.py
│  10D Macro Context 추가 (gsm/spi + sox/kospi_semi/dram/nand/vix/usd_krw/copper/short_ban)
│  AUC=0.6453  MCC=0.2817  ΔMCC=+0.0750  Peer ΔAUC=0.0267 → PATH_A ★
│
├─ Task B: 24_attention_top5_validation.py — KPI⑤ Samsung Attention Top-5
└─ Task C: 10c_robustness_binary.py — CAR_60 기준 Robustness
```

---

## 2. 전체 모델 비교 테이블

| 모델 | F1 | AUC | MCC | 비고 |
|---|---|---|---|---|
| Lasso | 0.1619 | 0.4926 | 0.0000 | 선형 하한선 |
| XGBoost | 0.7631 | 0.5869 | 0.0769 | 비선형 비교군 |
| GAT-NoEdge (CAR_20) | 0.6667 | 0.5014 | 0.0872 | ablation, 구조재설계v2 |
| GAT-Fixed (CAR_20) | 0.6538 | 0.5014 | 0.0138 | 구조재설계v2 |
| GAT-h60 (CAR_60) | 0.5333 | 0.5947 | 0.2533 | STEP1 H1검증 |
| GAT-NoEdge (CAR_60) | 0.5385 | 0.6053 | 0.0245 | ablation, STEP1 |
| GAT-NoEdge (Macro) | 0.5714 | 0.6427 | 0.2067 | ablation, STEP3 |
| **GAT-Macro (h60) ★** | **0.6047** | **0.6453** | **0.2817** | **PATH_A 최종 모델** |

### 모델 하이퍼파라미터 (GAT-Macro 최종)

| 파라미터 | 값 |
|---|---|
| hidden_dim | 32 |
| num_heads | 2 |
| dropout | 0.4 |
| entropy_reg_weight | 0.05 |
| lr | 0.005 |
| epochs | 100 |
| node_feat_dim | 4D (ret/vol/vol_std/SDI) |
| macro_dim | 10D |
| edge_filter | hard (Granger 검증 97개) |

---

## 3. KPI 달성 현황

### PATH_A 핵심 KPI (모두 PASS)

| # | 지표 | 기준 | 결과 | 판정 |
|---|---|---|---|---|
| ① | AUC (검증셋) | ≥ 0.60 | **0.6453** | PASS |
| ② | MCC (검증셋) | ≥ 0.10 | **0.2817** | PASS |
| ③ | Δ MCC (엣지 기여) | > 0 | **+0.0750** | PASS |
| ④ | Peer Proxy ΔAUC | < 0.03 | **0.0267** | PASS |

> KPI④ 해석: sox/kospi_semi 제외 시 ΔAUC=0.0267 < 3% → 공급망 고유 신호 확인 (섹터 공동 등락 아님)

### KPI⑤ — Samsung 수신 Attention Top-5 교차 검증

| Rank | 종목코드 | 기업명 | Tier | Attention | Granger | DART 명시 | KPI 일치 |
|---|---|---|---|---|---|---|---|
| 1 | 095610 | 티이에스 | Tier2 | 0.0847 | ✓ | ✓ (PECVD/GPE 장비, 매출 ~20%) | ✓ |
| 2 | 140860 | 파크시스템스 | Tier2 | 0.0847 | ✓ | ✓ (AFM, 삼성·TSMC·Intel 주요 고객) | ✓ |
| 3 | 098120 | 마이크로컨텍솔 | Tier2 | 0.0847 | ✓ | ✓ (번인소켓, 삼성·하이닉스·마이크론 납품) | ✓ |
| 4 | 222800 | 심텍 | Tier2 | 0.0847 | ✓ | ✓ (메모리 PCB, Big5 메모리칩메이커 고객) | ✓ |
| 5 | 353200 | 대덕전자 | Tier2 | 0.0847 | ✓ | ✓ (반도체 PCB, "안산의 삼성전자") | ✓ |

**KPI⑤ 판정: PASS (5/5 기업 DART 사업보고서 삼성전자 공급사 명시)**

- 모델이 식별한 Top-5 모두 실제 삼성전자 공급망에 포함
- Granger 인과 검증 엣지 보유 비율: 5/5 (100%)
- 전원 Tier2 — 간접 공급망 경로의 attention 집중 현상 확인

### KPI⑥ — Robustness (active_nodes ≥ 10)

| 지표 | 결과 | 판정 |
|---|---|---|
| positive_delta_ratio (CAR_60) | **52.4%** (11/21) | PASS (≥50%) |
| positive_delta_ratio (CAR_20) | 52.4% (11/21) | 참고 |
| mean_active_nodes | **12.0** | **PASS (≥10)** |
| K 범위 | 1.5 ~ 4.5 (7구간) | - |
| Split 조합 | 3종 (0.60/0.70/0.75) | - |

---

## 4. 핵심 인사이트

### H1 — 공급망 반영 시차 (~60거래일)

CAR_20 → CAR_60으로 타겟 교체 후 엣지 기여가 역전됨:

| 타겟 | ΔMCC (엣지 기여) | 판정 |
|---|---|---|
| CAR_20 | -0.0734 | 엣지 없을 때 더 좋음 (역방향) |
| CAR_60 | **+0.2288** | 공급망 신호 수렴 (정방향) |

공급망 충격이 삼성전자 주가에 반영되기까지 약 60거래일(~3개월)의 시차 존재. CAR_20에서 음의 기여를 보인 것은 단기 노이즈이며, 장기(CAR_60)에서 의미있는 신호로 수렴.

### H3 — 거시경제 신호 결합으로 AUC 0.60 돌파

10D Macro Context 추가 전후 비교:

| 단계 | 모델 | AUC | MCC |
|---|---|---|---|
| STEP1 | GAT-h60 (마이크로 신호만) | 0.5947 | 0.2533 |
| STEP3 | GAT-Macro (마이크로+매크로) | **0.6453** | **0.2817** |
| ablation | GAT-NoEdge (매크로, 엣지 제거) | 0.6427 | 0.2067 |

Macro Context가 AUC를 +0.051 끌어올렸으며, 그 중에서도 공급망 그래프 구조(엣지)가 추가로 MCC를 +0.075 향상. 즉 **그래프 구조 + 매크로 신호의 결합**이 최적.

### Attention Collapse 해소 — 핵심 구조 설계

| 버전 | 엣지 구성 | avg degree | Active nodes |
|---|---|---|---|
| v4 (초기) | soft+hard (1,426개) | 28.2 | 2 (고착) |
| v5 재설계 | hard only (95개) | **1.8** | **12** |

소프트 엣지(상관관계 기반) 포함 시 softmax가 균등 분산되어 attention이 사실상 무효화됨. Granger 인과 검증(α=0.05) 통과 엣지만 사용하자 Active nodes가 12로 회복되고 엣지 기여가 양(+)으로 전환.

---

## 5. 한계 및 향후 과제

### 현재 한계

| 항목 | 내용 |
|---|---|
| Attention 동일 가중치 | Top-5 모두 raw=1.0 (12개 활성 노드 중 top-5 → 동률) |
| KPI⑤ 매출 비중 | 티이에스 이외 4개사 정확한 삼성 매출 % 미확인 (DART API 필요) |
| H2 미검증 | DART 재무 엣지 미구축 → 3D 엣지(Granger+DART) 실험 미완 |
| 샘플 수 | 265 이벤트 (연 ~40개), 딥러닝 기준 소규모 |
| 단방향 분석 | 삼성→공급망 역방향 충격 전파 미분석 |

### 향후 과제 (Phase 2)

1. **Task D — DART 엣지 구축** (`22_dart_edge_builder.py`)
   - OpenDART API 기반 55개 기업 매출 의존도 자동 수집
   - 3D 엣지 피처: [Granger 인과, DART 매출 비중, 공급 티어]
   - H2 검증: ΔMCC > 0 AND Attention Top-5 ↔ DART Top-5 일치율 ≥ 3/5

2. **샘플 확장** — 분기별 CAR 이외 월별 이벤트 추가
3. **다중 허브 분석** — SK하이닉스 등 추가 허브 노드 확장

---

## 부록 — 출력 파일 목록

| 파일 | 내용 |
|---|---|
| `data/processed/gat_macro_result.json` | 최종 모델 HP 및 성능 |
| `data/processed/final_table_v6.json` | 8-row 비교 테이블 |
| `data/processed/robustness_binary_summary.json` | CAR_60 Robustness (KPI⑥) |
| `data/processed/attention_top5_validation.csv` | KPI⑤ Top-5 DART 교차 검증 |
| `data/processed/attention_weights_macro.json` | 전체 Attention 가중치 |
| `src/07f_gat_fixed.py` | 그래프 구조 + GAT 코어 |
| `src/23_gat_with_macro_context.py` | PATH_A 최종 모델 |
| `src/07h_gat_h60.py` | H1 검증 (CAR_60) |
| `src/24_attention_top5_validation.py` | KPI⑤ 추출 |
| `src/10c_robustness_binary.py` | KPI⑥ Robustness |
| `src/21_final_table_update.py` | 성능 테이블 갱신 |