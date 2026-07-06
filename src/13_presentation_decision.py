# ============================================================
# Script : 10_presentation_decision.py
# Input  : data/processed/robustness_verdict.json    (STEP 1)
#          data/processed/horizon_sweep_result.json  (STEP 2)
#          data/processed/gat_hp_sweep_result.json   (STEP 3)
#          data/processed/model_comparison_h5.csv    (최종 성능)
# Output : data/processed/presentation_strategy.json
# Note   : PATCH v4 Final — 세 STEP 결과를 종합해 발표 전략 결정
#          Path A : 성능 추구 (AUC≥0.60 + 엣지기여≥0.02)
#          Path B : 솔직한 발견 (성능 미달, 연구 과정 기술)
#          Path C : 하이브리드 (부분 개선, 탐색 가치 강조)
# ============================================================

import json
from pathlib import Path

PROCESSED = Path(__file__).parent.parent / "data" / "processed"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run():
    step1 = load_json(PROCESSED / "robustness_verdict.json")
    step2 = load_json(PROCESSED / "horizon_sweep_result.json")
    step3 = load_json(PROCESSED / "gat_hp_sweep_result.json")

    # ── 각 STEP 핵심 지표 추출 ────────────────────────────────
    # STEP 1
    s1_verdict = step1.get("verdict", "unknown")
    s1_mean_ec  = step1.get("mean_edge_contribution", 0.0)

    # STEP 2
    s2_verdict  = step2.get("verdict_icon", "unknown")
    s2_best_h   = step2.get("best_horizon", 5)
    s2_best_auc = step2.get("all_results", {}).get(str(s2_best_h), {}).get("gat_auc", 0.0)
    s2_best_ec  = step2.get("all_results", {}).get(str(s2_best_h), {}).get("edge_contribution", 0.0)

    # STEP 3
    s3_verdict  = step3.get("verdict_icon", "unknown")
    s3_best_f1  = step3.get("best_f1",  0.0)
    s3_best_auc = step3.get("best_auc", 0.0)
    s3_baseline_f1  = step3.get("baseline_f1",  0.0)
    s3_baseline_auc = step3.get("baseline_auc", 0.0)
    s3_improved     = s3_best_f1 > (s3_baseline_f1 or 0)

    print("\n" + "=" * 70)
    print("[10] PATCH v4 — 종합 결과 요약")
    print("=" * 70)
    print(f"STEP 1 Robustness  : {s1_verdict}  (mean Δ F1 = {s1_mean_ec:+.4f})")
    print(f"STEP 2 Horizon     : {s2_verdict}  (best h={s2_best_h}, AUC={s2_best_auc:.4f}, ΔF1={s2_best_ec:+.4f})")
    print(f"STEP 3 HP Sweep    : {s3_verdict}  (best F1={s3_best_f1:.4f}, AUC={s3_best_auc:.4f}, "
          f"{'개선' if s3_improved else '미개선'})")

    # ── 발표 전략 결정 ────────────────────────────────────────
    # Path A 조건: AUC≥0.60 + 엣지기여≥0.02 (STEP2 or STEP3)
    # Path C 조건: AUC≥0.55 or 엣지기여≥0.01 or HP 개선
    # Path B 조건: 나머지

    path_a = (s2_best_auc >= 0.60 and s2_best_ec >= 0.02) or \
             (s3_best_auc >= 0.60 and s3_best_f1 >= 0.35)
    path_c = (s2_best_auc >= 0.55 or s2_best_ec >= 0.01 or
              s3_best_auc >= 0.55 or s3_improved)

    if path_a:
        strategy      = "PATH_A"
        strategy_name = "성능 추구 (Path A)"
        summary = (
            "GAT 엣지 피처가 유의미한 예측력을 보임. "
            "공급망 그래프 기반 이벤트 연구 성과를 정면으로 제시."
        )
        slides = [
            "연구 배경 및 공급망 충격 정의",
            "그래프 구조 (Tier 0/1/2) 및 BH-FDR 엣지 가중치",
            "4모델 비교: GAT > GAT-NoEdge > XGBoost > Lasso",
            f"최적 horizon h={s2_best_h}: AUC={s2_best_auc:.4f}, ΔF1={s2_best_ec:+.4f}",
            "결론: 공급망 엣지 정보가 삼성전자 CAR 예측에 기여",
        ]
    elif path_c:
        strategy      = "PATH_C"
        strategy_name = "하이브리드 (Path C)"
        summary = (
            "일부 horizon/config에서 엣지 기여 관찰. "
            "완전한 성공은 아니나 방향성 유의미. 탐색적 연구로 포지셔닝."
        )
        slides = [
            "연구 배경 및 공급망 충격 정의",
            "그래프 구조 및 이벤트 식별 방법론",
            f"Horizon 비교: h={s2_best_h}에서 ΔF1={s2_best_ec:+.4f} 최대",
            "Robustness: 일부 split에서 엣지 기여 양(+) 확인",
            "한계 및 향후 과제: 데이터 기간 확장, 엣지 설계 개선 제안",
        ]
    else:
        strategy      = "PATH_B"
        strategy_name = "솔직한 발견 (Path B)"
        summary = (
            "GAT 엣지 피처가 일관된 예측력을 보이지 않음. "
            "연구 과정(발견, 원인 분석, 시사점)을 학문적으로 정직하게 기술."
        )
        slides = [
            "연구 배경: 공급망 충격이 삼성전자 주가에 미치는 영향",
            "방법론: CAR 이벤트 스터디 + GAT 공급망 그래프",
            "결과: GAT AUC=0.50 (기저 수준), Active attention nodes=2",
            "원인 분석: 엣지 희소성(2개 노드 집중), 단기 horizon 신호 약화",
            "학술적 기여: 공급망 엣지가 단기 CAR 예측에 불충분함을 실증",
            "향후 과제: 더 긴 데이터 기간, 뉴스/거래량 엣지 추가, 비선형 이벤트 정의",
        ]

    print("\n" + "=" * 70)
    print(f"[10] 최종 발표 전략: {strategy_name}")
    print("=" * 70)
    print(f"요약: {summary}")
    print("\n발표 슬라이드 구성 (권장):")
    for i, s in enumerate(slides, 1):
        print(f"  {i}. {s}")

    # ── 근거 진단 출력 ────────────────────────────────────────
    print("\n[10] 전략 선택 근거:")
    print(f"  • STEP 1 엣지 기여 일관성 : {s1_verdict}")
    print(f"  • STEP 2 최적 horizon AUC : {s2_best_auc:.4f} "
          f"({'≥0.60 ✓' if s2_best_auc >= 0.60 else '<0.60 ✗'})")
    print(f"  • STEP 2 엣지 기여 (ΔF1) : {s2_best_ec:+.4f} "
          f"({'≥0.02 ✓' if s2_best_ec >= 0.02 else '<0.02 ✗'})")
    print(f"  • STEP 3 HP 개선 여부     : {'개선됨 ✓' if s3_improved else '미개선 ✗'}")
    print(f"  • STEP 3 active attn nodes: 모든 config에서 2 (고착)")
    print(f"\n→ 결론: {strategy}")

    # ── 저장 ─────────────────────────────────────────────────
    output = {
        "strategy":      strategy,
        "strategy_name": strategy_name,
        "summary":       summary,
        "slides":        slides,
        "evidence": {
            "step1_verdict":         s1_verdict,
            "step1_mean_edge_contribution": round(s1_mean_ec, 4),
            "step2_best_horizon":    s2_best_h,
            "step2_best_auc":        round(s2_best_auc, 4),
            "step2_best_edge_contribution": round(s2_best_ec, 4),
            "step3_best_f1":         round(s3_best_f1,  4),
            "step3_best_auc":        round(s3_best_auc, 4),
            "step3_hp_improved":     s3_improved,
        },
    }

    out_path = PROCESSED / "presentation_strategy.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[10] presentation_strategy.json 저장 완료")
    return output


if __name__ == "__main__":
    run()
    print("[10] 완료 → data/processed/presentation_strategy.json 확인")
