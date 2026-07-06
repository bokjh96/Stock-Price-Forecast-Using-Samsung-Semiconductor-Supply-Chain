# ============================================================
# Script : 06c_horizon_sweep.py
# Input  : (06, 06b, 07 를 각 horizon마다 재실행)
# Output : data/processed/model_comparison_h5.csv
#          data/processed/model_comparison_h10.csv
#          data/processed/model_comparison_h20.csv
#          data/processed/horizon_sweep_result.json
# Note   : CAR_HORIZON 환경변수로 06_label_generation.py 제어
#          PATCH v4 STEP 2 — 예측 horizon 확장으로 신호 강화 시도
# ============================================================

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
SRC       = Path(__file__).parent

HORIZONS = [5, 10, 20]


def run():
    results = {}

    for h in HORIZONS:
        print(f"\n{'='*70}")
        print(f"[06c] HORIZON = {h} 실행 중...")
        print(f"{'='*70}")

        env = os.environ.copy()
        env['CAR_HORIZON'] = str(h)

        # 06 → 07 → 08 순차 실행
        for script in ["06_label_generation.py", "07_k_selection.py",
                       "08_feature_importance.py"]:
            result = subprocess.run(
                [sys.executable, str(SRC / script)],
                env=env, capture_output=False
            )
            if result.returncode != 0:
                print(f"[06c] ⚠️ {script} 실패 (returncode={result.returncode})")
                break

        # model_comparison.csv 파싱
        comp_path = PROCESSED / "model_comparison.csv"
        if not comp_path.exists():
            print(f"[06c] model_comparison.csv 없음 — h={h} 건너뜀")
            continue

        df = pd.read_csv(comp_path)
        # 컬럼명 유연하게 처리
        model_col = "모델" if "모델" in df.columns else df.columns[0]
        f1_col    = "F1-macro" if "F1-macro" in df.columns else df.columns[1]
        auc_col   = "ROC-AUC"  if "ROC-AUC"  in df.columns else df.columns[3]

        gat_row     = df[df[model_col].str.contains("GAT ★", na=False)]
        noedge_row  = df[df[model_col].str.contains("GAT-NoEdge", na=False)]

        if gat_row.empty or noedge_row.empty:
            print(f"[06c] GAT 결과 없음 — h={h}")
            continue

        gat_f1    = float(gat_row[f1_col].values[0])
        gat_auc   = float(gat_row[auc_col].values[0])
        noedge_f1 = float(noedge_row[f1_col].values[0])

        results[h] = {
            'gat_f1':           round(gat_f1, 4),
            'gat_auc':          round(gat_auc, 4),
            'noedge_f1':        round(noedge_f1, 4),
            'edge_contribution': round(gat_f1 - noedge_f1, 4),
        }

        # 결과 백업 (덮어쓰기 방지)
        backup_path = PROCESSED / f"model_comparison_h{h}.csv"
        df.to_csv(backup_path, index=False, encoding="utf-8-sig")
        print(f"[06c] h={h} 완료 → {backup_path.name}")

    if not results:
        print("[06c] 유효한 결과 없음")
        return

    # 요약 출력
    print("\n" + "="*70)
    print("[06c] Horizon 비교 결과")
    print("="*70)
    print(f"{'horizon':>8}{'GAT F1':>10}{'GAT AUC':>10}{'NoEdge F1':>12}{'Δ F1':>10}")
    for h, r in results.items():
        marker = ' ★' if r['edge_contribution'] > 0.02 else ''
        print(f"{h:>8}{r['gat_f1']:>10.4f}{r['gat_auc']:>10.4f}"
              f"{r['noedge_f1']:>12.4f}{r['edge_contribution']:>+10.4f}{marker}")

    # 최적 horizon 선정 (GAT AUC + 엣지 기여 합산 기준)
    best_h = max(results.keys(),
                 key=lambda h: results[h]['gat_auc'] + results[h]['edge_contribution'])
    print(f"\n[06c] 최적 horizon: t+1~t+{best_h}")
    print(f"      GAT AUC: {results[best_h]['gat_auc']:.4f}")
    print(f"      엣지 기여: {results[best_h]['edge_contribution']:+.4f}")

    # 판정
    best = results[best_h]
    if best['gat_auc'] >= 0.60 and best['edge_contribution'] >= 0.02:
        verdict = "AUC≥0.60 + 엣지기여≥0.02 달성 — STEP 3 건너뛰고 발표 작성 가능"
        verdict_icon = "SKIP_STEP3"
    elif best['gat_auc'] >= 0.55 or best['edge_contribution'] >= 0.01:
        verdict = "부분 개선 — STEP 3 진행"
        verdict_icon = "PROCEED_STEP3"
    else:
        verdict = "모든 horizon에서 개선 없음 — 길 B 전환 권장"
        verdict_icon = "PATH_B"

    print(f"\n[06c] 판정: {verdict}")

    sweep_result = {
        'best_horizon': best_h,
        'all_results':  {str(k): v for k, v in results.items()},
        'verdict':      verdict,
        'verdict_icon': verdict_icon,
    }
    with open(PROCESSED / "horizon_sweep_result.json", "w", encoding="utf-8") as f:
        json.dump(sweep_result, f, indent=2, ensure_ascii=False)

    print(f"[06c] horizon_sweep_result.json 저장 완료")
    return sweep_result


if __name__ == "__main__":
    run()
    print("[06c] 완료 → data/processed/horizon_sweep_result.json 확인")
