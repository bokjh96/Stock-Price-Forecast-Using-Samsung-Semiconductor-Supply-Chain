# ============================================================
# Script : 06e_horizon_extended_sweep.py
# Input  : (06, 06b, 07 를 h=5, 20, 60으로 재실행)
# Output : data/processed/model_comparison_h5.csv   (기존 덮어쓰지 않음)
#          data/processed/model_comparison_h20.csv
#          data/processed/model_comparison_h60.csv  (신규)
#          data/processed/horizon_extended_result.json
# Note   : PATCH v5 STEP 4
#          h=60 추가로 장기 공급망 신호 검증
#          MIN_EVENT_GAP 환경변수로 이벤트 이격 필터 제어
# ============================================================

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).parent.parent / "data" / "processed"
SRC       = Path(__file__).parent

HORIZONS = [5, 20, 60]


def _run_pipeline(h: int, gap: int = 0) -> bool:
    env = os.environ.copy()
    env["CAR_HORIZON"]    = str(h)
    env["MIN_EVENT_GAP"]  = str(gap)

    for script in ["06_label_generation.py", "07_k_selection.py",
                   "08_feature_importance.py"]:
        res = subprocess.run(
            [sys.executable, str(SRC / script)],
            env=env, capture_output=False
        )
        if res.returncode != 0:
            print(f"[06e] ⚠️ {script} 실패 (h={h})")
            return False
    return True


def _read_results(h: int) -> dict | None:
    comp = PROCESSED / "model_comparison.csv"
    if not comp.exists():
        return None
    df        = pd.read_csv(comp)
    model_col = "모델"  if "모델"  in df.columns else df.columns[0]
    f1_col    = "F1-macro" if "F1-macro" in df.columns else df.columns[1]
    auc_col   = "ROC-AUC"  if "ROC-AUC"  in df.columns else df.columns[3]

    gat_row    = df[df[model_col].str.contains("GAT ★", na=False)]
    noedge_row = df[df[model_col].str.contains("GAT-NoEdge", na=False)]
    if gat_row.empty or noedge_row.empty:
        return None

    gat_f1    = float(gat_row[f1_col].values[0])
    gat_auc   = float(gat_row[auc_col].values[0])
    noedge_f1 = float(noedge_row[f1_col].values[0])

    return {
        "gat_f1":            round(gat_f1,    4),
        "gat_auc":           round(gat_auc,   4),
        "noedge_f1":         round(noedge_f1, 4),
        "edge_contribution": round(gat_f1 - noedge_f1, 4),
    }


def run():
    results = {}

    for h in HORIZONS:
        print(f"\n{'='*70}")
        print(f"[06e] HORIZON = {h} 실행 중...")
        print(f"{'='*70}")

        gap = (h + 20) if h >= 30 else 0   # h=60: 이격 필터 적용

        ok = _run_pipeline(h, gap)
        if not ok:
            continue

        r = _read_results(h)
        if r is None:
            print(f"[06e] h={h} 결과 파싱 실패")
            continue

        results[h] = r

        # 결과 백업 (기존 h5/h20는 존재하면 덮어쓰지 않음)
        backup = PROCESSED / f"model_comparison_h{h}.csv"
        if not backup.exists() or h == 60:
            df_comp = pd.read_csv(PROCESSED / "model_comparison.csv")
            df_comp.to_csv(backup, index=False, encoding="utf-8-sig")
        print(f"[06e] h={h} 완료: GAT AUC={r['gat_auc']:.4f}, ΔF1={r['edge_contribution']:+.4f}")

    if not results:
        print("[06e] 유효 결과 없음")
        return

    # ── 요약 ─────────────────────────────────────────────────
    print("\n" + "="*70)
    print("[06e] Horizon 확장 비교 결과")
    print("="*70)
    print(f"{'horizon':>8}{'GAT F1':>10}{'GAT AUC':>10}{'NoEdge F1':>12}{'Δ F1':>10}")
    for h in sorted(results):
        r = results[h]
        print(f"{h:>8}{r['gat_f1']:>10.4f}{r['gat_auc']:>10.4f}"
              f"{r['noedge_f1']:>12.4f}{r['edge_contribution']:>+10.4f}")

    best_h    = max(results, key=lambda h: results[h]["edge_contribution"])
    delta_60  = results.get(60, {}).get("edge_contribution", -999)
    delta_5   = results.get(5,  {}).get("edge_contribution", -999)

    if delta_60 > delta_5 and delta_60 > 0.02:
        verdict = "✅ 장기 공급망 신호 존재 → Path A 전환 가능"
    elif delta_60 > 0.01:
        verdict = "⚠️ h=60에서 약한 신호 → 추가 분석 필요"
    else:
        verdict = "❌ 장기 horizon에서도 신호 없음 → Path B 권장"

    print(f"\n[06e] 최적 horizon: h={best_h} (Δ F1={results[best_h]['edge_contribution']:+.4f})")
    print(f"[06e] 판정: {verdict}")

    out = {
        "results":                  {str(k): v for k, v in results.items()},
        "best_horizon_for_edge":    best_h,
        "h60_edge_contribution":    delta_60,
        "h5_edge_contribution":     delta_5,
        "verdict":                  verdict,
    }

    with open(PROCESSED / "horizon_extended_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("[06e] horizon_extended_result.json 저장 완료")
    return out


if __name__ == "__main__":
    run()
    print("[06e] 완료 → data/processed/horizon_extended_result.json 확인")
