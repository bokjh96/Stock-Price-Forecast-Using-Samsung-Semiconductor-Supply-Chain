# ============================================================
# Script : 06d_binary_label.py
# Input  : data/processed/labels.csv   (3-class CAR + sigma_t)
# Output : data/processed/labels_binary.csv
#          data/processed/binary_label_meta.json
# Note   : PATCH v5 STEP 2
#          Spillover 강도 이진 레이블 생성
#          label=1 (강): |CAR| > K × σ_t
#          label=0 (약): 그 외
#          K 자동 조정으로 30~70% 균형 유지
# ============================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED = Path(__file__).parent.parent / "data" / "processed"


def generate_binary_label(car_abs: pd.Series, sigma_t: pd.Series, K: float) -> pd.Series:
    tau = K * sigma_t
    return (car_abs > tau).astype(int)


def run():
    labels = pd.read_csv(PROCESSED / "labels.csv")

    # CAR_5 컬럼 호환성: 신버전 컬럼명 → car
    if "car" not in labels.columns and "CAR_5" in labels.columns:
        labels = labels.rename(columns={"CAR_5": "car"})
    if "car" not in labels.columns:
        raise ValueError("[06d] labels.csv에 'car'/'CAR_5' 컬럼이 없음")
    if "sigma_t" not in labels.columns:
        raise ValueError("[06d] labels.csv에 'sigma_t' 컬럼이 없음")

    car_abs = labels["car"].abs()
    sigma_t = labels["sigma_t"]

    print(f"[06d] 총 이벤트: {len(labels)}")
    print(f"[06d] |CAR| 분포: mean={car_abs.mean():.4f}, std={car_abs.std():.4f}")

    # ── K 자동 탐색 (30~70% 균형) ─────────────────────────────
    K_CANDIDATES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0]
    K_used = None
    best_ratio = None

    for K in K_CANDIDATES:
        lbl = generate_binary_label(car_abs, sigma_t, K)
        ratio = lbl.mean()
        if 0.30 <= ratio <= 0.70:
            K_used = K
            best_ratio = ratio
            print(f"[06d] K={K:.1f} → 강(1) 비율={ratio:.1%} ✅ 선택")
            break
        else:
            print(f"[06d] K={K:.1f} → 강(1) 비율={ratio:.1%} (범위 외)")

    if K_used is None:
        # 0.50에 가장 가까운 K 사용
        K_used = min(K_CANDIDATES, key=lambda k: abs(generate_binary_label(car_abs, sigma_t, k).mean() - 0.5))
        best_ratio = generate_binary_label(car_abs, sigma_t, K_used).mean()
        print(f"[06d] ⚠️ 30~70% 범위 없음 → K={K_used} (비율={best_ratio:.1%}) 사용")

    labels["spillover_label"] = generate_binary_label(car_abs, sigma_t, K_used)

    dist = labels["spillover_label"].value_counts().sort_index().to_dict()
    print(f"\n[06d] ── Spillover 이진 레이블 최종 분포 ──")
    print(f"[06d]   약(0): {dist.get(0, 0)}건  ({dist.get(0,0)/len(labels):.1%})")
    print(f"[06d]   강(1): {dist.get(1, 0)}건  ({dist.get(1,0)/len(labels):.1%})")
    print(f"[06d] K={K_used}, tau = K × σ_t (동적 임계치)")

    # ── 기존 labels.csv 보존, 새 파일로 저장 ─────────────────
    out_cols = ["date", "event_type", "car", "sigma_t", "spillover_label"]
    labels[out_cols].to_csv(PROCESSED / "labels_binary.csv", index=False, encoding="utf-8-sig")

    meta = {
        "K_used":           float(K_used),
        "positive_ratio":   float(labels["spillover_label"].mean()),
        "total_events":     int(len(labels)),
        "definition":       "spillover_strength_binary",
        "formula":          "|CAR_5| > K * sigma_t",
        "label_dist":       {str(k): int(v) for k, v in dist.items()},
    }
    with open(PROCESSED / "binary_label_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[06d] labels_binary.csv, binary_label_meta.json 저장 완료")
    return meta


if __name__ == "__main__":
    run()
    print("[06d] 완료 → data/processed/labels_binary.csv 확인")
