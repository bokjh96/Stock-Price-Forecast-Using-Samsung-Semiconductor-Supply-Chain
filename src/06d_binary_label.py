# ============================================================
# Script : 06d_binary_label.py
# Input  : data/processed/car_values.csv   (06 산출물: CAR_5/20/60, sigma_t)
# Output : data/processed/labels_binary_v2.csv
#          data/processed/binary_label_meta_v2.json
#
# [Bottom-up 구조]
#   레이블 의미: 삼성전자 CAR 반응 강도 (강(1) / 약(0))
#   이벤트 기원: Tier 2 협력사 충격 이벤트 (Bottom-up)
#   CAR 대상   : 삼성전자 (005930)
#
#   이진 레이블 생성:
#     label=1 (강 반응): |CAR_h| > K × σ_t
#     label=0 (약 반응): 그 외
#
# CAR_HORIZON 변경 근거:
#   CAR_5(5일)는 반도체 공급망 충격→주가 반영 시차(40~90일)와 불일치.
#   CAR_20(20일)으로 전환해 신호 시차 구조 검증.
# ============================================================

import json
from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).parent.parent / "data" / "processed"

# CAR 지평선: CAR_20 우선, 없으면 CAR_5 폴백
CAR_HORIZON      = "CAR_20"
# CAR_20은 절대값이 CAR_5보다 크므로 K 후보 범위 상향 (K~2.0 전후에서 균형)
K_CANDIDATES     = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0]
TARGET_RATIO_MIN = 0.38
TARGET_RATIO_MAX = 0.62


def run():
    # car_values.csv 로드 (CAR_5 + sigma_t 컬럼 필요)
    car_path = PROCESSED / "car_values.csv"
    if not car_path.exists():
        raise FileNotFoundError(
            f"car_values.csv 없음: {car_path}\n"
            "먼저 06_label_generation.py를 실행하세요."
        )

    labels = pd.read_csv(car_path, parse_dates=["date"])

    # CAR 지평선 선택: CAR_HORIZON 우선, 없으면 폴백
    available_horizons = [h for h in [CAR_HORIZON, "CAR_20", "CAR_5"] if h in labels.columns]
    if not available_horizons:
        raise ValueError(f"[06d] car_values.csv에 CAR 컬럼 없음 (찾은 컬럼: {list(labels.columns)})")
    if "sigma_t" not in labels.columns:
        raise ValueError("[06d] car_values.csv에 'sigma_t' 컬럼이 없음")

    car_col = available_horizons[0]
    if car_col != CAR_HORIZON:
        print(f"[06d] ⚠️ {CAR_HORIZON} 없음 → {car_col} 사용")

    car_abs = labels[car_col].abs()
    sigma_t = labels["sigma_t"]

    print(f"[06d] 총 이벤트: {len(labels)}")
    print(f"[06d] 이벤트 기원: Tier 2 협력사 충격 (Bottom-up)")
    print(f"[06d] 타겟 지평선: {car_col}  (공급망→주가 반영 시차 반영)")
    print(f"[06d] |{car_col}| 분포: mean={car_abs.mean():.4f}, std={car_abs.std():.4f}")

    best_K     = None
    best_score = float("inf")
    best_ratio = None

    for K_cand in K_CANDIDATES:
        label_cand = (car_abs > K_cand * sigma_t).astype(int)
        ratio      = label_cand.mean()
        score      = abs(ratio - 0.50)
        print(f"[06d] K={K_cand:.1f} → 강(1) 비율={ratio:.1%}  score={score:.4f}", end="")
        if TARGET_RATIO_MIN <= ratio <= TARGET_RATIO_MAX and score < best_score:
            best_K     = K_cand
            best_score = score
            best_ratio = ratio
            print("  [갱신]")
        else:
            print()

    if best_K is None:
        best_K     = min(K_CANDIDATES,
                         key=lambda k: abs((car_abs > k * sigma_t).mean() - 0.50))
        best_ratio = float((car_abs > best_K * sigma_t).mean())
        print(f"[06d] ⚠️ 38~62% 범위 없음 → K={best_K} (비율={best_ratio:.1%}) 사용")

    print(f"\n[06d] 최적 K={best_K}, 삼성전자 CAR 반응 강도 기준")

    # samsung_car_response_binary 컬럼명 (기존 호환을 위해 spillover_label도 병기)
    labels["samsung_car_response_binary"] = (car_abs > best_K * sigma_t).astype(int)
    labels["spillover_label"]             = labels["samsung_car_response_binary"]

    dist = labels["spillover_label"].value_counts().sort_index().to_dict()
    print(f"[06d] ── 삼성전자 CAR 반응 이진 레이블 최종 분포 ──")
    print(f"[06d]   약 반응(0): {dist.get(0, 0)}건  ({dist.get(0,0)/len(labels):.1%})")
    print(f"[06d]   강 반응(1): {dist.get(1, 0)}건  ({dist.get(1,0)/len(labels):.1%})")

    # car 컬럼 통일 (하위 호환: 사용된 CAR 지평선을 car로 별칭)
    labels["car"] = labels[car_col]

    out_cols = ["date", "event_type", "car", "sigma_t", "spillover_label",
                "samsung_car_response_binary"]
    labels[out_cols].to_csv(PROCESSED / "labels_binary_v2.csv",
                            index=False, encoding="utf-8-sig")

    meta = {
        "K":                float(best_K),
        "positive_ratio":   float(best_ratio),
        "n_strong":         int(dist.get(1, 0)),
        "n_weak":           int(dist.get(0, 0)),
        "version":          "v2",
        "label_meaning":    "삼성전자 CAR 반응 강도 (1=강반응, 0=약반응)",
        "event_origin":     "Tier 2 협력사 충격 이벤트 (Bottom-up)",
        "car_target":       "삼성전자 (005930)",
        "car_horizon":      car_col,
        "formula":          f"|{car_col}| > K × σ_t",
    }
    with open(PROCESSED / "binary_label_meta_v2.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("[06d] labels_binary_v2.csv, binary_label_meta_v2.json 저장 완료")
    return meta


if __name__ == "__main__":
    run()
    print("[06d] 완료 → data/processed/labels_binary_v2.csv 확인")
