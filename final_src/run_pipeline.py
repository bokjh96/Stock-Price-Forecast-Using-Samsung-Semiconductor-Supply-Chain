"""
run_pipeline.py — BTS 프로젝트 전체 파이프라인 실행기

실행 방법:
  python final_src/run_pipeline.py           # 전체 실행
  python final_src/run_pipeline.py --from 5  # Step 5부터 재실행
  python final_src/run_pipeline.py --step 8  # Step 8만 실행

파이프라인 순서:
  Step 1  collect_data        → data/raw/ (주가·매크로·수급 CSV)
  Step 2  prepare_proxies     → data/raw/ (DRAM/NAND/B2B/AI 프록시)
  Step 3  data_loader         → master_df.pkl, returns_df.pkl
  Step 4  preprocessing       → clean_df.pkl
  Step 5  derived_index       → derived_indices.csv
  Step 6  dual_anchor_labels  → labels_binary_h60_dual.csv
  Step 7  feature_engineering → features_linear_flat.pkl
  Step 8  linear_modeling     → linear_model_result.json
  Step 9  walk_forward_cv     → walk_forward_cv_linear_summary.json  ← 최종 결과
"""

import sys
import argparse
import importlib
from pathlib import Path

# 프로젝트 루트와 final_src 모두 경로 등록
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

# 동적 임포트 (final_src/ 가 pyproject.toml의 import root가 아니므로 importlib 사용)
s01 = importlib.import_module("step01_collect_data")
s02 = importlib.import_module("step02_prepare_proxies")
s03 = importlib.import_module("step03_data_loader")
s04 = importlib.import_module("step04_preprocessing")
s05 = importlib.import_module("step05_derived_index")
s06 = importlib.import_module("step06_dual_anchor_labels")
s07 = importlib.import_module("step07_feature_engineering")
s08 = importlib.import_module("step08_linear_modeling")
s09 = importlib.import_module("step09_walk_forward_cv")


def _run_step01():
    s01.collect_kr_prices()
    s01.collect_macro()
    s01.collect_supply_demand()
    s01.print_manual_guide()


PIPELINE = [
    (1, "데이터 수집",           _run_step01),
    (2, "프록시 데이터 준비",    s02.main),
    (3, "데이터 로더",           s03.load_all),
    (4, "전처리",                s04.run),
    (5, "파생 지수 생성",        s05.run),
    (6, "이중 앵커 레이블 생성", s06.run),
    (7, "피처 엔지니어링",       s07.run),
    (8, "로지스틱 회귀 모델링",  s08.run),
    (9, "Walk-forward CV",       s09.run),
]


def main():
    parser = argparse.ArgumentParser(description="BTS 파이프라인 실행기")
    parser.add_argument("--from", dest="from_step", type=int, default=1,
                        help="시작 스텝 번호 (기본: 1)")
    parser.add_argument("--step", dest="only_step", type=int, default=None,
                        help="단일 스텝만 실행")
    args = parser.parse_args()

    if args.only_step is not None:
        steps = [(n, name, fn) for n, name, fn in PIPELINE if n == args.only_step]
        if not steps:
            print(f"[ERROR] Step {args.only_step}이 존재하지 않습니다 (1~9)")
            sys.exit(1)
    else:
        steps = [(n, name, fn) for n, name, fn in PIPELINE if n >= args.from_step]

    print("=" * 60)
    print("BTS 프로젝트 파이프라인 시작")
    print(f"실행 스텝: {[n for n, _, _ in steps]}")
    print("=" * 60)

    for step_num, step_name, fn in steps:
        print(f"\n{'='*60}")
        print(f"  Step {step_num}: {step_name}")
        print(f"{'='*60}")
        try:
            fn()
        except Exception as e:
            print(f"\n[ERROR] Step {step_num} 실패: {e}")
            print(f"파이프라인 중단. 오류 해결 후 --from {step_num} 옵션으로 재시작하세요.")
            sys.exit(1)

    print(f"\n{'='*60}")
    print("파이프라인 완료!")
    print("최종 결과: results/walk_forward_cv_linear_summary.json")
    print("=" * 60)


if __name__ == "__main__":
    main()