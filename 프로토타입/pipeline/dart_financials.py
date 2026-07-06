# dart_financials.py
# DART 재무 데이터 수집 — 삼성전자 공급망 30개 기업
# 수집 항목: 자산총계, 부채총계, 유형자산, 매출액
# 수집 기간: 2018 ~ 2024년 (연간 사업보고서)
# 국내 기업(KR)만 수집 / 해외 기업은 yfinance로 별도 수집

import OpenDartReader
import pandas as pd
import numpy as np
import pickle
import time
import os

from config import COMPANIES, PATHS

# ─────────────────────────────────────────────────────────────
# 0. 설정
# ─────────────────────────────────────────────────────────────

DART_API_KEY = os.getenv("DART_API_KEY", "YOUR_API_KEY_HERE")   # ← 환경변수 DART_API_KEY 로 본인 키 설정

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SAVE_PATH = os.path.join(OUTPUT_DIR, PATHS["financials"])

# 수집 대상: 국내 기업만
KR_COMPANIES = [c for c in COMPANIES if c["country"] == "KR"]

# 수집 연도
YEARS = list(range(2018, 2025))  # 2018 ~ 2024

# 솔브레인 분할 이력: 2021년 이전은 구코드로 조회
SPLIT_MAP = {
    "357780": {"old_code": "036490", "split_year": 2021},
    "319660": {"old_code": "031980", "split_year": 2021},
}

# ─────────────────────────────────────────────────────────────
# 1. 유틸 함수
# ─────────────────────────────────────────────────────────────

def init_dart():
    return OpenDartReader(DART_API_KEY)


def get_fs(dart, ticker, year):
    """
    재무제표 조회
    연결재무제표(CFS) 우선 → 없으면 별도재무제표(OFS)
    reprt_code 11011 = 사업보고서(연간)
    """
    try:
        fs = dart.finstate_all(ticker, year, reprt_code='11011', fs_div='CFS')
        if fs is not None and not fs.empty:
            return fs, "CFS"
    except Exception:
        pass

    try:
        fs = dart.finstate_all(ticker, year, reprt_code='11011', fs_div='OFS')
        if fs is not None and not fs.empty:
            return fs, "OFS"
    except Exception:
        pass

    return None, None


def to_float(val_str):
    """DART 금액 문자열 → float 변환"""
    if pd.isna(val_str):
        return np.nan
    s = str(val_str).strip().replace(',', '').replace(' ', '')
    if s in ('', '-', 'N/A', 'nan'):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def search_account(fs, keywords, exact=False):
    """
    계정명 키워드로 값 검색
    exact=True: 완전일치 / False: 포함검색
    여러 키워드를 순서대로 시도하다가 처음 매칭된 값 반환
    """
    for kw in keywords:
        if exact:
            rows = fs[fs['account_nm'] == kw]
        else:
            rows = fs[fs['account_nm'].str.contains(kw, na=False, regex=False)]

        if rows.empty:
            continue

        # thstrm_amount = 당기, frmtrm_amount = 전기
        # 당기 우선
        for col in ['thstrm_amount', 'frmtrm_amount']:
            if col in rows.columns:
                val = to_float(rows.iloc[0][col])
                if not np.isnan(val):
                    return val

    return np.nan


def extract_financials(fs):
    """
    재무제표 DataFrame에서 4개 항목 추출
    유형자산은 계정명이 기업마다 달라서 후보를 넓게 설정
    """

    # ── 자산총계 ──────────────────────────────────────────
    total_assets = search_account(fs, [
        '자산총계',
        '자   산   총   계',
        '자 산 총 계',
        'Total assets',
        'TOTAL ASSETS',
    ])

    # ── 부채총계 ──────────────────────────────────────────
    total_liab = search_account(fs, [
        '부채총계',
        '부   채   총   계',
        '부 채 총 계',
        'Total liabilities',
        'TOTAL LIABILITIES',
    ])

    # ── 유형자산 (핵심: 후보 최대한 확장) ─────────────────
    # 전략 1: 완전일치로 시도
    tangible = search_account(fs, [
        '유형자산',
        '유형자산합계',
        '유형자산(순액)',
        '유형자산, 순액',
        '유형자산,순액',
        'Property and equipment, net',
        'Property, plant and equipment, net',
        'Property, plant and equipment',
        'PP&E',
    ], exact=False)

    # 전략 2: 전략1이 실패하면 '유형' 포함 행 전체에서 가장 큰 값 사용
    if np.isnan(tangible):
        rows = fs[fs['account_nm'].str.contains('유형', na=False, regex=False)]
        if not rows.empty:
            vals = []
            for col in ['thstrm_amount', 'frmtrm_amount']:
                if col in rows.columns:
                    for v in rows[col]:
                        f = to_float(v)
                        if not np.isnan(f) and f > 0:
                            vals.append(f)
            if vals:
                tangible = max(vals)  # 유형자산 합계가 가장 큰 값

    # ── 매출액 ────────────────────────────────────────────
    revenue = search_account(fs, [
        '매출액',
        '수익(매출액)',
        '영업수익',
        '매출',
        '수   익',
        '매   출   액',
        'Revenue',
        'Net revenue',
        'Net sales',
        'Sales',
        '영업수익(매출액)',
    ])

    return {
        'total_assets':    total_assets,
        'total_liab':      total_liab,
        'tangible_assets': tangible,
        'revenue':         revenue,
    }


def fmt(v):
    """억 단위 출력"""
    if np.isnan(v):
        return "없음"
    return f"{v/1e8:,.0f}억"


# ─────────────────────────────────────────────────────────────
# 2. 메인 수집 함수
# ─────────────────────────────────────────────────────────────

def collect_financials():

    dart = init_dart()
    financials = {}
    total = len(KR_COMPANIES)

    for i, company in enumerate(KR_COMPANIES):
        ticker = company["ticker"]
        name   = company["name"]

        print(f"\n{'='*55}")
        print(f"[{i+1:02d}/{total}] {name} ({ticker})")
        print(f"{'='*55}")

        financials[ticker] = {}

        for year in YEARS:

            # 분할 이력 처리
            # 예: 솔브레인(357780)은 2021년 이전 → 구코드(036490)로 조회
            query_ticker = ticker
            if ticker in SPLIT_MAP:
                info = SPLIT_MAP[ticker]
                if year < info["split_year"]:
                    query_ticker = info["old_code"]

            try:
                fs, fs_type = get_fs(dart, query_ticker, year)

                if fs is None:
                    print(f"  {year}년: 데이터 없음")
                    time.sleep(0.3)
                    continue

                data = extract_financials(fs)
                financials[ticker][year] = data

                print(f"  {year}년 [{fs_type}]: "
                      f"자산={fmt(data['total_assets'])}, "
                      f"부채={fmt(data['total_liab'])}, "
                      f"유형={fmt(data['tangible_assets'])}, "
                      f"매출={fmt(data['revenue'])}")

            except Exception as e:
                print(f"  {year}년: 오류 → {e}")

            time.sleep(0.5)

        time.sleep(0.8)

    return financials


# ─────────────────────────────────────────────────────────────
# 3. 수집 현황 출력
# ─────────────────────────────────────────────────────────────

def print_status(financials):

    print("\n" + "="*70)
    print("  최종 수집 현황")
    print("="*70)
    print(f"{'기업명':14s} | " +
          " ".join(f"'{str(y)[2:]}'" for y in YEARS) +
          " | 비고")
    print("-"*70)

    issues = []

    for company in KR_COMPANIES:
        ticker = company["ticker"]
        name   = company["name"]
        row    = []
        bad    = False

        for year in YEARS:
            data = financials.get(ticker, {}).get(year)
            if data is None:
                row.append("✗")
                bad = True
            else:
                ta = data.get('total_assets',    np.nan)
                tv = data.get('tangible_assets', np.nan)
                rv = data.get('revenue',         np.nan)

                if np.isnan(ta):
                    row.append("△")   # 자산총계 없음
                    bad = True
                elif np.isnan(tv) and np.isnan(rv):
                    row.append("▲")   # 유형+매출 둘 다 없음
                    bad = True
                elif np.isnan(tv):
                    row.append("◑")   # 유형자산만 없음
                elif np.isnan(rv):
                    row.append("◐")   # 매출액만 없음
                else:
                    row.append("○")   # 완전

        note = "⚠ 확인필요" if bad else "정상"
        if bad:
            issues.append(name)

        print(f"{name:14s} | {' '.join(f'{v:2s}' for v in row)} | {note}")

    print("-"*70)
    print("○=완전  ◑=유형없음  ◐=매출없음  △=자산없음  ✗=연도없음")

    if issues:
        print(f"\n확인 필요 ({len(issues)}개): {', '.join(issues)}")
    else:
        print("\n✅ 모든 기업 정상 수집 완료!")

    return issues


# ─────────────────────────────────────────────────────────────
# 4. 피처 계산 미리보기 (수집 완료 후 N-09, N-10 확인용)
# ─────────────────────────────────────────────────────────────

def preview_features(financials):
    """
    N-09 레버리지 (부채/자산)
    N-10 설비비중 (유형자산/자산)
    최신 연도 기준으로 미리보기
    """
    print("\n" + "="*60)
    print("  피처 미리보기 (최신 연도 기준)")
    print("="*60)
    print(f"{'기업명':14s} | {'N-09 레버리지':>12} | {'N-10 설비비중':>12} | 연도")
    print("-"*60)

    for company in KR_COMPANIES:
        ticker = company["ticker"]
        name   = company["name"]

        # 가장 최신 연도 데이터 사용
        best_year = None
        for year in sorted(YEARS, reverse=True):
            data = financials.get(ticker, {}).get(year)
            if data and not np.isnan(data.get('total_assets', np.nan)):
                best_year = year
                break

        if best_year is None:
            print(f"{name:14s} | {'데이터없음':>12} | {'':>12} |")
            continue

        data = financials[ticker][best_year]
        ta   = data.get('total_assets',    np.nan)
        tl   = data.get('total_liab',      np.nan)
        tv   = data.get('tangible_assets', np.nan)

        lev  = tl / ta  if not (np.isnan(ta) or np.isnan(tl) or ta == 0) else np.nan
        cap  = tv / ta  if not (np.isnan(ta) or np.isnan(tv) or ta == 0) else np.nan

        lev_s = f"{lev:.3f}" if not np.isnan(lev) else "없음"
        cap_s = f"{cap:.3f}" if not np.isnan(cap) else "없음"

        print(f"{name:14s} | {lev_s:>12} | {cap_s:>12} | {best_year}")

    print("="*60)


# ─────────────────────────────────────────────────────────────
# 5. 실행
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("="*55)
    print("  DART 재무 데이터 수집 시작")
    print(f"  대상: 국내 {len(KR_COMPANIES)}개 기업")
    print(f"  기간: 2018 ~ 2024년")
    print(f"  예상 소요시간: 약 25 ~ 35분")
    print("="*55)

    # ── 이미 수집한 파일이 있으면 보완만 실행 ──────────────
    if os.path.exists(SAVE_PATH):
        print(f"\n기존 파일 발견: {SAVE_PATH}")
        print("새로 수집하려면 기존 파일을 삭제 후 실행하세요.")
        ans = input("기존 파일 덮어쓰고 새로 수집? (y/n): ").strip().lower()
        if ans != 'y':
            print("기존 파일 로드 후 현황만 출력합니다.")
            with open(SAVE_PATH, 'rb') as f:
                financials = pickle.load(f)
            print_status(financials)
            preview_features(financials)
            exit()

    # ── 수집 실행 ──────────────────────────────────────────
    financials = collect_financials()

    # ── 저장 ───────────────────────────────────────────────
    with open(SAVE_PATH, 'wb') as f:
        pickle.dump(financials, f)
    print(f"\n✅ 저장 완료: {SAVE_PATH}")

    # ── 현황 출력 ──────────────────────────────────────────
    issues = print_status(financials)

    # ── 피처 미리보기 ───────────────────────────────────────
    preview_features(financials)

    # ── 최종 안내 ──────────────────────────────────────────
    print("\n" + "="*55)
    if not issues:
        print("✅ 작업2 완료 — financials.pkl을 재현님께 전달하세요")
    else:
        print(f"⚠ {len(issues)}개 기업 확인 필요")
        print("  상장 전 기업(HPSP 등)은 정상입니다")
        print("  나머지는 수동 보완 필요 시 말씀해주세요")
    print("="*55)
