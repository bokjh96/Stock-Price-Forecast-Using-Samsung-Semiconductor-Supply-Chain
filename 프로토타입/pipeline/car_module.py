"""
══════════════════════════════════════════════════════════════
  car_module.py — 작업 A: D-Day 이벤트 3개 + CAR 계산
  
  30개 기업 (국내 19 + 해외 11) 대상 이벤트 스터디
  해외 기업 주가를 KST(한국 시간)로 변환하여 동일 시간대 정렬
  
  실행: pip install pykrx yfinance pandas numpy openpyxl
        python car_module.py
  
  출력: price_data_all.pkl      (30개 기업 주가, KST 기준)
        car_results.csv          (기업×이벤트 CAR 피벗)
        car_detailed.csv         (일별 AR 상세)
══════════════════════════════════════════════════════════════
"""

import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from contextlib import contextmanager

warnings.filterwarnings("ignore")

# ============================================================
# 0. 설정
# ============================================================
START_DATE = "2017-01-01"   # 충분한 추정기간 확보 위해 2017부터
END_DATE   = "2024-12-31"

EVENTS = [
    {"name": "일본 수출규제",   "date": "2019-07-04"},
    {"name": "우크라이나 전쟁", "date": "2022-02-24"},
    {"name": "엔캐리 급락",     "date": "2024-08-05"},
]

# CAR 파라미터
EST_START  = 200   # 추정기간 시작 (t-200)
EST_END    = 15    # 추정기간 끝 (t-15)
EVENT_PRE  = 5     # 이벤트 윈도우 (t-5)
EVENT_POST = 5     # 이벤트 윈도우 (t+5)
MIN_EST    = 100   # 추정기간 최소 관측치

# 30개 기업 목록
COMPANIES = [
    # 국내 (KR)
    {"ticker": "005930", "name": "삼성전자",        "country": "KR", "tier": 0},
    {"ticker": "357780", "name": "솔브레인",        "country": "KR", "tier": 1},
    {"ticker": "005290", "name": "동진쎄미켐",      "country": "KR", "tier": 1},
    {"ticker": "093370", "name": "후성",            "country": "KR", "tier": 1},
    {"ticker": "281820", "name": "케이씨텍",        "country": "KR", "tier": 1},
    {"ticker": "101490", "name": "에스앤에스텍",    "country": "KR", "tier": 1},
    {"ticker": "042700", "name": "한미반도체",      "country": "KR", "tier": 1},
    {"ticker": "240810", "name": "원익IPS",         "country": "KR", "tier": 1},
    {"ticker": "319660", "name": "피에스케이",      "country": "KR", "tier": 1},
    {"ticker": "403870", "name": "HPSP",            "country": "KR", "tier": 1},
    {"ticker": "083310", "name": "엘오티베큠",      "country": "KR", "tier": 1},
    {"ticker": "183300", "name": "코미코",          "country": "KR", "tier": 1},
    {"ticker": "353200", "name": "대덕전자",        "country": "KR", "tier": 1},
    {"ticker": "036540", "name": "SFA반도체",       "country": "KR", "tier": 1},
    {"ticker": "064760", "name": "티씨케이",        "country": "KR", "tier": 2},
    {"ticker": "166090", "name": "하나머티리얼즈",  "country": "KR", "tier": 2},
    {"ticker": "101160", "name": "월덱스",          "country": "KR", "tier": 2},
    {"ticker": "007660", "name": "이수페타시스",    "country": "KR", "tier": 2},
    {"ticker": "222800", "name": "심텍",            "country": "KR", "tier": 2},
    # 해외
    {"ticker": "ASML",   "name": "ASML",               "country": "NL", "tier": 1},
    {"ticker": "AMAT",   "name": "Applied Materials",   "country": "US", "tier": 1},
    {"ticker": "LRCX",   "name": "Lam Research",        "country": "US", "tier": 1},
    {"ticker": "KLAC",   "name": "KLA",                 "country": "US", "tier": 1},
    {"ticker": "8035.T", "name": "Tokyo Electron",      "country": "JP", "tier": 1},
    {"ticker": "4063.T", "name": "Shin-Etsu Chemical",  "country": "JP", "tier": 1},
    {"ticker": "3436.T", "name": "Sumco",               "country": "JP", "tier": 1},
    {"ticker": "4185.T", "name": "JSR",                 "country": "JP", "tier": 1},
    {"ticker": "4186.T", "name": "TOK",                 "country": "JP", "tier": 1},
    {"ticker": "APD",    "name": "Air Products",        "country": "US", "tier": 1},
    {"ticker": "4062.T", "name": "Ibiden",              "country": "JP", "tier": 1},
]

# 시장 벤치마크
MARKET_BENCHMARKS = {
    "KR": "^KS11",    # KOSPI
    "US": "^GSPC",    # S&P 500
    "NL": "^GSPC",    # ASML은 NASDAQ 상장 → S&P 기준
    "JP": "^N225",    # Nikkei 225
}


# ============================================================
# 1. 주가 데이터 수집
# ============================================================
@contextmanager
def suppress_stdout_stderr():
    with open(os.devnull, 'w') as devnull:
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = devnull, devnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr


def fetch_kr_price(ticker, start, end):
    """pykrx로 국내 주가 수집"""
    from pykrx import stock
    
    start_str = pd.to_datetime(start).strftime("%Y%m%d")
    end_str = pd.to_datetime(end).strftime("%Y%m%d")
    
    for attempt in range(5):
        try:
            with suppress_stdout_stderr():
                df = stock.get_market_ohlcv_by_date(start_str, end_str, ticker)
            
            if df is not None and not df.empty:
                df.index = pd.to_datetime(df.index)
                df.columns = [str(c).strip() for c in df.columns]
                
                # 컬럼 표준화
                col_map = {}
                for c in df.columns:
                    if '시가' in c: col_map[c] = 'Open'
                    elif '고가' in c: col_map[c] = 'High'
                    elif '저가' in c: col_map[c] = 'Low'
                    elif '종가' in c: col_map[c] = 'Close'
                    elif '거래량' in c: col_map[c] = 'Volume'
                df = df.rename(columns=col_map)
                
                if 'Close' in df.columns:
                    return df[['Open','High','Low','Close','Volume']].copy()
            
            raise ValueError("빈 응답")
        except Exception as e:
            time.sleep(1.5 + attempt * 1.5)
    
    return None


def fetch_foreign_price(ticker, start, end):
    """yfinance로 해외 주가 수집 + KST 변환"""
    import yfinance as yf
    
    for attempt in range(3):
        try:
            data = yf.download(ticker, start=start, end=end, progress=False)
            if data is not None and not data.empty:
                # MultiIndex columns 처리 (yfinance 최신 버전)
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                
                df = data[['Open','High','Low','Close','Volume']].copy()
                df.index = pd.to_datetime(df.index)
                
                # ── KST 변환 ──
                # 미국 장 마감: EST 16:00 = KST 다음날 06:00
                # 일본 장 마감: JST 15:00 = KST 같은날 15:00
                # 따라서 미국 주가는 날짜를 +1일 (다음 한국 거래일과 매칭)
                # 일본 주가는 날짜 그대로 (같은 한국 거래일)
                
                if ticker in ["ASML", "AMAT", "LRCX", "KLAC", "APD"]:
                    # 미국/네덜란드 (미국 시장) → +1일
                    df.index = df.index + pd.Timedelta(days=1)
                # 일본은 그대로 (JST ≈ KST -0h, 같은 날)
                
                df.index = df.index.normalize()
                df = df[~df.index.duplicated(keep='first')]
                return df
            
            raise ValueError("빈 응답")
        except Exception as e:
            time.sleep(2.0 + attempt * 2.0)
    
    return None


def fetch_market_index(symbol, start, end, shift_kst=False):
    """시장 지수 수집 (yfinance)"""
    import yfinance as yf
    
    for attempt in range(3):
        try:
            data = yf.download(symbol, start=start, end=end, progress=False)
            if data is not None and not data.empty:
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = data.columns.get_level_values(0)
                
                close = data['Close'].copy()
                close.index = pd.to_datetime(close.index)
                
                if shift_kst:
                    close.index = close.index + pd.Timedelta(days=1)
                
                close.index = close.index.normalize()
                close = close[~close.index.duplicated(keep='first')]
                return close
            raise ValueError("빈 응답")
        except Exception as e:
            time.sleep(2.0)
    
    return None


def collect_all_prices():
    """전체 30개 기업 + 시장 지수 수집"""
    
    output_file = "price_data_all.pkl"
    
    if os.path.exists(output_file):
        with open(output_file, 'rb') as f:
            existing = pickle.load(f)
        print(f"  기존 데이터 로드: {len(existing.get('stocks', {}))}개 기업")
    else:
        existing = {"stocks": {}, "markets": {}}
    
    stocks = existing.get("stocks", {})
    markets = existing.get("markets", {})
    
    # ── 개별 주가 수집 ──
    total = len(COMPANIES)
    for i, comp in enumerate(COMPANIES):
        key = comp['ticker']
        if key in stocks and stocks[key] is not None:
            print(f"  [{i+1}/{total}] {key} ({comp['name']}) — 이미 있음, 스킵")
            continue
        
        print(f"  [{i+1}/{total}] {key} ({comp['name']}) 수집 중...")
        
        if comp['country'] == 'KR':
            df = fetch_kr_price(comp['ticker'], START_DATE, END_DATE)
        else:
            df = fetch_foreign_price(comp['ticker'], START_DATE, END_DATE)
        
        if df is not None:
            stocks[key] = df
            print(f"    ✅ {len(df)}일 수집 완료 ({df.index.min().strftime('%Y-%m-%d')} ~ {df.index.max().strftime('%Y-%m-%d')})")
        else:
            print(f"    ❌ 수집 실패")
            stocks[key] = None
        
        time.sleep(0.5)
    
    # ── 시장 지수 수집 ──
    market_configs = [
        ("KOSPI",   "^KS11",  False),
        ("SP500",   "^GSPC",  True),   # 미국 → KST +1일
        ("NIKKEI",  "^N225",  False),  # 일본 → 그대로
    ]
    
    for mname, msymbol, shift in market_configs:
        if mname in markets and markets[mname] is not None:
            print(f"  시장지수 {mname} — 이미 있음")
            continue
        
        print(f"  시장지수 {mname} ({msymbol}) 수집 중...")
        close = fetch_market_index(msymbol, START_DATE, END_DATE, shift_kst=shift)
        if close is not None:
            markets[mname] = close
            print(f"    ✅ {len(close)}일")
        else:
            print(f"    ❌ 실패")
        time.sleep(1.0)
    
    # 저장
    result = {"stocks": stocks, "markets": markets}
    with open(output_file, 'wb') as f:
        pickle.dump(result, f)
    
    print(f"\n  💾 {output_file} 저장 완료")
    return result


# ============================================================
# 2. OLS 정상수익률 + AR + CAR 계산
# ============================================================
def ols_fit_predict(y_train, x_train, x_pred):
    """numpy OLS: y = α + β·x"""
    X = np.column_stack([np.ones(len(x_train)), x_train.astype(float)])
    Y = y_train.astype(float)
    beta, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    X_pred = np.column_stack([np.ones(len(x_pred)), x_pred.astype(float)])
    return X_pred @ beta


def get_market_for_company(comp, markets):
    """기업 국적에 맞는 시장 지수 반환"""
    country = comp['country']
    if country == 'KR':
        return markets.get('KOSPI')
    elif country == 'JP':
        return markets.get('NIKKEI')
    else:  # US, NL
        return markets.get('SP500')


def calc_car_for_event(stock_ret, market_ret, event_date):
    """
    단일 기업 × 단일 이벤트의 AR, CAR 계산
    
    추정기간: t-200 ~ t-15 (OLS 시장모형)
    이벤트 윈도우: t-5 ~ t+5
    
    Returns: dict with CAR, AR series, model stats
    """
    e_date = pd.to_datetime(event_date).normalize()
    
    # 이벤트 날짜가 데이터 범위 밖
    if e_date < stock_ret.index.min() or e_date > stock_ret.index.max():
        return None
    
    # 가장 가까운 거래일 찾기
    abs_diff = abs(stock_ret.index - e_date)
    t0_pos = abs_diff.argmin()
    
    if abs_diff[t0_pos] > pd.Timedelta(days=10):
        return None
    
    t0_date = stock_ret.index[t0_pos]
    
    # ── 추정기간: t-200 ~ t-15 ──
    est_start = max(0, t0_pos - EST_START)
    est_end = max(0, t0_pos - EST_END)
    y_est = stock_ret.iloc[est_start:est_end]
    
    # ── 이벤트 윈도우: t-5 ~ t+5 ──
    ev_start = max(0, t0_pos - EVENT_PRE)
    ev_end = min(len(stock_ret), t0_pos + EVENT_POST + 1)
    y_event = stock_ret.iloc[ev_start:ev_end]
    
    if len(y_est) < MIN_EST or len(y_event) == 0:
        return None
    
    # ── 시장 수익률과 날짜 매칭 ──
    common_est = y_est.index.intersection(market_ret.index)
    common_ev = y_event.index.intersection(market_ret.index)
    
    ar_series = None
    model_info = {}
    
    if len(common_est) >= MIN_EST and len(common_ev) >= 3:
        # ── OLS 시장모형 ──
        y_train = y_est.loc[common_est].values
        x_train = market_ret.loc[common_est].values
        x_pred = market_ret.loc[common_ev].values
        
        try:
            # OLS 회귀: Ri = α + β·Rm + ε
            X = np.column_stack([np.ones(len(x_train)), x_train])
            beta, _, _, _ = np.linalg.lstsq(X, y_train, rcond=None)
            alpha, beta_val = beta[0], beta[1]
            
            # 추정기간 R² 계산
            y_pred_est = alpha + beta_val * x_train
            ss_res = np.sum((y_train - y_pred_est) ** 2)
            ss_tot = np.sum((y_train - y_train.mean()) ** 2)
            r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            
            # 이벤트 기간 기대수익률
            expected = alpha + beta_val * x_pred
            y_event_aligned = y_event.loc[common_ev].values
            ar_values = y_event_aligned - expected
            
            ar_series = pd.Series(ar_values, index=common_ev)
            model_info = {
                "model": "OLS_시장모형",
                "alpha": float(alpha),
                "beta": float(beta_val),
                "R2": float(r_squared),
                "est_obs": len(common_est),
            }
        except Exception:
            pass
    
    if ar_series is None:
        # ── 폴백: 평균조정모형 ──
        expected_mean = y_est.mean()
        ar_series = y_event - expected_mean
        model_info = {
            "model": "평균조정",
            "alpha": float(expected_mean),
            "beta": 0.0,
            "R2": 0.0,
            "est_obs": len(y_est),
        }
    
    car = float(ar_series.sum())
    
    return {
        "t0_date": t0_date,
        "CAR": car,
        "AR": ar_series,
        "event_days": len(ar_series),
        **model_info,
    }


def run_event_study(price_data):
    """전체 기업 × 전체 이벤트 CAR 계산"""
    
    stocks = price_data['stocks']
    markets = price_data['markets']
    
    # 시장 수익률 계산
    market_rets = {}
    for mname, mclose in markets.items():
        if mclose is not None:
            ret = mclose.pct_change().dropna()
            ret.index = ret.index.normalize()
            ret = ret[~ret.index.duplicated(keep='first')]
            market_rets[mname] = ret
    
    results = []       # 요약
    ar_details = []    # 일별 AR 상세
    diagnostics = []   # 진단
    
    for comp in COMPANIES:
        key = comp['ticker']
        name = comp['name']
        
        df = stocks.get(key)
        if df is None or df.empty:
            diagnostics.append({"ticker": key, "name": name, "issue": "주가 데이터 없음"})
            continue
        
        # 수익률 계산
        stock_ret = df['Close'].pct_change().dropna()
        stock_ret.index = stock_ret.index.normalize()
        stock_ret = stock_ret[~stock_ret.index.duplicated(keep='first')]
        stock_ret = stock_ret.sort_index()
        
        # 해당 기업의 시장 벤치마크
        market_ret = None
        if comp['country'] == 'KR':
            market_ret = market_rets.get('KOSPI')
        elif comp['country'] == 'JP':
            market_ret = market_rets.get('NIKKEI')
        else:
            market_ret = market_rets.get('SP500')
        
        if market_ret is None:
            diagnostics.append({"ticker": key, "name": name, "issue": "시장지수 없음"})
            continue
        
        for ev in EVENTS:
            result = calc_car_for_event(stock_ret, market_ret, ev['date'])
            
            if result is None:
                diagnostics.append({
                    "ticker": key, "name": name,
                    "event": ev['name'],
                    "issue": f"이벤트({ev['date']}) 계산 불가 (데이터 범위 또는 관측치 부족)"
                })
                continue
            
            results.append({
                "ticker": key,
                "name": name,
                "tier": comp['tier'],
                "country": comp['country'],
                "event": ev['name'],
                "event_date": ev['date'],
                "t0_actual": result['t0_date'].strftime('%Y-%m-%d'),
                "CAR": result['CAR'],
                "model": result['model'],
                "alpha": result['alpha'],
                "beta": result['beta'],
                "R2": result['R2'],
                "est_obs": result['est_obs'],
                "event_days": result['event_days'],
            })
            
            # 일별 AR 상세
            for date, ar_val in result['AR'].items():
                # t-5 ~ t+5 상대일 계산
                t0 = result['t0_date']
                bdays = np.busday_count(
                    t0.date(), date.date()
                ) if date >= t0 else -np.busday_count(date.date(), t0.date())
                
                ar_details.append({
                    "ticker": key,
                    "name": name,
                    "event": ev['name'],
                    "date": date.strftime('%Y-%m-%d'),
                    "relative_day": int(bdays),
                    "AR": float(ar_val),
                })
    
    return results, ar_details, diagnostics


# ============================================================
# 3. 결과 저장
# ============================================================
def save_results(results, ar_details, diagnostics):
    """결과를 CSV로 저장"""
    
    # ── 요약 피벗 (기업 × 이벤트) ──
    res_df = pd.DataFrame(results)
    if not res_df.empty:
        pivot = res_df.pivot_table(
            index=['ticker', 'name', 'tier', 'country'],
            columns='event',
            values='CAR'
        ).reset_index()
        
        # 이벤트 순서 정렬
        event_order = [ev['name'] for ev in EVENTS]
        ordered_cols = ['ticker', 'name', 'tier', 'country'] + \
                       [c for c in event_order if c in pivot.columns]
        pivot = pivot[ordered_cols]
        
        pivot.to_csv('car_results.csv', index=False, encoding='utf-8-sig')
        print(f"\n  📊 car_results.csv 저장 ({len(pivot)}개 기업)")
        print(pivot.to_string(index=False))
    
    # ── 상세 결과 (모형 정보 포함) ──
    res_df.to_csv('car_model_stats.csv', index=False, encoding='utf-8-sig')
    print(f"\n  📋 car_model_stats.csv 저장 ({len(res_df)}행)")
    
    # ── 일별 AR 상세 ──
    ar_df = pd.DataFrame(ar_details)
    if not ar_df.empty:
        ar_df.to_csv('car_detailed.csv', index=False, encoding='utf-8-sig')
        print(f"  📈 car_detailed.csv 저장 ({len(ar_df)}행)")
    
    # ── 진단 ──
    if diagnostics:
        diag_df = pd.DataFrame(diagnostics)
        print(f"\n  ⚠ 진단 이슈 {len(diagnostics)}건:")
        print(diag_df.to_string(index=False))
    
    # ── 이벤트별 통계 ──
    if not res_df.empty:
        print(f"\n  {'='*60}")
        print(f"  이벤트별 CAR 통계")
        print(f"  {'='*60}")
        for ev in EVENTS:
            sub = res_df[res_df['event'] == ev['name']]
            if len(sub) > 0:
                print(f"\n  {ev['name']} ({ev['date']})")
                print(f"    기업 수: {len(sub)}")
                print(f"    평균 CAR: {sub['CAR'].mean():.4f}")
                print(f"    중앙값 CAR: {sub['CAR'].median():.4f}")
                print(f"    최소: {sub['CAR'].min():.4f} ({sub.loc[sub['CAR'].idxmin(), 'name']})")
                print(f"    최대: {sub['CAR'].max():.4f} ({sub.loc[sub['CAR'].idxmax(), 'name']})")
                ols_count = (sub['model'] == 'OLS_시장모형').sum()
                print(f"    OLS 시장모형: {ols_count}/{len(sub)}개")


# ============================================================
# 4. 메인 실행
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  작업 A: D-Day 이벤트 3개 + CAR 계산")
    print(f"  시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # STEP 1: 주가 수집
    print("\n[STEP 1] 주가 데이터 수집 (30개 기업 + 시장지수)")
    print("  ※ 해외 기업: KST 변환 적용")
    print("    - 미국/네덜란드: 날짜 +1일 (EST→KST)")
    print("    - 일본: 날짜 그대로 (JST≈KST)")
    
    price_data = collect_all_prices()
    
    # STEP 2: CAR 계산
    print("\n[STEP 2] OLS 시장모형 + AR/CAR 계산")
    print(f"  추정기간: t-{EST_START} ~ t-{EST_END}")
    print(f"  이벤트 윈도우: t-{EVENT_PRE} ~ t+{EVENT_POST}")
    
    results, ar_details, diagnostics = run_event_study(price_data)
    
    # STEP 3: 저장
    print("\n[STEP 3] 결과 저장")
    save_results(results, ar_details, diagnostics)
    
    print(f"\n{'='*60}")
    print(f"  완료: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")
