"""
══════════════════════════════════════════════════════════════
  CAR 재계산 — VKOSPI 통제 후 누적 비정상 수익률
  
  기존 OLS 시장모형: Ri = α + β·Rm + ε
  VKOSPI 통제 모형: Ri = α + β₁·Rm + β₂·ΔVKOSPI + ε
  
  → 변동성 변화(ΔVKOSPI)를 통제하여 순수한 이벤트 효과만 추출
  
  필요: pip install pykrx pandas numpy
  실행: python car_vkospi_controlled.py
  
  입력: node_features_filled.csv, global_indices.pkl (또는 global_indices_kst.csv)
  출력: car_results_vkospi.csv
══════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
import pickle
import os
import time
import platform

# ============================================================
# 1. VKOSPI 데이터 수집
# ============================================================
def collect_vkospi(start='20180101', end='20241231'):
    """
    pykrx로 VKOSPI 수집
    VKOSPI = 한국 변동성지수 (KOSPI200 옵션 내재변동성)
    """
    vkospi_file = 'vkospi_data.csv'
    
    if os.path.exists(vkospi_file):
        print(f"  기존 VKOSPI 로드: {vkospi_file}")
        vk = pd.read_csv(vkospi_file, index_col=0, parse_dates=True)
        return vk['VKOSPI']
    
    print(f"  VKOSPI 수집 중 (pykrx)...")
    from pykrx import stock
    
    # VKOSPI는 stock.get_index_ohlcv_by_date로 수집
    # VKOSPI 코드: 1004 (KRX 변동성지수)
    try:
        vk = stock.get_index_ohlcv_by_date(start, end, "1004")
        if vk is not None and not vk.empty:
            vk.index = pd.to_datetime(vk.index)
            vk.columns = [str(c).strip() for c in vk.columns]
            
            # 종가 컬럼 찾기
            close_col = None
            for c in vk.columns:
                if '종가' in c:
                    close_col = c
                    break
            
            if close_col is None:
                close_col = vk.columns[3]  # 보통 4번째가 종가
            
            result = vk[[close_col]].copy()
            result.columns = ['VKOSPI']
            result.to_csv(vkospi_file, encoding='utf-8-sig')
            print(f"  [OK] VKOSPI 수집 완료: {len(result)}일")
            print(f"  범위: {result['VKOSPI'].min():.2f} ~ {result['VKOSPI'].max():.2f}")
            return result['VKOSPI']
    except Exception as e:
        print(f"  [경고] pykrx VKOSPI 수집 실패: {e}")
    
    # 실패 시 대안: yfinance에서 ^KS200V 시도
    try:
        import yfinance as yf
        print(f"  yfinance로 VKOSPI 시도...")
        data = yf.download('^KS200V', start='2018-01-01', end='2024-12-31', progress=False)
        if data is not None and not data.empty:
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            result = data[['Close']].copy()
            result.columns = ['VKOSPI']
            result.to_csv(vkospi_file, encoding='utf-8-sig')
            return result['VKOSPI']
    except:
        pass
    
    # 최후 대안: VIX 사용 (KST +1일 변환)
    print(f"  [경고] VKOSPI 수집 불가 -> VIX(미국) 대리변수 사용")
    if os.path.exists('global_indices.pkl'):
        with open('global_indices.pkl', 'rb') as f:
            gi = pickle.load(f)
        vix = gi['VIX'][('Close', '^VIX')]
        vix.index = pd.to_datetime(vix.index).normalize()
        # 미국 VIX → KST +1일 (미국 장 마감 → 한국 다음날)
        vix.index = vix.index + pd.Timedelta(days=1)
        vix = vix[~vix.index.duplicated(keep='first')]
        vix.name = 'VKOSPI'
        vix.to_frame().to_csv(vkospi_file, encoding='utf-8-sig')
        print(f"  VIX 대리변수 로드: {len(vix)}일 (KST +1일 변환)")
        return vix
    
    raise RuntimeError("VKOSPI/VIX 데이터를 찾을 수 없습니다")


# ============================================================
# 2. VKOSPI 통제 CAR 계산
# ============================================================
def calc_car_vkospi_controlled(stock_ret, market_ret, vkospi, event_date,
                                est_start=200, est_end=15,
                                event_pre=5, event_post=5, min_est=100):
    """
    VKOSPI 통제 OLS:
      Ri,t = α + β₁·Rm,t + β₂·ΔVK,t + ε
    
    ΔVK = VKOSPI 일간 변화율 (전일 대비)
    → 변동성 변화를 통제한 순수 비정상수익률
    """
    e_date = pd.to_datetime(event_date).normalize()
    
    if e_date < stock_ret.index.min() or e_date > stock_ret.index.max():
        return None
    
    # 가장 가까운 거래일
    abs_diff = abs(stock_ret.index - e_date)
    t0_pos = abs_diff.argmin()
    if abs_diff[t0_pos] > pd.Timedelta(days=10):
        return None
    
    t0_date = stock_ret.index[t0_pos]
    
    # 추정기간 / 이벤트 윈도우
    est_s = max(0, t0_pos - est_start)
    est_e = max(0, t0_pos - est_end)
    ev_s = max(0, t0_pos - event_pre)
    ev_e = min(len(stock_ret), t0_pos + event_post + 1)
    
    y_est = stock_ret.iloc[est_s:est_e]
    y_event = stock_ret.iloc[ev_s:ev_e]
    
    if len(y_est) < min_est or len(y_event) == 0:
        return None
    
    # VKOSPI 변화율
    vk_change = vkospi.pct_change().dropna()
    
    # 공통 날짜 (주식 × 시장 × VKOSPI)
    common_est = y_est.index.intersection(market_ret.index).intersection(vk_change.index)
    common_ev = y_event.index.intersection(market_ret.index).intersection(vk_change.index)
    
    if len(common_est) < min_est or len(common_ev) < 3:
        # VKOSPI 매칭 부족 → 기본 시장모형으로 폴백
        common_est2 = y_est.index.intersection(market_ret.index)
        common_ev2 = y_event.index.intersection(market_ret.index)
        
        if len(common_est2) < min_est or len(common_ev2) < 3:
            return None
        
        # 기본 시장모형
        y_tr = y_est.loc[common_est2].values
        X_tr = np.column_stack([np.ones(len(common_est2)), market_ret.loc[common_est2].values])
        beta = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
        
        X_ev = np.column_stack([np.ones(len(common_ev2)), market_ret.loc[common_ev2].values])
        expected = X_ev @ beta
        ar = y_event.loc[common_ev2].values - expected
        model_type = 'OLS_시장모형(폴백)'
        
        return {
            't0_date': t0_date,
            'AR': pd.Series(ar, index=common_ev2),
            'CAR': float(ar.sum()),
            'model': model_type,
            'alpha': float(beta[0]),
            'beta_market': float(beta[1]),
            'beta_vkospi': 0.0,
        }
    
    # ── VKOSPI 통제 OLS ──
    # Ri = α + β₁·Rm + β₂·ΔVK + ε
    y_tr = y_est.loc[common_est].values
    X_tr = np.column_stack([
        np.ones(len(common_est)),
        market_ret.loc[common_est].values,
        vk_change.loc[common_est].values,
    ])
    
    beta = np.linalg.lstsq(X_tr, y_tr, rcond=None)[0]
    alpha, beta_m, beta_vk = beta[0], beta[1], beta[2]
    
    # R² 계산
    y_pred_est = X_tr @ beta
    ss_res = np.sum((y_tr - y_pred_est) ** 2)
    ss_tot = np.sum((y_tr - y_tr.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    
    # 이벤트 기간 기대수익률
    X_ev = np.column_stack([
        np.ones(len(common_ev)),
        market_ret.loc[common_ev].values,
        vk_change.loc[common_ev].values,
    ])
    expected = X_ev @ beta
    ar = y_event.loc[common_ev].values - expected
    
    return {
        't0_date': t0_date,
        'AR': pd.Series(ar, index=common_ev),
        'CAR': float(ar.sum()),
        'model': 'OLS_VKOSPI통제',
        'alpha': float(alpha),
        'beta_market': float(beta_m),
        'beta_vkospi': float(beta_vk),
        'R2': float(r2),
    }


# ============================================================
# 3. 메인 실행
# ============================================================
if __name__ == '__main__':
    
    print("=" * 60)
    print("  CAR 재계산 - VKOSPI 통제 후")
    print("=" * 60)
    
    # ── VKOSPI 로드/수집 ──
    print("\n[STEP 1] VKOSPI 데이터")
    vkospi = collect_vkospi()
    vkospi.index = pd.to_datetime(vkospi.index).normalize()
    vkospi = vkospi[~vkospi.index.duplicated(keep='first')]
    
    # ── 시장 지수 (KOSPI) ──
    print("\n[STEP 2] 시장 지수")
    if os.path.exists('global_indices.pkl'):
        with open('global_indices.pkl', 'rb') as f:
            gi = pickle.load(f)
        # KOSPI가 없으면 SP500 사용
        # 여기서는 SP500을 KST 변환해서 사용
        sp500 = gi['SP500'][('Close', '^GSPC')]
        sp500.index = pd.to_datetime(sp500.index).normalize()
        market_ret = sp500.pct_change().dropna()
        market_ret = market_ret[~market_ret.index.duplicated(keep='first')]
        print(f"  시장지수: SP500 ({len(market_ret)}일)")
    else:
        raise RuntimeError("global_indices.pkl 필요")
    
    # ── 주가 데이터 ──
    print("\n[STEP 3] 주가 로드")
    nf = pd.read_csv('node_features_filled.csv', low_memory=False, encoding='utf-8-sig')
    nf['date_unified'] = pd.to_datetime(nf['날짜'].fillna(nf['Date']))
    
    # 이벤트
    EVENTS = [
        {'name': '일본 수출규제',   'date': '2019-07-04'},
        {'name': '우크라이나 전쟁', 'date': '2022-02-24'},
        {'name': '엔캐리 급락',     'date': '2024-08-05'},
    ]
    
    # ── CAR 계산 ──
    print("\n[STEP 4] VKOSPI 통제 CAR 계산")
    
    results = []
    ar_details = []
    
    tickers = sorted(nf['ticker'].unique())
    
    for ticker in tickers:
        sub = nf[nf['ticker'] == ticker].copy()
        sub = sub.set_index('date_unified').sort_index()
        name = sub['name'].iloc[0] if 'name' in sub.columns else ticker
        
        if '로그수익률' not in sub.columns:
            continue
        
        stock_ret = sub['로그수익률'].dropna()
        stock_ret.index = stock_ret.index.normalize()
        stock_ret = stock_ret[~stock_ret.index.duplicated(keep='first')]
        
        for ev in EVENTS:
            result = calc_car_vkospi_controlled(
                stock_ret, market_ret, vkospi, ev['date']
            )
            
            if result is None:
                continue
            
            results.append({
                'ticker': ticker,
                'name': name,
                'event': ev['name'],
                'event_date': ev['date'],
                'CAR': result['CAR'],
                'CAR_pct': f"{result['CAR']*100:.2f}%",
                'model': result['model'],
                'beta_market': result.get('beta_market', 0),
                'beta_vkospi': result.get('beta_vkospi', 0),
                'R2': result.get('R2', 0),
            })
            
            # AR 상세
            for date, ar_val in result['AR'].items():
                ar_details.append({
                    'ticker': ticker, 'name': name,
                    'event': ev['name'], 'date': date,
                    'AR': ar_val,
                })
    
    # ── 결과 정리 ──
    res_df = pd.DataFrame(results)
    
    # 피벗: 기업 × 이벤트
    if not res_df.empty:
        pivot = res_df.pivot_table(
            index=['ticker', 'name'],
            columns='event',
            values='CAR'
        ).reset_index()
        
        event_order = [ev['name'] for ev in EVENTS]
        cols = ['ticker', 'name'] + [c for c in event_order if c in pivot.columns]
        pivot = pivot[cols]
        
        pivot.to_csv('car_results_vkospi.csv', index=False, encoding='utf-8-sig')
        
        # 상세 결과
        res_df.to_csv('car_model_stats_vkospi.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(ar_details).to_csv('car_detailed_vkospi.csv', index=False, encoding='utf-8-sig')
        
        print(f"\n{'='*60}")
        print(f"  VKOSPI 통제 CAR 결과")
        print(f"{'='*60}")
        
        # 삼성전자 결과
        samsung = pivot[pivot['ticker'] == '005930']
        if len(samsung) > 0:
            print(f"\n  삼성전자 CAR (VKOSPI 통제 후):")
            for ev in EVENTS:
                if ev['name'] in samsung.columns:
                    val = samsung[ev['name']].values[0]
                    print(f"    {ev['name']}: {val*100:+.2f}%")
        
        # 기존 CAR vs VKOSPI 통제 CAR 비교
        if os.path.exists('car_results.csv'):
            old = pd.read_csv('car_results.csv', encoding='utf-8-sig')
            old['ticker'] = old['ticker'].astype(str).str.replace('.T', '', regex=False)
            
            print(f"\n  삼성전자 - 기존 vs VKOSPI 통제:")
            print(f"  {'이벤트':<16s} {'기존CAR':>10s} {'VKOSPI통제':>10s} {'차이':>8s}")
            print(f"  {'-'*48}")
            
            sam_old = old[old['ticker'] == '005930']
            sam_new = samsung
            
            for ev in EVENTS:
                name = ev['name']
                if name in sam_old.columns and name in sam_new.columns:
                    v_old = sam_old[name].values[0] * 100
                    v_new = sam_new[name].values[0] * 100
                    diff = v_new - v_old
                    print(f"  {name:<16s} {v_old:+9.2f}% {v_new:+9.2f}% {diff:+7.2f}%p")
        
        print(f"\n  [전체 기업 요약 통계]")
        print(f"  {'이벤트':<15s} {'유효기업':>6s} {'평균CAR':>10s} {'중앙값CAR':>10s} {'상승/하락':>10s}")
        print(f"  {'-'*60}")
        for ev in EVENTS:
            if ev['name'] in pivot.columns:
                col_data = pivot[ev['name']].dropna()
                valid = len(col_data)
                if valid > 0:
                    mean_car = col_data.mean() * 100
                    median_car = col_data.median() * 100
                    pos_count = (col_data > 0).sum()
                    neg_count = (col_data < 0).sum()
                    # 한글 정렬을 위해 포맷팅 문자열을 약간 조정합니다.
                    print(f"  {ev['name']:<15s} {valid:>4d}개 {mean_car:+9.2f}% {median_car:+9.2f}% {pos_count:>3d}/{neg_count:<3d}")
                else:
                    print(f"  {ev['name']:<15s} {valid:>4d}개")
        
        # VKOSPI 통제 효과 확인
        vkospi_models = res_df[res_df['model'] == 'OLS_VKOSPI통제']
        if len(vkospi_models) > 0:
            print(f"\n  β_VKOSPI 통계 (VKOSPI 통제 모형):")
            print(f"    평균: {vkospi_models['beta_vkospi'].mean():.4f}")
            print(f"    범위: {vkospi_models['beta_vkospi'].min():.4f} ~ {vkospi_models['beta_vkospi'].max():.4f}")
            print(f"    -> {'음수(변동성증가->수익률하락)' if vkospi_models['beta_vkospi'].mean() < 0 else '양수'} 관계")
        
        print(f"\n  [저장] car_results_vkospi.csv 저장 ({len(pivot)}개 기업)")
        print(f"  [저장] car_model_stats_vkospi.csv")
        print(f"  [저장] car_detailed_vkospi.csv")
    
    print(f"\n{'='*60}")
