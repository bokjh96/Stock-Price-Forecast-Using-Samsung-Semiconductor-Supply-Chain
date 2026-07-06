import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# 폰트 설정 (한글 깨짐 방지 - 윈도우 폰트 기준)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

print("데이터를 로드하고 업종 정보를 결합합니다...")
# 1. 원재료 데이터 및 기업 정보 로드
df = pd.read_csv('node_features_filled.csv', low_memory=False)
df['날짜'] = pd.to_datetime(df['날짜'])
df['종목코드'] = df['종목코드'].astype(str).str.zfill(6)

df_comp = pd.read_excel('supply_chain_companies.xlsx')
df_comp['종목코드'] = df_comp['종목코드'].astype(str).str.zfill(6)

# 2. 업종 매핑 (메타데이터 결합)
df = df.merge(df_comp[['종목코드', '업종']], on='종목코드', how='left')

# 3. 시장 수익률 대용치 계산 (30개 종목 전체 평균)
market_rtn = df.groupby('날짜')['로그수익률'].mean().rename('시장수익률')
df = df.merge(market_rtn, on='날짜', how='left')

# 4. 이벤트 D-Day 정의
events = {
    '일본 수출규제': '2019-07-04',
    '우크라이나 전쟁': '2022-02-24',
    '엔캐리 급락': '2024-08-05'
}

# 5. CAR 계산 함수 
def calculate_car(df_stock, event_date):
    event_date = pd.to_datetime(event_date)
    trade_dates = df_stock['날짜'].sort_values().reset_index(drop=True)
    try:
        event_idx = trade_dates[trade_dates >= event_date].index[0]
    except IndexError:
        return None
    
    est_start, est_end = event_idx - 200, event_idx - 15
    win_start, win_end = event_idx - 5, event_idx + 5
    if est_start < 0 or win_end >= len(trade_dates): return None
        
    est_dates = trade_dates.iloc[est_start:est_end+1]
    win_dates = trade_dates.iloc[win_start:win_end+1]
    
    df_est = df_stock[df_stock['날짜'].isin(est_dates)].dropna(subset=['로그수익률', '시장수익률'])
    if len(df_est) < 30: return None
        
    X = sm.add_constant(df_est['시장수익률'])
    y = df_est['로그수익률']
    model = sm.OLS(y, X).fit()
    
    df_win = df_stock[df_stock['날짜'].isin(win_dates)].copy()
    X_win = sm.add_constant(df_win['시장수익률'])
    
    df_win['AR'] = df_win['로그수익률'] - model.predict(X_win)
    df_win['CAR'] = df_win['AR'].cumsum()
    df_win['t'] = range(-5, 6)
    
    return df_win[['t', 'AR', 'CAR']]

# 6. 시각화 그리기 (업종별 그룹핑 적용)
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
print("업종별 CAR 수치 산출 및 차트를 그리는 중입니다...")

# 색상 및 선 스타일 매핑 딕셔너리
style_map = {
    '반도체': {'color': '#d62728', 'marker': 'o', 'lw': 3, 'ls': '-', 'label': '삼성전자(반도체)'},
    '반도체소재': {'color': '#1f77b4', 'marker': '^', 'lw': 2, 'ls': '--', 'label': '반도체소재(평균)'},
    '반도체장비': {'color': '#2ca02c', 'marker': 's', 'lw': 2, 'ls': '-.', 'label': '반도체장비(평균)'},
    '반도체부품': {'color': '#ff7f0e', 'marker': 'd', 'lw': 2, 'ls': ':', 'label': '반도체부품(평균)'}
}

for ax, (event_name, event_date) in zip(axes, events.items()):
    car_results = []
    
    # 종목별 CAR 계산 및 결과 리스트에 담기
    for ticker, group in df.groupby('종목코드'):
        res = calculate_car(group, event_date)
        if res is not None:
            industry = group['업종'].iloc[0]
            # 주요 4개 업종만 추려서 분석에 포함
            if industry in style_map.keys():
                car_results.append({'업종': industry, 'CAR': res.set_index('t')['CAR']})
                
    df_cars = pd.DataFrame(car_results)
    
    # 업종별로 평균 내서 꺾은선 그리기
    for ind, g in df_cars.groupby('업종'):
        mean_car = pd.concat(g['CAR'].tolist(), axis=1).mean(axis=1)
        
        style = style_map[ind]
        ax.plot(mean_car.index, mean_car.values, color=style['color'], 
                marker=style['marker'], linestyle=style['ls'], linewidth=style['lw'], label=style['label'])
        
        # 마지막 t=5 일차 수치 텍스트 표시
        final_val = mean_car.iloc[-1]
        ax.text(5.2, final_val, f"{final_val*100:.1f}%", color=style['color'], fontweight='bold', va='center')

    # 차트 디자인 디테일
    ax.axvline(x=0, color='black', linestyle='-', linewidth=1.2, alpha=0.6)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=1, alpha=0.5)
    ax.set_title(f"{event_name}\n({event_date})", fontsize=14, fontweight='bold', pad=10)
    ax.set_xlabel("Event Window (t)", fontsize=11)
    ax.set_ylabel("Cumulative Abnormal Return (CAR)", fontsize=11)
    ax.set_xticks(range(-5, 6))
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('car_charts_grouped.png', dpi=300, bbox_inches='tight')
print("✅ car_charts_grouped.png 시각화 이미지 저장이 완료되었습니다!")
plt.show()