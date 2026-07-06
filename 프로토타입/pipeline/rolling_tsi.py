"""
══════════════════════════════════════════════════════════════
  Rolling TSI (Total Spillover Index) 시계열 시각화
  
  - 200일 롤링 윈도우 VAR(1) → GFEVD → TSI
  - 이벤트 D-Day 수직선 마킹
  - 인과관계 시간축 증거 확인
  
  필요 데이터: node_features_filled.csv (같은 폴더)
  필요 라이브러리: pip install pandas numpy matplotlib seaborn scipy
══════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
import matplotlib
try:
    matplotlib.use('Agg')
except:
    pass
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import platform
from scipy import linalg
import warnings
warnings.filterwarnings("ignore")

# ── 한글 폰트 자동 설정 ──
def setup_korean_font():
    system = platform.system()
    if system == 'Windows':
        candidates = ['Malgun Gothic', '맑은 고딕', 'NanumGothic']
    elif system == 'Darwin':
        candidates = ['AppleGothic', 'Apple SD Gothic Neo']
    else:
        candidates = ['Noto Sans CJK JP', 'Noto Sans CJK KR', 'NanumGothic']
    
    available = {f.name for f in fm.fontManager.ttflist}
    for font in candidates:
        if font in available:
            plt.rcParams['font.family'] = font
            print(f"  폰트: {font}")
            return
    
    for f in fm.fontManager.ttflist:
        if any(kw in f.name.lower() for kw in ['gothic', 'malgun', 'nanum', 'noto']):
            plt.rcParams['font.family'] = f.name
            print(f"  폰트(탐색): {f.name}")
            return
    print("  ⚠ 한글 폰트 미발견")

setup_korean_font()
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 1. 데이터 준비
# ============================================================
print("=" * 70)
print("  Rolling TSI 시계열 분석")
print("=" * 70)

nf = pd.read_csv('node_features_filled.csv', low_memory=False)
nf['date_unified'] = pd.to_datetime(nf['날짜'].fillna(nf['Date']))

pivot = nf.pivot_table(index='date_unified', columns='ticker', values='로그수익률')
pivot = pivot.sort_index()

# 2018년부터 데이터 있는 25개 기업만 사용 (3개 이벤트 전부 커버)
late_tickers = ['319660', '353200', '357780', '403870']
core_tickers = [t for t in pivot.columns if t not in late_tickers]
returns = pivot[core_tickers].dropna()

print(f"\n[데이터]")
print(f"  기업 수: {len(core_tickers)}개 (2018~2024 전 구간 커버)")
print(f"  제외: {late_tickers} (상장 늦음)")
print(f"  관측치: {len(returns)}일")
print(f"  기간: {returns.index.min().strftime('%Y-%m-%d')} ~ {returns.index.max().strftime('%Y-%m-%d')}")

tickers = list(returns.columns)
n_vars = len(tickers)

# 기업명 매핑
name_map = {}
for _, row in nf[['ticker', 'name']].drop_duplicates().iterrows():
    name_map[row['ticker']] = row['name']

# 이벤트 정의
EVENTS = [
    {"name": "일본 수출규제",   "date": "2019-07-04", "color": "#dc2626"},
    {"name": "우크라이나 전쟁", "date": "2022-02-24", "color": "#2563eb"},
    {"name": "엔캐리 급락",     "date": "2024-08-05", "color": "#16a34a"},
]

# ============================================================
# 2. VAR(1) + GFEVD → TSI 계산 함수
# ============================================================
def calc_tsi(Y, p=1, H=10):
    """
    단일 윈도우의 TSI 계산
    Y: (T, n) 로그수익률 행렬
    Returns: TSI (float, 0~100)
    """
    T, n = Y.shape
    if T < p + n + 10:
        return np.nan
    
    # VAR(p) OLS
    T_eff = T - p
    Y_dep = Y[p:]
    X = np.ones((T_eff, 1))
    for lag in range(1, p + 1):
        X = np.column_stack([X, Y[p - lag:T - lag]])
    
    try:
        B = np.linalg.lstsq(X, Y_dep, rcond=None)[0]
    except:
        return np.nan
    
    resid = Y_dep - X @ B
    Sigma = (resid.T @ resid) / T_eff
    
    # Companion form
    np_dim = n * p
    A = np.zeros((np_dim, np_dim))
    B_coef = B[1:]
    for lag in range(p):
        A[:n, lag * n:(lag + 1) * n] = B_coef[lag * n:(lag + 1) * n].T
    if p > 1:
        A[n:, :n * (p - 1)] = np.eye(n * (p - 1))
    
    # MA 계수
    Psi = np.zeros((H + 1, n, n))
    Psi[0] = np.eye(n)
    A_power = np.eye(np_dim)
    for h in range(1, H + 1):
        A_power = A_power @ A
        Psi[h] = A_power[:n, :n]
    
    # GFEVD
    sigma_diag = np.diag(Sigma)
    theta = np.zeros((n, n))
    
    for i in range(n):
        denom = sum(Psi[h][i, :] @ Sigma @ Psi[h][i, :] for h in range(H + 1))
        if denom <= 0:
            continue
        for j in range(n):
            numer = sum((Psi[h][i, :] @ Sigma[:, j]) ** 2 for h in range(H + 1))
            theta[i, j] = (1 / sigma_diag[j]) * numer / denom if sigma_diag[j] > 0 else 0
    
    # 행 정규화
    row_sums = theta.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    spillover = theta / row_sums * 100
    
    # TSI = (전체 합 - 대각선 합) / 전체 합 × 100
    tsi = (spillover.sum() - np.trace(spillover)) / spillover.sum() * 100
    return tsi

# ============================================================
# 3. 200일 롤링 TSI 계산
# ============================================================
WINDOW = 200
STEP = 1      # 매일 계산 (느리면 5로 변경)

Y_full = returns.values
dates_full = returns.index

n_windows = (len(Y_full) - WINDOW) // STEP + 1
print(f"\n[롤링 TSI 계산]")
print(f"  윈도우: {WINDOW}일, 스텝: {STEP}일")
print(f"  총 계산 횟수: {n_windows}회")
print(f"  ⏳ 시작... (약 2~5분 소요)")

tsi_dates = []
tsi_values = []

for i in range(0, len(Y_full) - WINDOW + 1, STEP):
    window_data = Y_full[i:i + WINDOW]
    window_end_date = dates_full[i + WINDOW - 1]
    
    tsi = calc_tsi(window_data, p=1, H=10)
    tsi_dates.append(window_end_date)
    tsi_values.append(tsi)
    
    # 진행률 표시
    progress = (i // STEP + 1) / n_windows * 100
    if (i // STEP) % 100 == 0:
        print(f"    {progress:5.1f}% ({window_end_date.strftime('%Y-%m-%d')})")

print(f"  ✅ 완료! {len(tsi_values)}개 TSI 계산됨")

tsi_series = pd.Series(tsi_values, index=tsi_dates, name='TSI')
tsi_series = tsi_series.dropna()

print(f"\n[TSI 통계]")
print(f"  기간: {tsi_series.index.min().strftime('%Y-%m-%d')} ~ {tsi_series.index.max().strftime('%Y-%m-%d')}")
print(f"  평균: {tsi_series.mean():.2f}%")
print(f"  최소: {tsi_series.min():.2f}% ({tsi_series.idxmin().strftime('%Y-%m-%d')})")
print(f"  최대: {tsi_series.max():.2f}% ({tsi_series.idxmax().strftime('%Y-%m-%d')})")

# 이벤트 시점 TSI 값
for ev in EVENTS:
    ev_date = pd.to_datetime(ev['date'])
    # 가장 가까운 날짜
    idx = tsi_series.index.searchsorted(ev_date)
    if idx < len(tsi_series):
        nearest_date = tsi_series.index[min(idx, len(tsi_series)-1)]
        val = tsi_series.iloc[min(idx, len(tsi_series)-1)]
        print(f"  {ev['name']} ({ev['date']}): TSI = {val:.2f}%")

# CSV 저장
tsi_df = tsi_series.reset_index()
tsi_df.columns = ['date', 'TSI']
tsi_df.to_csv('rolling_tsi.csv', index=False, encoding='utf-8-sig')
print(f"\n  💾 rolling_tsi.csv 저장 완료")

# ============================================================
# 4. 시각화
# ============================================================
print(f"\n[시각화]")

# ── 차트 1: 메인 TSI 시계열 ──
fig, ax = plt.subplots(figsize=(18, 7))

# TSI 라인
ax.plot(tsi_series.index, tsi_series.values, 
        color='#1e3a5f', linewidth=1.2, alpha=0.9, label='TSI (200일 롤링)')

# 평균선
mean_tsi = tsi_series.mean()
ax.axhline(mean_tsi, color='gray', linestyle='--', alpha=0.5, linewidth=0.8,
           label=f'평균 {mean_tsi:.1f}%')

# ±1σ 밴드
std_tsi = tsi_series.std()
ax.axhline(mean_tsi + std_tsi, color='orange', linestyle=':', alpha=0.4, linewidth=0.7)
ax.axhline(mean_tsi - std_tsi, color='orange', linestyle=':', alpha=0.4, linewidth=0.7)
ax.fill_between(tsi_series.index, mean_tsi - std_tsi, mean_tsi + std_tsi,
                alpha=0.06, color='orange', label=f'±1σ ({mean_tsi-std_tsi:.1f}~{mean_tsi+std_tsi:.1f}%)')

# 이벤트 수직선 + 주석
for ev in EVENTS:
    ev_date = pd.to_datetime(ev['date'])
    ax.axvline(ev_date, color=ev['color'], linestyle='-', linewidth=2, alpha=0.8)
    
    # 이벤트 시점 TSI 값
    idx = tsi_series.index.searchsorted(ev_date)
    idx = min(idx, len(tsi_series) - 1)
    ev_tsi = tsi_series.iloc[idx]
    
    # 주석 (화살표)
    ax.annotate(
        f"{ev['name']}\n({ev['date']})\nTSI={ev_tsi:.1f}%",
        xy=(ev_date, ev_tsi),
        xytext=(ev_date + pd.Timedelta(days=60), ev_tsi + 3),
        fontsize=9, fontweight='bold', color=ev['color'],
        arrowprops=dict(arrowstyle='->', color=ev['color'], lw=1.5),
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=ev['color'], alpha=0.9),
    )

ax.set_title(
    'Total Spillover Index (TSI) — 200일 롤링 윈도우\n'
    '삼성전자 반도체 공급망 25개 기업 | VAR(1), GFEVD H=10',
    fontsize=14, fontweight='bold', pad=15
)
ax.set_xlabel('날짜', fontsize=11)
ax.set_ylabel('Total Spillover Index (%)', fontsize=11)
ax.legend(loc='lower left', fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.2)
ax.set_xlim(tsi_series.index.min(), tsi_series.index.max())

plt.tight_layout()
plt.savefig('rolling_tsi_timeseries.png', dpi=200, bbox_inches='tight')
print(f"  ✅ rolling_tsi_timeseries.png 저장")

# ── 차트 2: 이벤트 전후 확대 (±60일) ──
fig2, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax_i, ev in zip(axes, EVENTS):
    ev_date = pd.to_datetime(ev['date'])
    start = ev_date - pd.Timedelta(days=90)
    end = ev_date + pd.Timedelta(days=90)
    
    window_tsi = tsi_series.loc[start:end]
    
    if len(window_tsi) == 0:
        ax_i.text(0.5, 0.5, '데이터 없음', ha='center', va='center', transform=ax_i.transAxes)
        ax_i.set_title(ev['name'])
        continue
    
    # 이벤트 전/후 분리
    before = window_tsi.loc[:ev_date]
    after = window_tsi.loc[ev_date:]
    
    ax_i.plot(window_tsi.index, window_tsi.values, color='#1e3a5f', linewidth=1.5)
    
    # D-Day 수직선
    ax_i.axvline(ev_date, color=ev['color'], linewidth=2.5, alpha=0.8, label='D-Day')
    
    # 이전 평균 vs 이후 평균
    if len(before) > 5 and len(after) > 5:
        mean_before = before.mean()
        mean_after = after.mean()
        ax_i.axhline(mean_before, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
        ax_i.axhline(mean_after, color=ev['color'], linestyle='--', alpha=0.5, linewidth=0.8)
        
        change = mean_after - mean_before
        arrow = '↑' if change > 0 else '↓'
        ax_i.text(0.95, 0.95, 
                  f'전: {mean_before:.1f}%\n후: {mean_after:.1f}%\n변화: {arrow}{abs(change):.1f}%p',
                  transform=ax_i.transAxes, fontsize=9, fontweight='bold',
                  va='top', ha='right', color=ev['color'],
                  bbox=dict(boxstyle='round', facecolor='white', edgecolor=ev['color'], alpha=0.9))
    
    ax_i.set_title(f"{ev['name']} ({ev['date']})", fontsize=12, fontweight='bold', color=ev['color'])
    ax_i.set_ylabel('TSI (%)', fontsize=10)
    ax_i.grid(True, alpha=0.2)
    ax_i.legend(fontsize=8)
    
    # x축 날짜 포맷
    ax_i.tick_params(axis='x', rotation=30)

plt.suptitle('이벤트 전후 TSI 변화 (±90일)', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('rolling_tsi_events_zoom.png', dpi=200, bbox_inches='tight')
print(f"  ✅ rolling_tsi_events_zoom.png 저장")

# ── 차트 3: 이벤트 전후 TSI 변화 정리 바 차트 ──
fig3, ax3 = plt.subplots(figsize=(10, 5))

event_names = []
before_vals = []
after_vals = []

for ev in EVENTS:
    ev_date = pd.to_datetime(ev['date'])
    before = tsi_series.loc[ev_date - pd.Timedelta(days=60):ev_date]
    after = tsi_series.loc[ev_date:ev_date + pd.Timedelta(days=60)]
    
    if len(before) > 0 and len(after) > 0:
        event_names.append(ev['name'])
        before_vals.append(before.mean())
        after_vals.append(after.mean())

x = np.arange(len(event_names))
width = 0.35

bars1 = ax3.bar(x - width/2, before_vals, width, label='이벤트 전 60일 평균', color='#94a3b8', edgecolor='white')
bars2 = ax3.bar(x + width/2, after_vals, width, label='이벤트 후 60일 평균', 
                color=['#dc2626', '#2563eb', '#16a34a'][:len(event_names)], edgecolor='white')

for bar, val in zip(bars1, before_vals):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{val:.1f}%', 
             ha='center', fontsize=9)
for bar, val in zip(bars2, after_vals):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{val:.1f}%',
             ha='center', fontsize=9, fontweight='bold')

ax3.set_xticks(x)
ax3.set_xticklabels(event_names, fontsize=11, fontweight='bold')
ax3.set_ylabel('TSI (%)', fontsize=11)
ax3.set_title('이벤트 전후 TSI 비교 (60일 평균)', fontsize=13, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(axis='y', alpha=0.2)

plt.tight_layout()
plt.savefig('rolling_tsi_event_comparison.png', dpi=200, bbox_inches='tight')
print(f"  ✅ rolling_tsi_event_comparison.png 저장")

print(f"\n{'='*70}")
print(f"  완료! 출력 파일:")
print(f"    rolling_tsi.csv              (TSI 시계열 데이터)")
print(f"    rolling_tsi_timeseries.png   (메인 시계열 차트)")
print(f"    rolling_tsi_events_zoom.png  (이벤트 전후 확대)")
print(f"    rolling_tsi_event_comparison.png (전후 비교 바 차트)")
print(f"{'='*70}")
