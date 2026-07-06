"""
══════════════════════════════════════════════════════════════
  작업 E: Spillover Matrix 계산 (핵심 분석)
  
  statsmodels 없이 numpy/scipy만으로 구현:
  1) 로그수익률 행렬 구성 (29개 기업)
  2) ADF 정상성 검정
  3) VAR 최적 시차 AIC 자동 선택
  4) FEVD → 30×30 전이행렬 (Diebold-Yilmaz 방식)
  5) 히트맵 시각화 + 삼성전자 행 강조
══════════════════════════════════════════════════════════════
"""
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
try:
    matplotlib.use('Agg')  # 서버 환경
except:
    pass  # 로컬 GUI 환경
import seaborn as sns
from scipy import linalg, stats
import warnings
warnings.filterwarnings("ignore")

# ── 한글 폰트 자동 설정 (Windows / Mac / Linux 호환) ──
import platform
import matplotlib.font_manager as fm

def setup_korean_font():
    """OS에 맞는 한글 폰트를 자동으로 찾아 설정"""
    system = platform.system()
    
    if system == 'Windows':
        # Windows: 맑은 고딕 (기본 설치)
        font_candidates = ['Malgun Gothic', '맑은 고딕', 'NanumGothic', 'Gulim']
    elif system == 'Darwin':
        # Mac: Apple Gothic
        font_candidates = ['AppleGothic', 'Apple SD Gothic Neo', 'NanumGothic']
    else:
        # Linux
        font_candidates = ['Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic', 'DejaVu Sans']
    
    # 시스템에 설치된 폰트 목록
    available = {f.name for f in fm.fontManager.ttflist}
    
    for font in font_candidates:
        if font in available:
            plt.rcParams['font.family'] = font
            print(f"  폰트 설정: {font}")
            break
    else:
        # 후보가 전부 없으면 직접 탐색
        for f in fm.fontManager.ttflist:
            if any(kw in f.name.lower() for kw in ['gothic', 'gulim', 'nanum', 'malgun', 'noto']):
                plt.rcParams['font.family'] = f.name
                print(f"  폰트 설정 (탐색): {f.name}")
                break
        else:
            print("  ⚠ 한글 폰트를 찾지 못했습니다. 글씨가 깨질 수 있습니다.")

setup_korean_font()
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 0. 데이터 준비
# ============================================================
print("=" * 70)
print("  작업 E: Spillover Matrix 계산")
print("=" * 70)

nf = pd.read_csv('node_features_filled.csv', low_memory=False)
nf['date_unified'] = pd.to_datetime(nf['날짜'].fillna(nf['Date']))

# 기업명 매핑 (한글 약칭)
name_map = {}
for _, row in nf[['ticker', 'name']].drop_duplicates().iterrows():
    name_map[row['ticker']] = row['name']

# 로그수익률 피벗 테이블
pivot = nf.pivot_table(index='date_unified', columns='ticker', values='로그수익률')
pivot = pivot.sort_index()

print(f"\n[STEP 0] 데이터 로드")
print(f"  전체: {pivot.shape[0]}일 × {pivot.shape[1]}기업")

# 공통 날짜만 사용 (모든 기업 데이터 존재)
returns = pivot.dropna().copy()
print(f"  공통 날짜 (NaN 제거): {len(returns)}일 × {returns.shape[1]}기업")
print(f"  기간: {returns.index.min().strftime('%Y-%m-%d')} ~ {returns.index.max().strftime('%Y-%m-%d')}")

tickers = list(returns.columns)
n_vars = len(tickers)
print(f"  기업 수: {n_vars}")

# 삼성전자 위치 확인
samsung_idx = tickers.index('005930')
print(f"  삼성전자 인덱스: {samsung_idx}")

Y = returns.values  # (T, n_vars)
T = Y.shape[0]

# ============================================================
# 1. ADF 정상성 검정 (Dickey-Fuller)
# ============================================================
print(f"\n[STEP 1] ADF 정상성 검정")

def adf_test(y, max_lag=None):
    """
    ADF (Augmented Dickey-Fuller) 검정
    H0: 단위근 존재 (비정상)
    numpy/scipy만으로 구현
    """
    n = len(y)
    if max_lag is None:
        max_lag = int(np.floor(np.power(n - 1, 1/3)))
    
    dy = np.diff(y)
    y_lag = y[:-1]
    
    # 최적 시차 선택 (BIC)
    best_lag = 0
    best_bic = np.inf
    
    for lag in range(0, max_lag + 1):
        start = lag + 1
        if start >= len(dy):
            break
        
        dep = dy[start:]
        n_obs = len(dep)
        
        # 독립변수: 상수 + y_{t-1} + Δy_{t-1} + ... + Δy_{t-lag}
        indep = np.column_stack([
            np.ones(n_obs),
            y_lag[start:]
        ])
        
        for j in range(1, lag + 1):
            indep = np.column_stack([indep, dy[start - j:len(dy) - j]])
        
        try:
            beta = np.linalg.lstsq(indep, dep, rcond=None)[0]
            resid = dep - indep @ beta
            sse = np.sum(resid ** 2)
            k = indep.shape[1]
            bic = n_obs * np.log(sse / n_obs) + k * np.log(n_obs)
            
            if bic < best_bic:
                best_bic = bic
                best_lag = lag
        except:
            continue
    
    # 최적 시차로 최종 검정
    lag = best_lag
    start = lag + 1
    dep = dy[start:]
    n_obs = len(dep)
    
    indep = np.column_stack([np.ones(n_obs), y_lag[start:]])
    for j in range(1, lag + 1):
        indep = np.column_stack([indep, dy[start - j:len(dy) - j]])
    
    beta = np.linalg.lstsq(indep, dep, rcond=None)[0]
    resid = dep - indep @ beta
    
    # t-통계량 계산
    sigma2 = np.sum(resid ** 2) / (n_obs - indep.shape[1])
    cov_beta = sigma2 * np.linalg.inv(indep.T @ indep)
    se = np.sqrt(np.diag(cov_beta))
    
    t_stat = beta[1] / se[1]  # γ의 t-통계량
    
    # MacKinnon 임계값 (근사, n>500 기준)
    critical = {'1%': -3.43, '5%': -2.86, '10%': -2.57}
    
    return {
        't_stat': t_stat,
        'critical': critical,
        'lag': lag,
        'stationary': t_stat < critical['5%'],
    }

adf_results = []
for i, ticker in enumerate(tickers):
    result = adf_test(Y[:, i])
    name = name_map.get(ticker, ticker)
    adf_results.append({
        'ticker': ticker,
        'name': name,
        't_stat': result['t_stat'],
        'lag': result['lag'],
        'stationary': result['stationary'],
    })

adf_df = pd.DataFrame(adf_results)
stationary_count = adf_df['stationary'].sum()
print(f"  정상 시계열: {stationary_count}/{n_vars}개 (5% 유의수준)")

non_stationary = adf_df[~adf_df['stationary']]
if len(non_stationary) > 0:
    print(f"  ⚠ 비정상 시계열:")
    for _, row in non_stationary.iterrows():
        print(f"    {row['ticker']} ({row['name']}): t={row['t_stat']:.3f}")
else:
    print(f"  ✅ 모든 시계열 정상")

# ============================================================
# 2. VAR 최적 시차 AIC 자동 선택
# ============================================================
print(f"\n[STEP 2] VAR 최적 시차 AIC 자동 선택")

def fit_var(Y, p):
    """
    VAR(p) 모형 적합
    Y: (T, n) 행렬
    p: 시차
    
    Returns: B (계수행렬), Sigma (잔차 공분산), resid
    """
    T_total, n = Y.shape
    T_eff = T_total - p
    
    # 종속변수: Y[p:] 
    Y_dep = Y[p:]  # (T_eff, n)
    
    # 독립변수: 상수 + Y_{t-1} + Y_{t-2} + ... + Y_{t-p}
    X = np.ones((T_eff, 1))  # 상수항
    for lag in range(1, p + 1):
        X = np.column_stack([X, Y[p - lag:T_total - lag]])
    # X shape: (T_eff, 1 + n*p)
    
    # OLS: B = (X'X)^{-1} X'Y
    try:
        B = np.linalg.lstsq(X, Y_dep, rcond=None)[0]
    except:
        return None, None, None
    
    resid = Y_dep - X @ B
    Sigma = (resid.T @ resid) / T_eff
    
    return B, Sigma, resid

def calc_aic(Y, p):
    """VAR(p) AIC 계산"""
    T_total, n = Y.shape
    T_eff = T_total - p
    
    B, Sigma, resid = fit_var(Y, p)
    if B is None:
        return np.inf
    
    log_det = np.log(np.linalg.det(Sigma))
    k = n * (1 + n * p)  # 파라미터 수
    aic = log_det + 2 * k / T_eff
    return aic

# AIC로 최적 시차 탐색 (1~10)
max_p = min(10, T // (n_vars + 10))
aic_values = {}
print(f"  탐색 범위: p=1 ~ {max_p}")

for p in range(1, max_p + 1):
    aic = calc_aic(Y, p)
    aic_values[p] = aic
    print(f"    p={p}: AIC = {aic:.4f}")

optimal_p = min(aic_values, key=aic_values.get)
print(f"\n  ✅ 최적 시차: p = {optimal_p} (AIC = {aic_values[optimal_p]:.4f})")

# 최적 시차로 VAR 적합
B, Sigma, resid = fit_var(Y, optimal_p)
print(f"  계수 행렬 B: {B.shape}")
print(f"  잔차 공분산 Sigma: {Sigma.shape}")

# ============================================================
# 3. FEVD → Spillover Matrix (Diebold-Yilmaz 2012)
# ============================================================
print(f"\n[STEP 3] FEVD (예측오차분산분해) → Spillover Matrix")

def compute_fevd(B, Sigma, p, n, H=10):
    """
    일반화 FEVD (Generalized FEVD, Pesaran-Shin 1998)
    Diebold-Yilmaz (2012) Spillover 방식
    
    B: VAR 계수 (1+n*p, n)
    Sigma: 잔차 공분산 (n, n)
    p: 시차
    n: 변수 수
    H: 예측 기간
    
    Returns: spillover_matrix (n, n) — 정규화된 FEVD
    """
    # ── Companion Form으로 변환 ──
    # VAR(p) → VAR(1) companion
    np_dim = n * p
    
    # A 행렬: companion form 계수
    A = np.zeros((np_dim, np_dim))
    
    # B에서 상수항 제외한 계수 추출
    B_coef = B[1:]  # (n*p, n) — 각 시차별 계수
    
    # 상단 n행: VAR 계수
    for lag in range(p):
        A[:n, lag * n:(lag + 1) * n] = B_coef[lag * n:(lag + 1) * n].T
    
    # 하단: 항등행렬 (companion)
    if p > 1:
        A[n:, :n * (p - 1)] = np.eye(n * (p - 1))
    
    # ── 직교화된 IRF (Cholesky) 대신 일반화 FEVD 사용 ──
    # Generalized FEVD는 순서 불변
    
    sigma_diag = np.diag(Sigma)
    
    # MA 계수 계산: Ψ_h
    Psi = np.zeros((H + 1, n, n))
    Psi[0] = np.eye(n)
    
    # Companion form의 A^h에서 상단 n×n 블록 추출
    A_power = np.eye(np_dim)
    for h in range(1, H + 1):
        A_power = A_power @ A
        Psi[h] = A_power[:n, :n]
    
    # ── 일반화 FEVD 계산 ──
    # θ_{ij}(H) = σ_{jj}^{-1} Σ_{h=0}^{H} (e_i' Ψ_h Σ e_j)^2
    #             / Σ_{h=0}^{H} (e_i' Ψ_h Σ Ψ_h' e_i)
    
    theta = np.zeros((n, n))
    
    for i in range(n):
        # 분모: i의 총 MSFE
        denom = 0
        for h in range(H + 1):
            denom += Psi[h][i, :] @ Sigma @ Psi[h][i, :]
        
        for j in range(n):
            # 분자: j의 충격이 i에 미치는 기여
            numer = 0
            for h in range(H + 1):
                numer += (Psi[h][i, :] @ Sigma[:, j]) ** 2
            
            theta[i, j] = (1 / sigma_diag[j]) * numer / denom if denom > 0 else 0
    
    # ── 행 정규화 (각 행의 합 = 100%) ──
    row_sums = theta.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    spillover = theta / row_sums * 100
    
    return spillover

H = 10  # 예측 기간 10일
print(f"  예측 기간 H = {H}일")

spillover = compute_fevd(B, Sigma, optimal_p, n_vars, H)
print(f"  Spillover Matrix: {spillover.shape}")

# ── Diebold-Yilmaz 총 spillover 지수 ──
total_spillover = (spillover.sum() - np.trace(spillover)) / spillover.sum() * 100
print(f"\n  📊 Total Spillover Index: {total_spillover:.2f}%")

# ── 삼성전자 행/열 분석 ──
samsung_row = spillover[samsung_idx, :]
samsung_col = spillover[:, samsung_idx]

print(f"\n  삼성전자 → 타기업 (전이):")
from_samsung = [(tickers[j], name_map.get(tickers[j], ''), samsung_row[j]) 
                for j in range(n_vars) if j != samsung_idx]
from_samsung.sort(key=lambda x: -x[2])
for ticker, name, val in from_samsung[:10]:
    print(f"    → {name:16s} ({ticker:8s}): {val:.2f}%")

print(f"\n  타기업 → 삼성전자 (수신):")
to_samsung = [(tickers[j], name_map.get(tickers[j], ''), samsung_col[j])
              for j in range(n_vars) if j != samsung_idx]
to_samsung.sort(key=lambda x: -x[2])
for ticker, name, val in to_samsung[:10]:
    print(f"    {name:16s} ({ticker:8s}) → 삼성: {val:.2f}%")

# ============================================================
# 4. CSV 저장
# ============================================================
print(f"\n[STEP 4] CSV 저장")

# 라벨 생성 (티커_이름)
labels = []
for t in tickers:
    name = name_map.get(t, t)
    if len(name) > 8:
        name = name[:8]
    labels.append(f"{name}")

spill_df = pd.DataFrame(spillover, index=labels, columns=labels)
spill_df.to_csv('spillover_matrix.csv', encoding='utf-8-sig')
print(f"  spillover_matrix.csv 저장 완료")

# ADF 결과도 저장
adf_df.to_csv('adf_results.csv', index=False, encoding='utf-8-sig')

# ============================================================
# 5. 히트맵 시각화
# ============================================================
print(f"\n[STEP 5] 히트맵 시각화")

fig, ax = plt.subplots(figsize=(20, 18))

# 대각선(자기 자신) 마스크
mask = np.eye(n_vars, dtype=bool)

# 히트맵
sns.heatmap(
    spill_df,
    mask=mask,
    cmap='YlOrRd',
    center=None,
    vmin=0,
    vmax=np.percentile(spillover[~mask], 95),
    annot=True,
    fmt='.1f',
    annot_kws={'size': 5.5},
    linewidths=0.3,
    linecolor='white',
    cbar_kws={'label': 'Spillover (%)', 'shrink': 0.8},
    ax=ax,
    square=True,
)

# 삼성전자 행/열 강조
samsung_label_idx = labels.index(name_map.get('005930', '삼성전자')[:8])

# 삼성전자 행 하이라이트 (테두리)
ax.add_patch(plt.Rectangle(
    (0, samsung_label_idx), n_vars, 1,
    fill=False, edgecolor='blue', linewidth=3, clip_on=False
))
# 삼성전자 열 하이라이트
ax.add_patch(plt.Rectangle(
    (samsung_label_idx, 0), 1, n_vars,
    fill=False, edgecolor='red', linewidth=3, clip_on=False
))

ax.set_title(
    f'Spillover Matrix (Diebold-Yilmaz GFEVD)\n'
    f'VAR({optimal_p}), H={H}, Total Spillover = {total_spillover:.1f}%\n'
    f'Period: {returns.index.min().strftime("%Y-%m-%d")} ~ {returns.index.max().strftime("%Y-%m-%d")} ({len(returns)} days)',
    fontsize=14, fontweight='bold', pad=20
)
ax.set_ylabel('FROM (shock source) →', fontsize=11)
ax.set_xlabel('→ TO (shock receiver)', fontsize=11)

# y축 라벨 색상: 삼성전자 강조
ytick_labels = ax.get_yticklabels()
xtick_labels = ax.get_xticklabels()
for label in ytick_labels:
    if '삼성전자' in label.get_text():
        label.set_color('blue')
        label.set_fontweight('bold')
for label in xtick_labels:
    if '삼성전자' in label.get_text():
        label.set_color('red')
        label.set_fontweight('bold')

# 범례 추가
ax.text(0.01, -0.06,
    'Blue border = Samsung row (shocks FROM Samsung) | Red border = Samsung col (shocks TO Samsung)',
    transform=ax.transAxes, fontsize=9, color='gray')

plt.tight_layout()
plt.savefig('spillover_heatmap.png', dpi=200, bbox_inches='tight')
print(f"  spillover_heatmap.png 저장 완료")

# ── 삼성전자 전용 바 차트 ──
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# 삼성 → 타기업
from_data = [(name_map.get(tickers[j], tickers[j]), spillover[samsung_idx, j])
             for j in range(n_vars) if j != samsung_idx]
from_data.sort(key=lambda x: -x[1])
names_from, vals_from = zip(*from_data)

bars1 = ax1.barh(range(len(names_from)), vals_from, color='steelblue', edgecolor='white')
ax1.set_yticks(range(len(names_from)))
ax1.set_yticklabels(names_from, fontsize=8)
ax1.invert_yaxis()
ax1.set_xlabel('Spillover (%)')
ax1.set_title('삼성전자 → 타기업 (Shock Transmission)', fontsize=13, fontweight='bold')
for bar, val in zip(bars1, vals_from):
    ax1.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}%', va='center', fontsize=7)

# 타기업 → 삼성
to_data = [(name_map.get(tickers[j], tickers[j]), spillover[j, samsung_idx])
           for j in range(n_vars) if j != samsung_idx]
to_data.sort(key=lambda x: -x[1])
names_to, vals_to = zip(*to_data)

bars2 = ax2.barh(range(len(names_to)), vals_to, color='indianred', edgecolor='white')
ax2.set_yticks(range(len(names_to)))
ax2.set_yticklabels(names_to, fontsize=8)
ax2.invert_yaxis()
ax2.set_xlabel('Spillover (%)')
ax2.set_title('타기업 → 삼성전자 (Shock Reception)', fontsize=13, fontweight='bold')
for bar, val in zip(bars2, vals_to):
    ax2.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}%', va='center', fontsize=7)

plt.suptitle(f'Samsung Electronics Spillover Analysis (VAR({optimal_p}), H={H})',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('spillover_samsung_detail.png', dpi=200, bbox_inches='tight')
print(f"  spillover_samsung_detail.png 저장 완료")

# ============================================================
# 최종 요약
# ============================================================
print(f"\n{'='*70}")
print(f"  최종 요약")
print(f"{'='*70}")
print(f"  분석 기간: {returns.index.min().strftime('%Y-%m-%d')} ~ {returns.index.max().strftime('%Y-%m-%d')}")
print(f"  관측치: {len(returns)}일")
print(f"  기업 수: {n_vars}개")
print(f"  ADF 정상성: {stationary_count}/{n_vars}개 통과")
print(f"  VAR 최적 시차: p = {optimal_p}")
print(f"  Total Spillover Index: {total_spillover:.2f}%")
print(f"\n  삼성전자 전이 요약:")
samsung_to_others = spillover[samsung_idx, :].sum() - spillover[samsung_idx, samsung_idx]
others_to_samsung = spillover[:, samsung_idx].sum() - spillover[samsung_idx, samsung_idx]
print(f"    삼성→타기업 총합: {samsung_to_others:.1f}%")
print(f"    타기업→삼성 총합: {others_to_samsung:.1f}%")
print(f"    순전이(Net): {samsung_to_others - others_to_samsung:.1f}%")
print(f"\n  출력 파일:")
print(f"    spillover_matrix.csv")
print(f"    spillover_heatmap.png")
print(f"    spillover_samsung_detail.png")
print(f"    adf_results.csv")
print(f"{'='*70}")
