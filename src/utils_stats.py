# ============================================================
# utils_stats.py  — 통계 신뢰성 유틸리티 (TASK 04 / TASK 06)
#
# 제공 함수:
#   bootstrap_ci(y_true, y_prob)   → AUC / MCC 95% CI (부트스트래핑)
#   wilcoxon_test(deltas)          → 엣지 기여 delta_mcc 단측 Wilcoxon 검정
#   format_ci(mean, lo, hi)        → "0.6453 [95% CI: 0.55~0.74]" 포맷
# ============================================================

from __future__ import annotations

import warnings
import numpy as np

warnings.filterwarnings("ignore")


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """
    부트스트래핑으로 AUC / MCC 95% 신뢰구간 계산.

    Parameters
    ----------
    y_true      : 실제 레이블 (0/1)
    y_prob      : 예측 확률 (0~1)
    n_bootstrap : 리샘플링 횟수 (기본 1000)
    alpha       : 유의수준 (기본 0.05 → 95% CI)
    seed        : 재현성용 랜덤 시드

    Returns
    -------
    dict with keys:
        auc_mean, auc_lo, auc_hi
        mcc_mean, mcc_lo, mcc_hi
        n_valid   (부트 중 양 클래스 모두 존재한 유효 샘플 수)
    """
    from sklearn.metrics import roc_auc_score, matthews_corrcoef
    from sklearn.utils import resample

    rng = np.random.default_rng(seed)
    aucs, mccs = [], []
    n = len(y_true)

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        yt  = y_true[idx]
        yp  = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            aucs.append(float(roc_auc_score(yt, yp)))
            yhat = (yp > 0.5).astype(int)
            mccs.append(float(matthews_corrcoef(yt, yhat)))
        except Exception:
            continue

    if not aucs:
        return {
            "auc_mean": float("nan"), "auc_lo": float("nan"), "auc_hi": float("nan"),
            "mcc_mean": float("nan"), "mcc_lo": float("nan"), "mcc_hi": float("nan"),
            "n_valid": 0,
        }

    lo, hi = alpha / 2, 1 - alpha / 2
    return {
        "auc_mean": float(np.mean(aucs)),
        "auc_lo":   float(np.percentile(aucs, lo * 100)),
        "auc_hi":   float(np.percentile(aucs, hi * 100)),
        "mcc_mean": float(np.mean(mccs)),
        "mcc_lo":   float(np.percentile(mccs, lo * 100)),
        "mcc_hi":   float(np.percentile(mccs, hi * 100)),
        "n_valid":  len(aucs),
    }


def wilcoxon_test(deltas: list[float] | np.ndarray) -> dict:
    """
    Robustness delta_mcc 목록에 대한 단측 Wilcoxon 부호순위 검정.

    H0: median(delta_mcc) <= 0  (엣지 기여 없음)
    H1: median(delta_mcc) >  0  (엣지 기여 양(+))

    Returns
    -------
    dict with keys:
        statistic, p_value, significant (p < 0.05), n_samples, median_delta
    """
    from scipy import stats

    d = np.array(deltas, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)

    if n < 4:
        return {
            "statistic": float("nan"), "p_value": float("nan"),
            "significant": False, "n_samples": n,
            "median_delta": float(np.median(d)) if n > 0 else float("nan"),
            "note": "샘플 부족 (n < 4) — 검정 불가",
        }

    try:
        stat, p_two = stats.wilcoxon(d, alternative="two-sided")
        # 단측 p-value: median > 0 방향
        median_d = float(np.median(d))
        p_one    = p_two / 2 if median_d > 0 else 1.0 - p_two / 2
    except Exception as e:
        return {
            "statistic": float("nan"), "p_value": float("nan"),
            "significant": False, "n_samples": n,
            "median_delta": float(np.median(d)) if n > 0 else float("nan"),
            "note": str(e),
        }

    return {
        "statistic":     float(stat),
        "p_value":       round(float(p_one), 6),
        "significant":   bool(p_one < 0.05),
        "n_samples":     n,
        "median_delta":  round(median_d, 4),
        "mean_delta":    round(float(np.mean(d)), 4),
        "note": ("엣지 기여 유의" if p_one < 0.05 else "엣지 기여 유의하지 않음"),
    }


def format_ci(mean: float, lo: float, hi: float, decimals: int = 4) -> str:
    """AUC/MCC 신뢰구간 포맷 문자열 반환. 예: '0.6453 [95% CI: 0.55~0.74]'"""
    fmt = f".{decimals}f"
    return f"{mean:{fmt}} [95% CI: {lo:{fmt}}~{hi:{fmt}}]"