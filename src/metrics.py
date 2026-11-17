import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

def compute_bootstrap_spearman(x, y, n_boot=1000, ci=95, seed=42):
    """
    Computes Spearman rank correlation and 95% bootstrap confidence intervals.
    Returns: (r_point, p_value, ci_low, ci_high)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    r_point, p_val = stats.spearmanr(x, y)

    rng = np.random.RandomState(seed)
    n = len(x)
    boot_rs = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        # guard against zero variance
        if np.std(x[idx]) > 0 and np.std(y[idx]) > 0:
            rb, _ = stats.spearmanr(x[idx], y[idx])
            if not np.isnan(rb):
                boot_rs.append(rb)

    if boot_rs:
        low_pct = (100 - ci) / 2.0
        high_pct = 100 - low_pct
        ci_low, ci_high = np.percentile(boot_rs, [low_pct, high_pct])
    else:
        ci_low, ci_high = np.nan, np.nan

    return float(r_point), float(p_val), float(ci_low), float(ci_high)

def compute_regression_metrics(y_true, y_pred):
    """Returns dictionary with MAE and RMSE."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred))
    }

def compute_tertiles(delta_series, q=3):
    """Computes quantile categories for search sensitivity."""
    return pd.qcut(delta_series, q=q, labels=["Low", "Medium", "High"])
