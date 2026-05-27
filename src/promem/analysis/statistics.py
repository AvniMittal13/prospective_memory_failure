"""Statistical tests for ProMem analysis."""

import numpy as np
from math import asin, sqrt
from scipy import stats


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions.

    Args:
        p1: First proportion.
        p2: Second proportion.

    Returns:
        Effect size (positive means p1 > p2).
    """
    return 2 * asin(sqrt(p1)) - 2 * asin(sqrt(p2))


def bootstrap_ci(
    data: np.ndarray,
    statistic=np.mean,
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for a statistic.

    Args:
        data: Array of observations.
        statistic: Function to compute (default: np.mean).
        n_bootstrap: Number of bootstrap resamples.
        ci: Confidence level.
        seed: Random seed.

    Returns:
        (lower, upper) bounds.
    """
    rng = np.random.default_rng(seed)
    boot_stats = []
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=len(data), replace=True)
        boot_stats.append(statistic(sample))
    boot_stats = np.array(boot_stats)
    lower = np.percentile(boot_stats, (1 - ci) / 2 * 100)
    upper = np.percentile(boot_stats, (1 + ci) / 2 * 100)
    return (float(lower), float(upper))


def mcnemar_test(
    paired_before: np.ndarray, paired_after: np.ndarray
) -> float:
    """McNemar's test for paired binary data (C0 vs Cx, same prompts).

    Args:
        paired_before: Binary array of C0 results.
        paired_after: Binary array of Cx results.

    Returns:
        p-value.
    """
    b = np.sum(paired_before & ~paired_after)  # was right, now wrong
    c = np.sum(~paired_before & paired_after)  # was wrong, now right
    if b + c == 0:
        return 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return float(1 - stats.chi2.cdf(chi2, df=1))


def logistic_regression(df):
    """Logistic regression for compliance prediction.

    DV: ifeval_strict (binary)
    Fixed effects: condition (categorical), instruction_id (categorical)

    Returns:
        Fitted logistic regression model.
    """
    import statsmodels.formula.api as smf

    analysis_df = df[df["ifeval_strict"].notna()].copy()
    analysis_df["ifeval_strict"] = analysis_df["ifeval_strict"].astype(int)

    model = smf.logit(
        "ifeval_strict ~ C(condition, Treatment('C0')) + C(instruction_id)",
        data=analysis_df,
    ).fit(disp=False)
    return model
