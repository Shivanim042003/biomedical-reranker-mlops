import numpy as np


def paired_bootstrap(scores_a, scores_b, n_boot=1000, seed=0, alpha=0.05):
    """Paired bootstrap of the mean gain of system A over system B.

    scores_a, scores_b: {query_id: score}, same queries in both.
    Returns mean gain, (1 - alpha) confidence interval, and whether the
    interval excludes zero.
    """
    if set(scores_a) != set(scores_b):
        raise ValueError("Systems must be scored on the same queries")
    qids = sorted(scores_a)
    diffs = np.array([scores_a[q] - scores_b[q] for q in qids])
    n = len(diffs)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))  # n_boot resamples of n queries
    boot_means = diffs[idx].mean(axis=1)

    low, high = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean_gain": float(diffs.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "significant": bool(low > 0 or high < 0),
    }
