"""Pure-Python Monte Carlo and Bayesian A/B engine with automatic Rust (PyO3) acceleration."""

from __future__ import annotations

import random
import time
from typing import Any

try:
    import growth_core as _rust_core  # Compiled PyO3 module

    RUST_AVAILABLE = True
except ImportError:
    _rust_core = None
    RUST_AVAILABLE = False


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, round((len(sorted_vals) - 1) * p)))
    return sorted_vals[idx]


def simulate_mrr_python(
    trials: int,
    months: int,
    starting_free_users: float,
    monthly_user_growth: float,
    free_to_paid_rate: float,
    arpu: float,
    monthly_churn_rate: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Pure-Python Monte Carlo MRR projection (fallback & benchmark baseline)."""
    start = time.perf_counter()
    rng = random.Random(seed)

    final_mrrs: list[float] = []
    month_buckets: list[list[float]] = [[] for _ in range(months)]

    for _ in range(trials):
        free_users = float(starting_free_users)
        paid_users = float(starting_free_users) * free_to_paid_rate

        for m in range(months):
            growth_shock = max(-0.20, monthly_user_growth + rng.gauss(0.0, 0.03))
            conv_shock = min(0.50, max(0.001, free_to_paid_rate + rng.gauss(0.0, 0.004)))
            churn_shock = min(0.40, max(0.002, monthly_churn_rate + rng.gauss(0.0, 0.006)))

            free_users = max(0.0, free_users * (1.0 + growth_shock))
            new_paid = free_users * conv_shock
            paid_users = max(0.0, paid_users * (1.0 - churn_shock) + new_paid)

            mrr = paid_users * arpu
            month_buckets[m].append(mrr)
            if m == months - 1:
                final_mrrs.append(mrr)

    final_mrrs.sort()
    mean_final = sum(final_mrrs) / max(1, trials)

    p10_path, p50_path, p90_path = [], [], []
    for bucket in month_buckets:
        bucket.sort()
        p10_path.append(_percentile(bucket, 0.10))
        p50_path.append(_percentile(bucket, 0.50))
        p90_path.append(_percentile(bucket, 0.90))

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "engine": "Python (Pure)",
        "trials": trials,
        "elapsed_ms": elapsed_ms,
        "p10_final_mrr": _percentile(final_mrrs, 0.10),
        "p50_final_mrr": _percentile(final_mrrs, 0.50),
        "p90_final_mrr": _percentile(final_mrrs, 0.90),
        "mean_final_mrr": mean_final,
        "p10_path": p10_path,
        "p50_path": p50_path,
        "p90_path": p90_path,
    }


def bayesian_ab_python(
    visitors_a: float,
    conversions_a: float,
    visitors_b: float,
    conversions_b: float,
    trials: int = 100_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Pure-Python Bayesian Beta-Binomial A/B test simulation."""
    start = time.perf_counter()
    rng = random.Random(seed)

    alpha_a = 1.0 + max(0.0, conversions_a)
    beta_a = 1.0 + max(0.0, visitors_a - conversions_a)
    alpha_b = 1.0 + max(0.0, conversions_b)
    beta_b = 1.0 + max(0.0, visitors_b - conversions_b)

    b_wins = 0
    lifts: list[float] = []

    for _ in range(trials):
        rate_a = rng.betavariate(alpha_a, beta_a)
        rate_b = rng.betavariate(alpha_b, beta_b)
        if rate_b > rate_a:
            b_wins += 1
        lift = ((rate_b - rate_a) / rate_a * 100.0) if rate_a > 0 else 0.0
        lifts.append(lift)

    lifts.sort()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "engine": "Python (Pure)",
        "trials": trials,
        "elapsed_ms": elapsed_ms,
        "prob_b_beats_a": b_wins / max(1, trials),
        "expected_lift_pct": sum(lifts) / max(1, trials),
        "p05_lift_pct": _percentile(lifts, 0.05),
        "p95_lift_pct": _percentile(lifts, 0.95),
    }


def run_mrr_simulation(**kwargs: Any) -> dict[str, Any]:
    """Dispatch to Rust (PyO3) when compiled, otherwise use pure Python."""
    if RUST_AVAILABLE and _rust_core is not None:
        return dict(_rust_core.simulate_mrr_monte_carlo(**kwargs))
    return simulate_mrr_python(**kwargs)


def run_ab_simulation(**kwargs: Any) -> dict[str, Any]:
    """Dispatch to Rust (PyO3) when compiled, otherwise use pure Python."""
    if RUST_AVAILABLE and _rust_core is not None:
        return dict(_rust_core.bayesian_ab_test(**kwargs))
    return bayesian_ab_python(**kwargs)
