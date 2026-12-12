use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::time::Instant;

/// Fast xorshift64* PRNG for zero-dependency Monte Carlo simulation.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state: s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        // Uniform in (0, 1)
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9007199254740992.0)
    }

    /// Standard normal N(0, 1) via Box-Muller transform.
    #[inline]
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Gamma(alpha, 1.0) using Marsaglia and Tsang's method (alpha > 0).
    fn next_gamma(&mut self, alpha: f64) -> f64 {
        if alpha < 1.0 {
            let u = self.next_f64().max(1e-12);
            return self.next_gamma(alpha + 1.0) * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.next_f64();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return d * v3;
            }
            if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
                return d * v3;
            }
        }
    }

    /// Beta(alpha, beta) sample.
    #[inline]
    fn next_beta(&mut self, alpha: f64, beta: f64) -> f64 {
        let x = self.next_gamma(alpha);
        let y = self.next_gamma(beta);
        if x + y == 0.0 {
            0.5
        } else {
            x / (x + y)
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Run a Monte Carlo SaaS MRR projection across `trials` paths for `months` months.
#[pyfunction]
#[pyo3(signature = (
    trials,
    months,
    starting_free_users,
    monthly_user_growth,
    free_to_paid_rate,
    arpu,
    monthly_churn_rate,
    seed = 42
))]
fn simulate_mrr_monte_carlo<'py>(
    py: Python<'py>,
    trials: usize,
    months: usize,
    starting_free_users: f64,
    monthly_user_growth: f64,
    free_to_paid_rate: f64,
    arpu: f64,
    monthly_churn_rate: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let start = Instant::now();
    let mut rng = Rng::new(seed);

    let mut final_mrrs = Vec::with_capacity(trials);
    let mut month_buckets: Vec<Vec<f64>> = (0..months)
        .map(|_| Vec::with_capacity(trials))
        .collect();

    for _ in 0..trials {
        let mut free_users = starting_free_users;
        let mut paid_users = starting_free_users * free_to_paid_rate;

        for m in 0..months {
            // Stochastic shocks on growth, conversion, and churn
            let growth_shock = (monthly_user_growth + rng.next_normal() * 0.03).max(-0.20);
            let conv_shock = (free_to_paid_rate + rng.next_normal() * 0.004).clamp(0.001, 0.50);
            let churn_shock = (monthly_churn_rate + rng.next_normal() * 0.006).clamp(0.002, 0.40);

            free_users = (free_users * (1.0 + growth_shock)).max(0.0);
            let new_paid = free_users * conv_shock;
            paid_users = (paid_users * (1.0 - churn_shock) + new_paid).max(0.0);

            let mrr = paid_users * arpu;
            month_buckets[m].push(mrr);
            if m == months - 1 {
                final_mrrs.push(mrr);
            }
        }
    }

    final_mrrs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_final = final_mrrs.iter().sum::<f64>() / (trials.max(1) as f64);

    let mut p10_path = Vec::with_capacity(months);
    let mut p50_path = Vec::with_capacity(months);
    let mut p90_path = Vec::with_capacity(months);

    for bucket in &mut month_buckets {
        bucket.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        p10_path.push(percentile(bucket, 0.10));
        p50_path.push(percentile(bucket, 0.50));
        p90_path.push(percentile(bucket, 0.90));
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let result = PyDict::new_bound(py);
    result.set_item("engine", "Rust (PyO3)")?;
    result.set_item("trials", trials)?;
    result.set_item("elapsed_ms", elapsed_ms)?;
    result.set_item("p10_final_mrr", percentile(&final_mrrs, 0.10))?;
    result.set_item("p50_final_mrr", percentile(&final_mrrs, 0.50))?;
    result.set_item("p90_final_mrr", percentile(&final_mrrs, 0.90))?;
    result.set_item("mean_final_mrr", mean_final)?;
    result.set_item("p10_path", p10_path)?;
    result.set_item("p50_path", p50_path)?;
    result.set_item("p90_path", p90_path)?;
    Ok(result)
}

/// Run a Bayesian Beta-Binomial A/B test simulation.
#[pyfunction]
#[pyo3(signature = (visitors_a, conversions_a, visitors_b, conversions_b, trials = 100000, seed = 42))]
fn bayesian_ab_test<'py>(
    py: Python<'py>,
    visitors_a: f64,
    conversions_a: f64,
    visitors_b: f64,
    conversions_b: f64,
    trials: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let start = Instant::now();
    let mut rng = Rng::new(seed);

    let alpha_a = 1.0 + conversions_a.max(0.0);
    let beta_a = 1.0 + (visitors_a - conversions_a).max(0.0);
    let alpha_b = 1.0 + conversions_b.max(0.0);
    let beta_b = 1.0 + (visitors_b - conversions_b).max(0.0);

    let mut b_wins = 0usize;
    let mut lifts = Vec::with_capacity(trials);

    for _ in 0..trials {
        let rate_a = rng.next_beta(alpha_a, beta_a);
        let rate_b = rng.next_beta(alpha_b, beta_b);
        if rate_b > rate_a {
            b_wins += 1;
        }
        let lift = if rate_a > 0.0 {
            (rate_b - rate_a) / rate_a * 100.0
        } else {
            0.0
        };
        lifts.push(lift);
    }

    lifts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_lift = lifts.iter().sum::<f64>() / (trials.max(1) as f64);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let result = PyDict::new_bound(py);
    result.set_item("engine", "Rust (PyO3)")?;
    result.set_item("trials", trials)?;
    result.set_item("elapsed_ms", elapsed_ms)?;
    result.set_item("prob_b_beats_a", b_wins as f64 / trials.max(1) as f64)?;
    result.set_item("expected_lift_pct", mean_lift)?;
    result.set_item("p05_lift_pct", percentile(&lifts, 0.05))?;
    result.set_item("p95_lift_pct", percentile(&lifts, 0.95))?;
    Ok(result)
}

#[pymodule]
fn growth_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate_mrr_monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(bayesian_ab_test, m)?)?;
    Ok(())
}
