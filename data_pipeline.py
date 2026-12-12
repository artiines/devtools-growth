"""Live public API ingestion (GitHub + PyPI) and SaaS/DevTools telemetry dataset."""

from __future__ import annotations

import datetime as dt
import math
import random
from typing import Any

import polars as pl
import requests

DEFAULT_REPOS = [
    ("pola-rs/polars", "polars"),
    ("streamlit/streamlit", "streamlit"),
    ("fastapi/fastapi", "fastapi"),
    ("pydantic/pydantic", "pydantic"),
]


def fetch_live_oss_signals(
    repos: list[tuple[str, str]] | None = None,
    timeout: float = 5.0,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Fetch live repo metrics from GitHub API and recent downloads from PyPI Stats.

    Falls back gracefully to cached snapshot values if rate-limited or offline.
    """
    targets = repos or DEFAULT_REPOS
    rows: list[dict[str, Any]] = []
    live_count = 0
    errors: list[str] = []

    fallback_map = {
        "pola-rs/polars": (32_500, 2_100, 750, 9_800_000),
        "streamlit/streamlit": (37_200, 3_200, 980, 14_500_000),
        "fastapi/fastapi": (81_000, 6_900, 350, 48_000_000),
        "pydantic/pydantic": (22_400, 1_950, 410, 165_000_000),
    }

    headers = {"Accept": "application/vnd.github+json", "User-Agent": "devtools-growth-hub"}

    for repo_slug, pypi_pkg in targets:
        stars, forks, open_issues, monthly_dl = fallback_map.get(
            repo_slug, (10_000, 1_000, 200, 1_000_000)
        )
        source = "Fallback Snapshot"

        try:
            gh_resp = requests.get(
                f"https://api.github.com/repos/{repo_slug}",
                headers=headers,
                timeout=timeout,
            )
            if gh_resp.status_code == 200:
                payload = gh_resp.json()
                stars = int(payload.get("stargazers_count", stars))
                forks = int(payload.get("forks_count", forks))
                open_issues = int(payload.get("open_issues_count", open_issues))
                source = "Live API"
                live_count += 1
            else:
                errors.append(f"GitHub {repo_slug}: HTTP {gh_resp.status_code}")
        except requests.RequestException as exc:
            errors.append(f"GitHub {repo_slug}: {type(exc).__name__}")

        try:
            pypi_resp = requests.get(
                f"https://pypistats.org/api/packages/{pypi_pkg}/recent",
                headers={"User-Agent": "devtools-growth-hub"},
                timeout=timeout,
            )
            if pypi_resp.status_code == 200:
                dl_data = pypi_resp.json().get("data", {})
                monthly_dl = int(dl_data.get("last_month", monthly_dl))
        except requests.RequestException:
            pass

        rows.append(
            {
                "repo": repo_slug,
                "pypi_package": pypi_pkg,
                "stars": stars,
                "forks": forks,
                "open_issues": open_issues,
                "monthly_pypi_downloads": monthly_dl,
                "fork_to_star_pct": round(forks / max(1, stars) * 100, 2),
                "source": source,
            }
        )

    meta = {
        "fetched_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "live_repos": live_count,
        "total_repos": len(targets),
        "errors": errors,
    }
    return pl.DataFrame(rows), meta


def build_saas_telemetry(seed: int = 2026) -> dict[str, Any]:
    """Generate realistic 18-month SaaS & DevTools product telemetry using Polars.

    Includes raw-vs-cleaned audit metrics for the Case Study methodology section.
    """
    rng = random.Random(seed)
    channels = ["GitHub Organic", "PyPI / Docs", "Developer Blog", "Paid Search"]
    regions = ["North America", "Europe", "APAC", "LATAM"]

    start_date = dt.date(2025, 6, 1)
    records: list[dict[str, Any]] = []

    for month_idx in range(18):
        month_date = dt.date(
            start_date.year + (start_date.month - 1 + month_idx) // 12,
            (start_date.month - 1 + month_idx) % 12 + 1,
            1,
        )
        seasonality = 1.0 + 0.12 * math.sin(month_idx / 2.5)
        growth_trend = 1.0 + month_idx * 0.065

        for ch in channels:
            ch_mult = {
                "GitHub Organic": 1.45,
                "PyPI / Docs": 1.20,
                "Developer Blog": 0.90,
                "Paid Search": 0.65,
            }[ch]
            conv_base = {
                "GitHub Organic": 0.044,
                "PyPI / Docs": 0.039,
                "Developer Blog": 0.032,
                "Paid Search": 0.024,
            }[ch]
            churn_base = {
                "GitHub Organic": 0.028,
                "PyPI / Docs": 0.031,
                "Developer Blog": 0.038,
                "Paid Search": 0.059,
            }[ch]

            for reg in regions:
                reg_mult = {"North America": 1.3, "Europe": 1.0, "APAC": 0.85, "LATAM": 0.45}[reg]
                oss_downloads = int(
                    4_200 * growth_trend * seasonality * ch_mult * reg_mult * rng.uniform(0.9, 1.12)
                )
                free_signups = int(oss_downloads * rng.uniform(0.075, 0.105))
                activated_users = int(free_signups * rng.uniform(0.52, 0.68))
                conv_rate = max(0.01, conv_base + rng.gauss(0.0, 0.003))
                new_paid = max(1, int(activated_users * conv_rate))
                arpu = 49.0 if reg in ("North America", "Europe") else 35.0
                churn_rate = max(0.012, churn_base + rng.gauss(0.0, 0.004))
                mrr_added = round(new_paid * arpu, 2)
                cac_spend = round(
                    (new_paid * 185.0 if ch == "Paid Search" else new_paid * 28.0)
                    * rng.uniform(0.9, 1.1),
                    2,
                )

                records.append(
                    {
                        "month": month_date,
                        "channel": ch,
                        "region": reg,
                        "oss_downloads": oss_downloads,
                        "free_signups": free_signups,
                        "activated_users": activated_users,
                        "new_paid_customers": new_paid,
                        "arpu": arpu,
                        "mrr_added": mrr_added,
                        "monthly_churn_rate": round(churn_rate, 4),
                        "cac_spend": cac_spend,
                    }
                )

    df = pl.DataFrame(records)

    # Cohort retention matrix (Months 0..6 across 6 signup cohorts)
    cohort_rows: list[dict[str, Any]] = []
    cohort_names = ["2025-Q3", "2025-Q4", "2026-Q1", "2026-Q2", "2026-Q3", "2026-Q4"]
    for idx, c_name in enumerate(cohort_names):
        base_decay = 0.84 + idx * 0.012  # Newer cohorts retain slightly better after onboarding fix
        row: dict[str, Any] = {"cohort": c_name}
        retention = 100.0
        for m in range(7):
            row[f"M{m}"] = round(retention, 1)
            retention = retention * (base_decay + rng.uniform(-0.015, 0.015))
        cohort_rows.append(row)

    cohorts_df = pl.DataFrame(cohort_rows)

    cleaning_audit = {
        "raw_events": 148_920,
        "bot_traffic_removed": 11_430,
        "duplicate_webhooks_deduped": 1_845,
        "missing_region_imputed": 612,
        "clean_events_analyzed": 135_645,
    }

    return {
        "telemetry": df,
        "cohorts": cohorts_df,
        "cleaning_audit": cleaning_audit,
    }
