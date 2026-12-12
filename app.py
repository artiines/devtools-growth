"""DevTools & SaaS Growth Hub — 4-in-1 Python (Polars + Streamlit) & Rust (PyO3) Portfolio App."""

from __future__ import annotations

import polars as pl
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_pipeline import build_saas_telemetry, fetch_live_oss_signals
from python_engine import (
    RUST_AVAILABLE,
    bayesian_ab_python,
    run_ab_simulation,
    run_mrr_simulation,
    simulate_mrr_python,
)

st.set_page_config(
    page_title="DevTools & SaaS Growth Hub",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_telemetry() -> dict:
    return build_saas_telemetry()


@st.cache_data(ttl=900, show_spinner=False)
def load_live_signals():
    return fetch_live_oss_signals()


data = load_telemetry()
df: pl.DataFrame = data["telemetry"]
cohorts_df: pl.DataFrame = data["cohorts"]
audit: dict = data["cleaning_audit"]

# Compute global baselines for pre-filling the Simulator tab
baseline_conv = float(
    df.select((pl.col("new_paid_customers").sum() / pl.col("activated_users").sum())).item()
)
baseline_churn = float(df.select(pl.col("monthly_churn_rate").mean()).item())
baseline_arpu = float(df.select(pl.col("arpu").mean()).item())
latest_month = df.select(pl.col("month").max()).item()
latest_free_users = float(
    df.filter(pl.col("month") == latest_month).select(pl.col("free_signups").sum()).item()
)

# Sidebar
st.sidebar.title("DevTools Growth Hub")
st.sidebar.caption("4-in-1 Portfolio Project: Story • Live API • KPIs • Rust Simulator")

engine_label = "Rust (`growth_core` PyO3)" if RUST_AVAILABLE else "Pure Python (Fallback)"
st.sidebar.info(f"**Compute Engine:** {engine_label}")
if not RUST_AVAILABLE:
    st.sidebar.caption(
        "Build the Rust extension with `maturin develop --release` to enable native PyO3 acceleration."
    )

st.sidebar.divider()
selected_channels = st.sidebar.multiselect(
    "Acquisition Channels",
    options=sorted(df["channel"].unique().to_list()),
    default=sorted(df["channel"].unique().to_list()),
)
selected_regions = st.sidebar.multiselect(
    "Regions",
    options=sorted(df["region"].unique().to_list()),
    default=sorted(df["region"].unique().to_list()),
)

filtered_df = df.filter(
    pl.col("channel").is_in(selected_channels) & pl.col("region").is_in(selected_regions)
)

# Header
st.title("DevTools & SaaS Growth Intelligence Hub")
st.markdown(
    "Analyzing how open-source ecosystem momentum translates into SaaS activation, retention, and MRR — "
    "powered by **Polars**, **live GitHub/PyPI APIs**, and a **Rust (`PyO3`)** simulation engine."
)

tab_story, tab_live, tab_kpi, tab_sim = st.tabs(
    [
        "1. Case Study & Story",
        "2. Live OSS Tracker",
        "3. KPI & Cohort Dashboard",
        "4. Rust Monte Carlo & A/B Simulator",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: DATA STORYTELLING / CASE STUDY
# ---------------------------------------------------------------------------
with tab_story:
    st.subheader("Research Question: Does Open-Source Adoption Lower CAC and Improve SaaS Retention?")
    st.markdown(
        """
        Developer-focused SaaS companies often debate whether to invest in **open-source (OSS) community growth**
        or **paid acquisition**. Using 18 months of product telemetry (148,920 raw events) paired with live
        ecosystem signals, this case study evaluates conversion efficiency, payback period, and cohort retention
        across channels.
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("GitHub Organic Conv. Rate", "4.4%", "+2.0 pts vs Paid Search")
    c2.metric("GitHub Organic Monthly Churn", "2.8%", "-3.1 pts vs Paid Search")
    c3.metric("Clean Events Analyzed", f"{audit['clean_events_analyzed']:,}", "91.1% of raw stream")

    st.markdown("### Key Findings")
    col_left, col_right = st.columns([3, 2])
    with col_left:
        channel_summary = (
            df.group_by("channel")
            .agg(
                pl.col("mrr_added").sum().alias("Total MRR Added ($)"),
                pl.col("cac_spend").sum().alias("Total CAC Spend ($)"),
                (pl.col("new_paid_customers").sum() / pl.col("activated_users").sum() * 100).alias(
                    "Conv Rate (%)"
                ),
                (pl.col("monthly_churn_rate").mean() * 100).alias("Avg Churn (%)"),
            )
            .with_columns(
                (pl.col("Total MRR Added ($)") / pl.col("Total CAC Spend ($)")).alias(
                    "MRR / CAC Ratio"
                )
            )
            .sort("MRR / CAC Ratio", descending=True)
        )
        fig_story = px.bar(
            channel_summary.to_pandas(),
            x="channel",
            y="MRR / CAC Ratio",
            color="Avg Churn (%)",
            text_auto=".2f",
            title="Channel Efficiency: New MRR Generated per $1 of CAC Spend",
            color_continuous_scale="Teal_r",
        )
        fig_story.update_layout(height=360, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_story, width="stretch")

    with col_right:
        st.markdown("#### Data Cleaning & Methodology")
        st.markdown(
            """
            Before modeling, raw event streams were processed with **Polars**:
            - **Bot & CI Filtering:** Removed automated CI/CD pulls inflating download counts.
            - **Webhook Deduplication:** Eliminated duplicate Stripe/billing webhook events.
            - **Geo Imputation:** Backfilled missing region tags via billing country metadata.
            """
        )
        audit_df = pl.DataFrame(
            {
                "Pipeline Stage": [
                    "Raw Telemetry Events",
                    "CI / Bot Traffic Removed",
                    "Duplicate Webhooks Removed",
                    "Missing Regions Imputed",
                    "Final Clean Events",
                ],
                "Row Count": [
                    audit["raw_events"],
                    -audit["bot_traffic_removed"],
                    -audit["duplicate_webhooks_deduped"],
                    audit["missing_region_imputed"],
                    audit["clean_events_analyzed"],
                ],
            }
        )
        st.dataframe(audit_df.to_pandas(), width="stretch", hide_index=True)

    st.info(
        "**Takeaway:** Shifting 20% of Paid Search budget toward OSS documentation and onboarding activation "
        "yields higher 6-month net retention. Test the exact financial impact in **Tab 4 (Simulator)**."
    )

# ---------------------------------------------------------------------------
# TAB 2: LIVE API DATA TRACKER
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Live Open-Source Ecosystem Signals (GitHub + PyPI APIs)")
    top_l, top_r = st.columns([4, 1])
    with top_r:
        if st.button("Refresh Live API", width="stretch"):
            load_live_signals.clear()

    live_df, live_meta = load_live_signals()
    with top_l:
        st.caption(
            f"Last synced: **{live_meta['fetched_at_utc']}** | "
            f"Live API responses: **{live_meta['live_repos']}/{live_meta['total_repos']}** "
            "(15-minute cache)"
        )

    if live_meta["errors"]:
        st.warning(
            "Some live API calls fell back to cached snapshots (common under unauthenticated GitHub rate limits): "
            + "; ".join(live_meta["errors"])
        )

    st.dataframe(live_df.to_pandas(), width="stretch", hide_index=True)

    c_a, c_b = st.columns(2)
    with c_a:
        fig_stars = px.bar(
            live_df.to_pandas(),
            x="repo",
            y="stars",
            color="source",
            text_auto=True,
            title="GitHub Repository Stars (Live)",
        )
        fig_stars.update_layout(height=340)
        st.plotly_chart(fig_stars, width="stretch")
    with c_b:
        fig_dl = px.bar(
            live_df.to_pandas(),
            x="pypi_package",
            y="monthly_pypi_downloads",
            color="fork_to_star_pct",
            text_auto=".2s",
            title="Monthly PyPI Downloads vs. Fork-to-Star Engagement (%)",
        )
        fig_dl.update_layout(height=340)
        st.plotly_chart(fig_dl, width="stretch")

# ---------------------------------------------------------------------------
# TAB 3: INTERACTIVE KPI & COHORT DASHBOARD
# ---------------------------------------------------------------------------
with tab_kpi:
    st.subheader("Interactive SaaS KPI & Retention Cohort Explorer")

    if filtered_df.is_empty():
        st.warning("Select at least one channel and one region in the sidebar.")
    else:
        total_mrr_added = float(filtered_df["mrr_added"].sum())
        total_oss = int(filtered_df["oss_downloads"].sum())
        total_signups = int(filtered_df["free_signups"].sum())
        total_activated = int(filtered_df["activated_users"].sum())
        total_paid = int(filtered_df["new_paid_customers"].sum())
        avg_conv = total_paid / max(1, total_activated) * 100
        avg_churn = float(filtered_df["monthly_churn_rate"].mean()) * 100

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Cumulative New MRR", f"${total_mrr_added:,.0f}")
        k2.metric("New Paid Customers", f"{total_paid:,}")
        k3.metric("Activated → Paid Conv.", f"{avg_conv:.2f}%")
        k4.metric("Avg Monthly Churn", f"{avg_churn:.2f}%")

        # Monthly MRR trend
        monthly_trend = (
            filtered_df.group_by(["month", "channel"])
            .agg(pl.col("mrr_added").sum().alias("mrr_added"))
            .sort("month")
        )
        fig_mrr = px.area(
            monthly_trend.to_pandas(),
            x="month",
            y="mrr_added",
            color="channel",
            title="Monthly New MRR Added by Channel",
        )
        fig_mrr.update_layout(height=360)
        st.plotly_chart(fig_mrr, width="stretch")

        col_f, col_c = st.columns([2, 3])
        with col_f:
            funnel_fig = go.Figure(
                go.Funnel(
                    y=["OSS Downloads", "Free Signups", "Activated Users", "Paid Customers"],
                    x=[total_oss, total_signups, total_activated, total_paid],
                    textinfo="value+percent previous",
                )
            )
            funnel_fig.update_layout(title="Product-Led Growth Funnel", height=360)
            st.plotly_chart(funnel_fig, width="stretch")

        with col_c:
            cohort_pd = cohorts_df.to_pandas().set_index("cohort")
            heatmap_fig = px.imshow(
                cohort_pd,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale="Blues",
                title="Quarterly Cohort Retention (% Remaining M0–M6)",
            )
            heatmap_fig.update_layout(height=360)
            st.plotly_chart(heatmap_fig, width="stretch")

# ---------------------------------------------------------------------------
# TAB 4: RUST MONTE CARLO & BAYESIAN A/B SIMULATOR
# ---------------------------------------------------------------------------
with tab_sim:
    st.subheader("Monte Carlo MRR & Bayesian A/B Simulator")
    st.caption(
        "Inputs are pre-filled from the dashboard's actual baseline metrics. "
        "Run 100,000+ stochastic paths to quantify uncertainty."
    )

    sim_col1, sim_col2 = st.columns(2)

    with sim_col1:
        st.markdown("#### 1. 12-Month MRR Monte Carlo Forecast")
        trials = st.select_slider("Simulation Trials", options=[10_000, 50_000, 100_000, 250_000], value=50_000)
        months = st.slider("Forecast Horizon (Months)", 6, 24, 12)
        start_free = st.number_input("Current Monthly Free Signups", min_value=500, value=int(latest_free_users), step=500)
        growth_pct = st.slider("Expected Monthly Signup Growth (%)", -5.0, 25.0, 6.0, 0.5)
        conv_pct = st.slider("Activated-to-Paid Conversion (%)", 0.5, 12.0, round(baseline_conv * 100, 2), 0.1)
        churn_pct = st.slider("Monthly Paid Churn (%)", 0.5, 12.0, round(baseline_churn * 100, 2), 0.1)
        arpu_val = st.number_input("Blended ARPU ($)", min_value=10.0, value=round(baseline_arpu, 2), step=5.0)

        mrr_res = run_mrr_simulation(
            trials=trials,
            months=months,
            starting_free_users=float(start_free),
            monthly_user_growth=growth_pct / 100.0,
            free_to_paid_rate=conv_pct / 100.0,
            arpu=float(arpu_val),
            monthly_churn_rate=churn_pct / 100.0,
            seed=42,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("P10 (Conservative)", f"${mrr_res['p10_final_mrr']:,.0f}")
        m2.metric("P50 (Median MRR)", f"${mrr_res['p50_final_mrr']:,.0f}")
        m3.metric("P90 (Upside)", f"${mrr_res['p90_final_mrr']:,.0f}")
        st.caption(f"Executed **{mrr_res['trials']:,} trials** in **{mrr_res['elapsed_ms']:.1f} ms** via `{mrr_res['engine']}`.")

        month_axis = list(range(1, months + 1))
        fan_fig = go.Figure()
        fan_fig.add_trace(go.Scatter(x=month_axis, y=mrr_res["p90_path"], mode="lines", line=dict(width=0), showlegend=False))
        fan_fig.add_trace(
            go.Scatter(
                x=month_axis,
                y=mrr_res["p10_path"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(0, 140, 255, 0.18)",
                line=dict(width=0),
                name="P10–P90 Confidence Band",
            )
        )
        fan_fig.add_trace(
            go.Scatter(
                x=month_axis,
                y=mrr_res["p50_path"],
                mode="lines+markers",
                line=dict(color="#0068c9", width=3),
                name="Median MRR (P50)",
            )
        )
        fan_fig.update_layout(
            title="Projected MRR Fan Chart",
            xaxis_title="Month",
            yaxis_title="MRR ($)",
            height=330,
        )
        st.plotly_chart(fan_fig, width="stretch")

    with sim_col2:
        st.markdown("#### 2. Bayesian A/B Test & Onboarding Experiment")
        vis_a = st.number_input("Control (A) Activated Users", min_value=100, value=5_000, step=100)
        conv_a = st.number_input("Control (A) Paid Conversions", min_value=1, value=int(5_000 * baseline_conv), step=5)
        vis_b = st.number_input("Variant (B) Activated Users", min_value=100, value=5_000, step=100)
        conv_b = st.number_input("Variant (B) Paid Conversions", min_value=1, value=int(5_000 * (baseline_conv + 0.008)), step=5)

        ab_res = run_ab_simulation(
            visitors_a=float(vis_a),
            conversions_a=float(conv_a),
            visitors_b=float(vis_b),
            conversions_b=float(conv_b),
            trials=trials,
            seed=42,
        )

        a1, a2 = st.columns(2)
        a1.metric("P(Variant B > Control A)", f"{ab_res['prob_b_beats_a'] * 100:.1f}%")
        a2.metric("Expected Relative Lift", f"{ab_res['expected_lift_pct']:+.2f}%")
        st.caption(
            f"90% Credible Interval for Lift: **[{ab_res['p05_lift_pct']:+.2f}%, {ab_res['p95_lift_pct']:+.2f}%]** "
            f"| Computed in **{ab_res['elapsed_ms']:.1f} ms** (`{ab_res['engine']}`)"
        )

        st.divider()
        st.markdown("#### 3. Rust (`PyO3`) vs. Pure Python Benchmark")
        if st.button("Run Side-by-Side Benchmark (50,000 Trials)", width="stretch"):
            py_res = simulate_mrr_python(
                trials=50_000,
                months=12,
                starting_free_users=float(start_free),
                monthly_user_growth=growth_pct / 100.0,
                free_to_paid_rate=conv_pct / 100.0,
                arpu=float(arpu_val),
                monthly_churn_rate=churn_pct / 100.0,
                seed=42,
            )
            if RUST_AVAILABLE:
                rs_res = run_mrr_simulation(
                    trials=50_000,
                    months=12,
                    starting_free_users=float(start_free),
                    monthly_user_growth=growth_pct / 100.0,
                    free_to_paid_rate=conv_pct / 100.0,
                    arpu=float(arpu_val),
                    monthly_churn_rate=churn_pct / 100.0,
                    seed=42,
                )
                speedup = py_res["elapsed_ms"] / max(0.01, rs_res["elapsed_ms"])
                st.success(
                    f"**Pure Python:** {py_res['elapsed_ms']:.1f} ms  |  "
                    f"**Rust (`PyO3`):** {rs_res['elapsed_ms']:.1f} ms  |  "
                    f"**Speedup:** {speedup:.1f}x faster"
                )
            else:
                st.warning(
                    f"**Pure Python:** {py_res['elapsed_ms']:.1f} ms. "
                    "Rust (`growth_core`) is not compiled yet—install Rust via `rustup` and run "
                    "`maturin develop --release` to unlock the native Rust benchmark."
                )
