---
title: DevTools & SaaS Growth Hub
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
---

# DevTools & SaaS Growth Intelligence Hub

A **4-in-1 data analytics & systems portfolio project** combining:
1. **Data Storytelling & Case Study** — Investigates how open-source adoption drives lower CAC and higher SaaS retention, including a raw-to-clean data audit.
2. **Live OSS API Tracker** — Pulls real-time repository and download signals from the **GitHub REST API** and **PyPI Stats API** (with graceful fallback).
3. **Interactive KPI & Cohort Dashboard** — Built with **Polars**, **Plotly**, and **Streamlit** (MRR trends, PLG funnel, quarterly retention heatmap).
4. **Rust-Accelerated Monte Carlo & Bayesian A/B Simulator** — Uses a **Rust (`PyO3` + `maturin`)** native Python extension (`growth_core`) to run 50,000–250,000 stochastic MRR and Bayesian A/B trials in milliseconds, with a live **Python vs. Rust benchmark**.

---

## Quickstart (Python-only mode, runs immediately)

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app automatically falls back to pure Python if the Rust extension hasn't been compiled yet.

---

## Enable Native Rust (`PyO3`) Acceleration

1. Install Rust via [rustup.rs](https://rustup.rs/).
2. Compile and install `growth_core` into your Python environment:
   ```bash
   maturin develop --release
   ```
3. Re-run `streamlit run app.py` and open **Tab 4** to run the **Rust vs. Pure Python** benchmark.

---

## Free Deployment (Docker)

Deploy directly to **Hugging Face Spaces (Docker SDK)**, **Render**, or **Fly.io** using the included `Dockerfile`, which compiles the Rust `PyO3` wheel during the image build and serves the Streamlit app on port `8501`.
