# Trader Performance vs Market Sentiment  
### Primetrade.ai — Data Science Intern Assignment

---

## Overview
This repository contains a complete analysis of how the **Bitcoin Fear & Greed Index** influences trader behaviour and performance on the **Hyperliquid** decentralised exchange.

The work covers data cleaning, metric engineering, comparative analysis (Fear vs Greed), trader segmentation, insight derivation, actionable strategy recommendations, K-Means clustering of behavioural archetypes, and a Random Forest model predicting next-day profitability.

---

## Repository Structure

```
DataScience/
├── analysis.ipynb          ← Main notebook (complete, reproducible)
├── analysis_full.py        ← Equivalent Python script (headless/CI use)
├── download.py             ← Auto-download datasets from Google Drive
├── sentiment.csv           ← Fear & Greed Index (downloaded)
├── trader_data.csv         ← Hyperliquid trader export (downloaded)
├── README.md               ← This file
├── Writeup.md              ← 1-page summary of methodology & insights
└── charts/                 ← Auto-generated charts and CSV outputs
    ├── chart1_performance.png
    ├── chart2_pnl_distribution.png
    ├── chart3_behavior.png
    ├── chart4_segments.png
    ├── chart5_heatmap.png
    ├── chart6_elbow.png
    ├── chart7_archetypes.png
    ├── chart8_rf_importances.png
    ├── performance_by_sentiment.csv
    ├── daily_metrics.csv
    └── account_segments.csv
```

---

## Setup & How to Run

### 1. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter
```

### 2. Download datasets (if not already present)
```bash
python download.py
```
> Requires `pip install gdown` — downloads both CSVs from Google Drive automatically.

### 3. Run the analysis

**Option A — Jupyter Notebook (recommended for interactive exploration):**
```bash
jupyter notebook analysis.ipynb
```
Run cells top-to-bottom. All charts are saved to `charts/` and displayed inline.

**Option B — Python script (headless, for CI/logging):**
```bash
python analysis_full.py
```
Produces all charts and CSVs in the `charts/` folder.

---

## Key Results at a Glance

| Metric | Fear Days | Greed Days |
|--------|-----------|------------|
| Avg Daily PnL | **$5,185** | $4,144 |
| **Median** Daily PnL | $122 | **$265** |
| Win Rate | 60.9% | 61.5% |
| Avg Trades / Day | **80** | 63 |
| Avg Position Size | **$8,529** | $5,954 |
| % Losing Days | Higher | Lower |

See `Writeup.md` for full insights and strategy recommendations.

---

## Dependencies
| Package | Purpose |
|---------|---------|
| pandas / numpy | Data manipulation |
| matplotlib / seaborn | Visualisation |
| scipy | Statistical tests (Mann-Whitney U) |
| scikit-learn | KMeans clustering, Random Forest |
| gdown | Google Drive download |
| jupyter | Interactive notebook |
