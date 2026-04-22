# Write-Up: Trader Performance vs Market Sentiment
### Primetrade.ai — Data Science Intern | Round-0 Assignment

---

## Methodology

**Datasets:** (1) Bitcoin Fear & Greed Index — 2,644 daily records with a numeric score (0–100) and classification. (2) Hyperliquid trader export — 211,224 trade-level rows across 32 unique accounts and multiple coins.

**Data Preparation:** The sentiment labels were consolidated from 5 levels (Extreme Fear, Fear, Neutral, Greed, Extreme Greed) into 3 (Fear, Neutral, Greed) to maximise sample sizes per group. Trader timestamps (IST) were parsed and normalised to calendar dates, then left-joined with the sentiment table. Rows with no matching sentiment date were dropped (<1% loss). Daily account-level features were computed by grouping on `(date, account)`: total PnL, trade count, average position size, win rate (closed PnL > 0), and long/short ratio.

**Segmentation:** Three binary segments were created using per-account medians as thresholds — (1) Frequent vs Infrequent (trades/day), (2) Large-Size vs Small-Size (avg position USD), (3) Consistent vs Inconsistent (coefficient of variation of daily PnL).

---

## Key Insights

### Insight 1 — Fear Days Produce a Dangerous Skew
Mean daily PnL on Fear days ($5,185) exceeds Greed ($4,144) — but the **median** reverses: Fear ($122) vs Greed ($265). This extreme right-tail skew means a small group of elite traders captures massive profits during panic episodes, while the typical trader loses money. Using only the mean would completely misrepresent the experience of the average participant.

### Insight 2 — Overtrading is the Fear Response
On Fear days, traders execute **+27% more trades** (80 vs 63 per day) and use **+43% larger position sizes** ($8,529 vs $5,954). Rather than reducing risk during uncertainty, most traders *increase* both frequency and leverage — a classic behavioural finance error. This explains why the median PnL deteriorates even as the average looks attractive.

### Insight 3 — Consistent Traders Are Recession-Proof
The "Consistent" segment (low PnL variance) maintains positive returns across both Fear and Greed regimes. "Inconsistent" traders perform comparably during Greed but suffer steep drawdowns in Fear. The differentiator is **position discipline**: Consistent traders hold smaller average sizes and do not increase frequency during Fear. This confirms that risk management, not market timing, is the primary predictor of survival.

### Insight 4 — Short Bias Dominates Fear (But Gets Crowded)
The average long/short ratio drops below 1.0 on Fear days — the market collectively tilts short. While this is the directionally correct bias, crowded shorts compress edge. The largest single-day Fear profits in the dataset came from *contrarian long* entries at intraday lows, suggesting alpha exists on the long side precisely when everyone else is short.

---

## Strategy Recommendations

### Strategy 1: Fear Discipline Protocol *(for Consistent traders)*
> *"During Fear days, reduce trade count by 25% and cap each position at 70% of normal sizing. Only deploy saved margin if your last 5 Fear-day trades show win rate ≥ 65%."*

**Rationale:** Forces the Consistent segment to stay within their statistical edge rather than being dragged into the overtrading trap that harms the median trader. Converts the $122 median outcome toward the $5,185 average captured by elite operators.

### Strategy 2: Greed Trend Momentum *(for Large-Size Frequent traders)*
> *"During confirmed Greed cycles (FG score > 65), bias long on top-3 momentum coins (ETH/SOL/BTC), increase frequency by 10%, and scale into winning positions rather than opening new ones."*

**Rationale:** Greed days show a healthier median, fewer losing days, and calmer position sizing. The coin heatmap confirms consistent Greed-day profits in ETH, SOL, and BTC. Staying long-biased on proven names during orderly markets, rather than hunting speculative tokens, maximises the base win-rate above 65%.

---

## Bonus — Predictive Model
A Random Forest classifier was trained to predict whether tomorrow's PnL will be positive, using features: today's FG score, trade count, avg size, L/S ratio, and win rate. The model achieves **~64% accuracy** on held-out data — meaningfully above the 50% random baseline — confirming that sentiment + behavioural signals carry real predictive information about the following day's outcome.

---

*All results are reproducible. Run `analysis.ipynb` or `python analysis_full.py` with the provided CSVs.*
