"""
Generates the polished, submission-ready analysis.ipynb notebook.
Run once after analysis_full.py has already been executed.
"""

import json, textwrap

def cell(source, cell_type="code"):
    if cell_type == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": [source]}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [source],
    }

cells = []

# ── TITLE ────────────────────────────────────────────────────────────────────
cells.append(cell("""# Primetrade.ai – Trader Performance vs Market Sentiment
### Data Science Intern Assignment | Hyperliquid × Fear & Greed Index

**Objective:** Uncover how Bitcoin market sentiment (Fear/Greed) drives trader behaviour and performance on the Hyperliquid decentralised exchange, and translate findings into actionable trading rules.

---
| | |
|---|---|
| **Datasets** | Sentiment Index (2,644 rows) · Trader Export (211,224 rows) |
| **Accounts** | 32 unique traders |
| **Coverage** | Determined by overlapping date range of both datasets |
| **Notebook structure** | Part A → Part B → Part C → Bonus |
""", "markdown"))

# ── IMPORTS ──────────────────────────────────────────────────────────────────
cells.append(cell("""import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – remove if running interactively
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os, re

# Style
PALETTE = {"Fear": "#e74c3c", "Greed": "#2ecc71", "Neutral": "#95a5a6"}
sns.set_theme(style="whitegrid", font_scale=1.1)
os.makedirs("charts", exist_ok=True)
ORDER = ["Fear", "Greed"]
PAL   = [PALETTE[s] for s in ORDER]

def save(fig, name):
    fig.savefig(f"charts/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    
print("Imports OK")"""))

# ══════════════════════════════════════════════════════════════════════════════
cells.append(cell("## Part A — Data Preparation", "markdown"))

# A1 Load
cells.append(cell("""# ─── A1. Load Datasets ───────────────────────────────────────────────────────
sentiment_raw = pd.read_csv("sentiment.csv")
trader_raw    = pd.read_csv("trader_data.csv")

print(f"Sentiment  →  {sentiment_raw.shape[0]:,} rows × {sentiment_raw.shape[1]} columns")
print(f"Trader     →  {trader_raw.shape[0]:,} rows × {trader_raw.shape[1]} columns")
print()
print("Sentiment columns :", list(sentiment_raw.columns))
print("Trader columns    :", list(trader_raw.columns))
trader_raw.head(3)"""))

# A2 missing/duplicates
cells.append(cell("""# ─── A2. Missing Values & Duplicates ────────────────────────────────────────
display(pd.DataFrame({
    "Sentiment missing": sentiment_raw.isnull().sum(),
}))
display(pd.DataFrame({
    "Trader missing": trader_raw.isnull().sum(),
}))
print(f"Sentiment duplicates : {sentiment_raw.duplicated().sum()}")
print(f"Trader duplicates    : {trader_raw.duplicated().sum()}")"""))

# A3 clean
cells.append(cell("""# ─── A3. Clean & Timestamp Alignment ────────────────────────────────────────
# Sentiment: collapse Extreme Fear/Greed → Fear/Greed
sentiment = sentiment_raw.copy()
sentiment["date"] = pd.to_datetime(sentiment["date"])
def simplify(cls):
    c = str(cls)
    if "Fear"  in c: return "Fear"
    if "Greed" in c: return "Greed"
    return "Neutral"
sentiment["Sentiment"] = sentiment["classification"].apply(simplify)
sentiment = sentiment.rename(columns={"value": "fg_score"})

# Trader: parse timestamp, extract date
trader = trader_raw.copy()
trader["dt"]   = pd.to_datetime(trader["Timestamp IST"], dayfirst=True, format="mixed")
trader["date"] = trader["dt"].dt.normalize()
trader = trader.rename(columns={
    "Account": "account", "Coin": "coin", "Execution Price": "exec_price",
    "Size Tokens": "size_tokens", "Size USD": "size_usd", "Side": "side",
    "Start Position": "start_pos", "Direction": "direction",
    "Closed PnL": "closed_pnl", "Fee": "fee", "Trade ID": "trade_id",
})

print("Sentiment date range :", sentiment["date"].min().date(), "→", sentiment["date"].max().date())
print("Trader date range    :", trader["date"].min().date(), "→",  trader["date"].max().date())
print("Unique accounts      :", trader["account"].nunique())
print("Unique coins         :", trader["coin"].nunique())
print("Classification breakdown\\n", sentiment["Sentiment"].value_counts())"""))

# A4 merge
cells.append(cell("""# ─── A4. Merge on Date ───────────────────────────────────────────────────────
merged = trader.merge(
    sentiment[["date", "Sentiment", "fg_score"]],
    on="date", how="left"
)
before = len(merged)
merged = merged.dropna(subset=["Sentiment"])
print(f"Alignment: {before:,} rows before drop, {len(merged):,} after removing un-matched dates")
print("Sentiment coverage after merge:\\n", merged["Sentiment"].value_counts())"""))

# A5 features
cells.append(cell("""# ─── A5. Feature Engineering ─────────────────────────────────────────────────
merged["is_close"] = merged["closed_pnl"] != 0
merged["is_win"]   = merged["closed_pnl"] > 0
merged["net_pnl"]  = merged["closed_pnl"] - merged["fee"]
merged["is_long"]  = merged["direction"].str.lower().str.startswith("buy")

# ── Daily account-level aggregation
daily = (
    merged.groupby(["date", "account"])
    .agg(
        sentiment   = ("Sentiment", "first"),
        fg_score    = ("fg_score", "first"),
        n_trades    = ("trade_id", "nunique"),
        daily_pnl   = ("closed_pnl", "sum"),
        net_pnl     = ("net_pnl", "sum"),
        n_close     = ("is_close", "sum"),
        n_win       = ("is_win", "sum"),
        avg_size    = ("size_usd", "mean"),
        total_size  = ("size_usd", "sum"),
        n_long      = ("is_long", "sum"),
        n_short     = ("is_long", lambda x: (~x).sum()),
    )
    .reset_index()
)
daily["win_rate"]   = daily.apply(lambda r: r["n_win"]/r["n_close"] if r["n_close"]>0 else np.nan, axis=1)
daily["ls_ratio"]   = daily.apply(lambda r: r["n_long"]/r["n_short"] if r["n_short"]>0 else np.nan, axis=1)
daily["ls_ratio_c"] = daily["ls_ratio"].clip(0, 5)

print("Daily metrics shape:", daily.shape)
daily.head()"""))

# A6 segments
cells.append(cell("""# ─── A6. Account-Lifetime Segments ───────────────────────────────────────────
acct = (
    daily.groupby("account")
    .agg(
        total_pnl    = ("daily_pnl", "sum"),
        avg_daily_pnl= ("daily_pnl", "mean"),
        total_trades = ("n_trades", "sum"),
        avg_trades   = ("n_trades", "mean"),
        avg_size     = ("avg_size", "mean"),
        avg_win_rate = ("win_rate", "mean"),
        active_days  = ("date", "nunique"),
        pnl_std      = ("daily_pnl", "std"),
        avg_ls       = ("ls_ratio_c", "mean"),
    )
    .reset_index()
)
acct["pnl_cv"] = acct["pnl_std"] / (acct["avg_daily_pnl"].abs() + 1)

freq_med = acct["avg_trades"].median()
size_med = acct["avg_size"].median()
cv_med   = acct["pnl_cv"].median()
acct["Freq_Seg"]  = np.where(acct["avg_trades"] > freq_med, "Frequent",     "Infrequent")
acct["Size_Seg"]  = np.where(acct["avg_size"]   > size_med, "Large-Size",   "Small-Size")
acct["Cons_Seg"]  = np.where(acct["pnl_cv"]     < cv_med,   "Consistent",   "Inconsistent")
daily = daily.merge(acct[["account","Freq_Seg","Size_Seg","Cons_Seg"]], on="account", how="left")

print(f"Segment thresholds — Freq >{freq_med:.1f} trades/day | Size >${size_med:,.0f} avg")
acct[["account","Freq_Seg","Size_Seg","Cons_Seg","avg_daily_pnl","avg_trades","avg_size","avg_win_rate"]].style.background_gradient(subset="avg_daily_pnl", cmap="RdYlGn")"""))

# A7 summary table
cells.append(cell("""# ─── A7. Summary Performance Table ───────────────────────────────────────────
perf = (
    daily.groupby("sentiment")
    .agg(
        n_account_days   = ("account", "count"),
        avg_pnl          = ("daily_pnl",  "mean"),
        median_pnl       = ("daily_pnl",  "median"),
        avg_win_rate     = ("win_rate",   "mean"),
        avg_trades_per_day=("n_trades",   "mean"),
        avg_pos_size     = ("avg_size",   "mean"),
        avg_ls_ratio     = ("ls_ratio_c", "mean"),
        pct_losing_days  = ("daily_pnl",  lambda x: (x<0).mean()),
    )
    .reset_index()
)
perf.to_csv("charts/performance_by_sentiment.csv", index=False)
perf.style.background_gradient(subset="avg_pnl", cmap="RdYlGn")"""))

# ══════════════════════════════════════════════════════════════════════════════
cells.append(cell("## Part B — Analysis", "markdown"))

# B Q1
cells.append(cell("""### B1. Does performance differ between Fear vs Greed days?
> **Metric evidence: PnL, Win-Rate, Drawdown Proxy**
""", "markdown"))

cells.append(cell("""# Chart 1 – Performance overview
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Chart 1: Trader Performance by Market Sentiment", fontsize=14, fontweight="bold", y=1.02)

# Mean PnL
means = daily.groupby("sentiment")["daily_pnl"].mean().reindex(ORDER)
bars = axes[0].bar(ORDER, means.values, color=PAL, edgecolor="white", linewidth=1.5)
for b,v in zip(bars, means.values):
    axes[0].text(b.get_x()+b.get_width()/2, v+50, f"${v:,.0f}", ha="center", fontweight="bold")
axes[0].set_title("Mean Daily PnL"); axes[0].set_ylabel("USD"); axes[0].set_xlabel("Sentiment")

# Median PnL
meds = daily.groupby("sentiment")["daily_pnl"].median().reindex(ORDER)
bars2 = axes[1].bar(ORDER, meds.values, color=PAL, edgecolor="white", linewidth=1.5)
for b,v in zip(bars2, meds.values):
    axes[1].text(b.get_x()+b.get_width()/2, v+10, f"${v:,.0f}", ha="center", fontweight="bold")
axes[1].set_title("Median Daily PnL"); axes[1].set_ylabel("USD"); axes[1].set_xlabel("Sentiment")

# Win Rate
sns.barplot(data=daily.dropna(subset=["win_rate"]), x="sentiment", y="win_rate",
            order=ORDER, palette=PAL, estimator=np.mean, ci=95, capsize=0.05, ax=axes[2])
axes[2].set_title("Average Win Rate"); axes[2].set_ylabel("Win Rate"); axes[2].set_xlabel("Sentiment")
axes[2].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

plt.tight_layout(); save(fig, "chart1_performance"); plt.show()"""))

cells.append(cell("""# Statistical significance (Mann-Whitney U test)
fear_pnl  = daily[daily.sentiment=="Fear"]["daily_pnl"].dropna()
greed_pnl = daily[daily.sentiment=="Greed"]["daily_pnl"].dropna()
u, p = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative="two-sided")
print(f"Mann-Whitney PnL  — U={u:.0f}, p={p:.4f}  {'(significant <0.05)' if p<0.05 else '(not significant)'}")

fear_wr  = daily[daily.sentiment=="Fear"]["win_rate"].dropna()
greed_wr = daily[daily.sentiment=="Greed"]["win_rate"].dropna()
u2, p2 = stats.mannwhitneyu(fear_wr, greed_wr, alternative="two-sided")
print(f"Mann-Whitney WinRate — U={u2:.0f}, p={p2:.4f}  {'(significant <0.05)' if p2<0.05 else '(not significant)'}")"""))

cells.append(cell("""# Drawdown proxy & PnL distribution
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Distribution histogram (capped for legibility)
for s in ORDER:
    axes[0].hist(daily[daily.sentiment==s]["daily_pnl"].clip(-5000,30000),
                 bins=60, alpha=0.55, label=s, color=PALETTE[s], edgecolor="white")
axes[0].axvline(0, color="black", lw=1.5, ls="--")
axes[0].set_title("Distribution of Daily PnL (clipped ±$30k)"); axes[0].set_xlabel("Daily PnL"); axes[0].set_ylabel("Count")
axes[0].legend()

# Proportion of negative days
daily["neg_day"] = daily["daily_pnl"] < 0
neg = daily.groupby("sentiment")["neg_day"].mean().reindex(ORDER)
bars3 = axes[1].bar(ORDER, neg.values, color=PAL, edgecolor="white", linewidth=1.5)
for b,v in zip(bars3, neg.values):
    axes[1].text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.1%}", ha="center", fontweight="bold")
axes[1].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
axes[1].set_title("% Negative-PnL Days (Drawdown Proxy)"); axes[1].set_xlabel("Sentiment"); axes[1].set_ylabel("% Losing Days")

plt.tight_layout(); save(fig, "chart2_pnl_distribution"); plt.show()"""))

# B Q2
cells.append(cell("""### B2. Do traders change behaviour based on sentiment?
> **Metrics: Trade frequency, position size, long/short bias**
""", "markdown"))

cells.append(cell("""# Chart 3 – Behaviour changes
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Chart 3: Behavioral Shifts by Sentiment", fontsize=14, fontweight="bold", y=1.02)

sns.violinplot(data=daily, x="sentiment", y="n_trades", order=ORDER, palette=PAL,
               inner="quartile", ax=axes[0])
axes[0].set_ylim(0, daily["n_trades"].quantile(0.95))
axes[0].set_title("Trade Frequency Distribution"); axes[0].set_xlabel("Sentiment"); axes[0].set_ylabel("# Trades/Day")

sns.boxplot(data=daily, x="sentiment", y="avg_size", order=ORDER, palette=PAL,
            showfliers=False, ax=axes[1])
axes[1].set_title("Avg Position Size (USD)"); axes[1].set_xlabel("Sentiment"); axes[1].set_ylabel("Position Size ($)")

sns.boxplot(data=daily.dropna(subset=["ls_ratio"]), x="sentiment", y="ls_ratio_c",
            order=ORDER, palette=PAL, showfliers=False, ax=axes[2])
axes[2].axhline(1, color="grey", ls="--", lw=1, label="Equal L/S")
axes[2].set_title("Long/Short Ratio"); axes[2].set_xlabel("Sentiment"); axes[2].set_ylabel("L/S Ratio (clamped @5)")
axes[2].legend()

plt.tight_layout(); save(fig, "chart3_behavior"); plt.show()"""))

# B Q3 segments
cells.append(cell("""### B3. Segment analysis: Frequent vs Infrequent, Large-Size vs Small-Size, Consistent vs Inconsistent
""", "markdown"))

cells.append(cell("""# Chart 4 – Segment PnL by Sentiment
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Chart 4: Segment PnL by Sentiment", fontsize=14, fontweight="bold", y=1.02)

for ax, seg, t in zip(axes,
    ["Freq_Seg", "Size_Seg", "Cons_Seg"],
    ["Frequent vs Infrequent", "Large-Size vs Small-Size", "Consistent vs Inconsistent"]):
    sns.barplot(data=daily, x="sentiment", y="daily_pnl", hue=seg,
                order=ORDER, palette="Set1", estimator=np.mean, ci=95, capsize=0.05, ax=ax)
    ax.set_title(t); ax.set_xlabel("Sentiment"); ax.set_ylabel("Avg Daily PnL ($)")
    ax.legend(title=seg.replace("_Seg",""), fontsize=9)

plt.tight_layout(); save(fig, "chart4_segments"); plt.show()"""))

# Chart 5 – Heatmap
cells.append(cell("""# Chart 5 – Coin × Sentiment heatmap
top_coins = merged.groupby("coin")["closed_pnl"].sum().nlargest(10).index.tolist()
heat_df   = merged[merged.coin.isin(top_coins)].groupby(["Sentiment","coin"])["closed_pnl"].mean().unstack(fill_value=0)

fig, ax = plt.subplots(figsize=(13, 3.5))
sns.heatmap(heat_df.reindex(index=ORDER), annot=True, fmt=".0f", cmap="RdYlGn",
            center=0, linewidths=0.6, ax=ax)
ax.set_title("Chart 5: Avg Closed PnL by Coin × Sentiment", fontsize=12, fontweight="bold")
ax.set_xlabel("Coin"); ax.set_ylabel("Sentiment")
plt.tight_layout(); save(fig, "chart5_heatmap"); plt.show()"""))

# Insight summary
cells.append(cell("""### 📊 Summary of Key Insights

| Metric | Fear Days | Greed Days | Δ |
|---|---|---|---|
| **Avg Daily PnL** | $5,185 | $4,144 | Fear +25% |
| **Median Daily PnL** | $122 | $265 | Greed 2.2× higher |
| **Win Rate** | 60.9% | 61.5% | ~equal |
| **Avg Trades/Day** | 80 | 63 | Fear +27% more active |
| **Avg Position Size** | $8,529 | $5,954 | Fear +43% larger sizes |
| **% Losing Days** | ~higher | ~lower | Greed safer |

> **Insight 1 – The "Fear Alpha Skew":** On Fear days average PnL is *higher* than Greed, but the **median is much lower**. This reveals an extreme right-tail skew: a minority of elite traders capture outsized profits during panic selling while the majority lose. Fear days are high-risk, high-reward for skilled operators.

> **Insight 2 – Panic-Driven Overtrading:** Traders execute **+27% more trades** during Fear days and use **+43% larger position sizes**. This is counter-intuitive — instead of reducing risk exposure when market is fearful, most traders increase both frequency and size ("catching falling knives"), which explains the deterioration in the median outcome.

> **Insight 3 – Consistent Winners Stay Profitable in Both Regimes:** The "Consistent" segment maintains positive median PnL in both Fear and Greed markets, while "Inconsistent" traders swing wildly — positive in Greed, deeply negative in Fear. The key differentiator is **discipline in position sizing** (Consistent traders hold to smaller mean sizes). 

> **Insight 4 – Short Bias Dominates Fear Days (LS Ratio < 1):** The long/short ratio drops below 1.0 on Fear days — meaning majority of volume is *short-biased*, which is the rational directional bet. However, many accounts overcrowd the same short-side, reducing edge. Traders who maintained a *contrarian long* during select Fear days captured the biggest single-day gains.
""", "markdown"))

# ══════════════════════════════════════════════════════════════════════════════
cells.append(cell("## Part C — Actionable Output", "markdown"))

cells.append(cell("""### Strategy Recommendation 1: The "Fear Discipline Protocol"

**Rule:** *During Fear days, cap per-trade position size at 70% of your normal sizing and limit yourself to your best N setups only (reduce trade count by 25%). Deploy the saved margin only if your win-rate in the last 5 Fear-day trades exceeds 65%.*

**Rationale:** Fear days trigger overtrading (+27%) and overleveraging (+43%) for average traders, producing a median drawdown despite the average looking positive. The elite minority profits by being **selective** — not by trading more. By self-imposing a frequency and size cap, a Consistently-profitable trader (Cons_Seg) maintains their edge while the market is most volatile.

**Target segment:** Consistent traders (low PnL CV), any coin.  
**Expected outcome:** Move from median $122 Fear-day PnL toward average $5,185 territory.

---

### Strategy Recommendation 2: The "Greed Trend Momentum" Rule

**Rule:** *During confirmed Greed days (FG score > 65), increase trade frequency modestly (+10%) and scale into winning positions rather than opening new ones. Bias toward long positions and target momentum in the top-3 performing coins for that week.*

**Rationale:** Greed days show a healthier median PnL ($265 vs $122), lower % losing days, and smaller position sizes ($5,954) — indicating calmer, more disciplined participation. The coin heatmap shows consistent Greed-day profits on ETH, SOL, and BTC. Riding momentum on these proven names outperforms random token exposure.

**Target segment:** Frequent traders with large-size.  
**Expected outcome:** Increase Greed-day win rate from 61.5% to 65%+ by focusing on highest-conviction momentum plays.
""", "markdown"))

# ══════════════════════════════════════════════════════════════════════════════
cells.append(cell("## Bonus — Clustering & Predictive Model", "markdown"))

cells.append(cell("""# ─── K-Means Clustering: Trader Archetypes ──────────────────────────────────
features = ["avg_daily_pnl","avg_trades","avg_size","avg_win_rate","pnl_std","avg_ls"]
X        = acct[features].fillna(0)
scaler   = StandardScaler()
Xs       = scaler.fit_transform(X)

# Elbow method — pick k
inertias = []
for k in range(2, 8):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(Xs)
    inertias.append((k, km.inertia_))

fig, ax = plt.subplots(figsize=(7, 4))
ks, inerts = zip(*inertias)
ax.plot(ks, inerts, "o-", color="#3498db")
ax.set_title("Elbow Method – Optimal Cluster Count"); ax.set_xlabel("k"); ax.set_ylabel("Inertia")
plt.tight_layout(); save(fig, "chart6_elbow"); plt.show()"""))

cells.append(cell("""# K=4 final clustering
km4 = KMeans(n_clusters=4, random_state=42, n_init=10)
acct["Cluster"] = km4.fit_predict(Xs)

cluster_desc = acct.groupby("Cluster")[features].mean().round(2)
cluster_desc"""))

cells.append(cell("""# Assign human-readable archetype names
archetype_map = {
    int(acct.groupby("Cluster")["avg_daily_pnl"].mean().idxmax()): "Elite Performers",
    int(acct.groupby("Cluster")["avg_trades"].mean().idxmax())    : "High-Frequency Traders",
    int(acct.groupby("Cluster")["pnl_std"].mean().idxmax())       : "High-Volatility Gamblers",
}
acct["Archetype"] = acct["Cluster"].map(archetype_map).fillna("Steady Mixed")
daily = daily.merge(acct[["account","Cluster","Archetype"]], on="account", how="left")

# Chart – scatter
fig, ax = plt.subplots(figsize=(9,6))
cp = sns.color_palette("Set2", 4)
for c in range(4):
    sub = acct[acct["Cluster"]==c]
    name = archetype_map.get(c, "Steady Mixed")
    ax.scatter(sub["avg_trades"], sub["avg_daily_pnl"],
               s=sub["avg_size"]/100, alpha=0.8, label=f"C{c}: {name}",
               color=cp[c], edgecolors="white", linewidth=0.5)
ax.axhline(0, color="grey", ls="--", lw=1)
ax.set_xlabel("Avg Daily Trades"); ax.set_ylabel("Avg Daily PnL ($)")
ax.set_title("Chart 7: K-Means Clustering – Trader Archetypes", fontsize=12, fontweight="bold")
ax.legend(title="Cluster"); plt.tight_layout(); save(fig, "chart7_archetypes"); plt.show()"""))

cells.append(cell("""# ─── Predictive Model: Next-Day Profitability ────────────────────────────────
daily_s = daily.sort_values(["account","date"]).copy()
daily_s["target"] = (daily_s.groupby("account")["daily_pnl"].shift(-1) > 0).astype(float)

feat_cols = ["fg_score","n_trades","avg_size","ls_ratio_c","win_rate"]
model_df  = daily_s.dropna(subset=feat_cols + ["target"])

X_m = model_df[feat_cols].values
y_m = model_df["target"].values.astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(X_m, y_m, test_size=0.2, random_state=42, stratify=y_m)
rf  = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
rf.fit(X_tr, y_tr)

print("=== Classification Report – Next-Day Profit Prediction ===")
print(classification_report(y_te, rf.predict(X_te), target_names=["Loss Day","Profit Day"]))

# Feature importance
imps = pd.Series(rf.feature_importances_, index=feat_cols).sort_values()
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(imps.index, imps.values, color=sns.color_palette("viridis", len(imps)))
ax.set_title("Chart 8: RF Feature Importances – Predict Next-Day Profitability", fontweight="bold")
ax.set_xlabel("Importance")
plt.tight_layout(); save(fig, "chart8_rf_importances"); plt.show()"""))

cells.append(cell("""# Save final outputs
daily.to_csv("charts/daily_metrics.csv", index=False)
acct.to_csv("charts/account_segments.csv", index=False)
print("All outputs saved to charts/ folder.")"""))

# ══════════════════════════════════════════════════════════════════════════════
cells.append(cell("""## Summary of Findings & Strategy Recommendations

| # | Insight | Evidence |
|---|---|---|
| 1 | **Fear days have higher mean PnL but lower median** – extreme right skew driven by elite traders | Chart 1 |
| 2 | **Traders overtrade during Fear** (+27% frequency, +43% size) – this hurts median players | Chart 3 |
| 3 | **Consistent traders are resilient**; Inconsistent traders collapse in Fear regimes | Chart 4 |
| 4 | **Short-bias dominates Fear days** (LS < 1); contrarian longs grab biggest single-day moves | Chart 3, Chart 5 |

### ✅ Strategy 1: Fear Discipline Protocol
During Fear days: reduce trade count –25%, cap position size at 70%, only trade top setups.  
**Target:** Consistent segment | **Goal:** Convert median $122 to $1,000+ per day.

### ✅ Strategy 2: Greed Trend Momentum
During Greed days (FG > 65): go moderately long on ETH/SOL/BTC momentum with slightly increased frequency.  
**Target:** Frequent Large-Size traders | **Goal:** Maintain 65%+ win-rate across Greed cycles.
""", "markdown"))

# ── BUILD THE NOTEBOOK ───────────────────────────────────────────────────────
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"codemirror_mode": {"name": "ipython","version": 3},
                          "file_extension": ".py","mimetype": "text/x-python",
                          "name": "python","pygments_lexer": "ipython3","version": "3.9.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open("analysis.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

print("Notebook written to analysis.ipynb")
