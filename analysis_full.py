"""
=============================================================================
Primetrade.ai – Data Science Intern Assignment
Trader Performance vs Market Sentiment (Fear & Greed Index)
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import os, textwrap

# ── Global style ────────────────────────────────────────────────────────────
PALETTE = {
    "Fear"   : "#e74c3c",
    "Greed"  : "#2ecc71",
    "Neutral": "#95a5a6",
}
sns.set_theme(style="whitegrid", font_scale=1.1)
os.makedirs("charts", exist_ok=True)

DIVIDER = "=" * 70

def save(fig, name):
    path = f"charts/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Saved {path}")


# =============================================================================
# PART A – DATA PREPARATION
# =============================================================================
print(DIVIDER)
print("PART A — DATA PREPARATION")
print(DIVIDER)

# ── 1. Load ──────────────────────────────────────────────────────────────────
print("\n[A1] Loading datasets …")
sentiment_raw = pd.read_csv("sentiment.csv")
trader_raw    = pd.read_csv("trader_data.csv")

print(f"  Sentiment  → {sentiment_raw.shape[0]:,} rows × {sentiment_raw.shape[1]} cols")
print(f"  Trader     → {trader_raw.shape[0]:,} rows × {trader_raw.shape[1]} cols")
print(f"  Sentiment columns : {list(sentiment_raw.columns)}")
print(f"  Trader columns    : {list(trader_raw.columns)}")

# ── 2. Missing & duplicates ───────────────────────────────────────────────────
print("\n[A2] Checking missing values …")
print("  Sentiment missing:\n", sentiment_raw.isnull().sum().to_string())
print("  Trader missing:\n",    trader_raw.isnull().sum().to_string())
print(f"  Sentiment duplicates : {sentiment_raw.duplicated().sum()}")
print(f"  Trader duplicates    : {trader_raw.duplicated().sum()}")

# ── 3. Clean sentiment ────────────────────────────────────────────────────────
print("\n[A3] Cleaning & aligning timestamps …")
sentiment = sentiment_raw.copy()
sentiment["date"] = pd.to_datetime(sentiment["date"])
# Collapse Extreme Fear / Extreme Greed → Fear / Greed
def simplify(cls):
    c = str(cls)
    if "Fear"  in c: return "Fear"
    if "Greed" in c: return "Greed"
    return "Neutral"
sentiment["Sentiment"] = sentiment["classification"].apply(simplify)
sentiment = sentiment.rename(columns={"value": "fg_score"})
print("  Sentiment classes:", dict(sentiment["Sentiment"].value_counts()))
print("  Sentiment date range:", sentiment["date"].min().date(), "→", sentiment["date"].max().date())

# ── 4. Clean trader ────────────────────────────────────────────────────────────
trader = trader_raw.copy()
trader["dt"] = pd.to_datetime(trader["Timestamp IST"], dayfirst=True, format="mixed")
trader["date"] = trader["dt"].dt.normalize()

# Rename to cleaner names
trader = trader.rename(columns={
    "Account"        : "account",
    "Coin"           : "coin",
    "Execution Price": "exec_price",
    "Size Tokens"    : "size_tokens",
    "Size USD"       : "size_usd",
    "Side"           : "side",
    "Start Position" : "start_pos",
    "Direction"      : "direction",
    "Closed PnL"     : "closed_pnl",
    "Fee"            : "fee",
    "Trade ID"       : "trade_id",
})

print(f"\n  Trader date range  : {trader['date'].min().date()} → {trader['date'].max().date()}")
print(f"  Unique accounts    : {trader['account'].nunique()}")
print(f"  Unique coins       : {trader['coin'].nunique()}")
print(f"  Side values        : {dict(trader['side'].value_counts())}")

# ── 5. Merge ───────────────────────────────────────────────────────────────────
merged = trader.merge(
    sentiment[["date", "Sentiment", "fg_score"]],
    on="date", how="left"
)
unmatched = merged["Sentiment"].isna().sum()
print(f"\n  Merged shape       : {merged.shape}")
print(f"  Unmatched rows     : {unmatched} ({unmatched/len(merged)*100:.1f}%)")
# Drop rows that fall outside sentiment coverage
merged = merged.dropna(subset=["Sentiment"])
print(f"  After dropping NaN : {merged.shape}")

# ── 6. Feature Engineering ────────────────────────────────────────────────────
print("\n[A4] Engineering features …")

# Mark winning closed trades
merged["is_close"]    = merged["closed_pnl"] != 0
merged["is_win"]      = (merged["closed_pnl"] > 0)
merged["net_pnl"]     = merged["closed_pnl"] - merged["fee"]   # net of fee
merged["is_long"]     = merged["direction"].str.lower().str.startswith("buy")

# ── 7. Daily account-level aggregation ────────────────────────────────────────
print("[A5] Computing daily account metrics …")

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

daily["win_rate"]   = daily.apply(
    lambda r: r["n_win"] / r["n_close"] if r["n_close"] > 0 else np.nan, axis=1
)
daily["ls_ratio"]   = daily.apply(
    lambda r: r["n_long"] / r["n_short"] if r["n_short"] > 0 else np.nan, axis=1
)
daily["ls_ratio_c"] = daily["ls_ratio"].clip(0, 5)   # clamped for plotting

print(f"  Daily metrics shape : {daily.shape}")

# ── 8. Account-lifetime stats (for segmentation) ──────────────────────────────
print("[A6] Computing account-lifetime stats for segmentation …")
acct = (
    daily.groupby("account")
    .agg(
        total_pnl   = ("daily_pnl", "sum"),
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
acct["pnl_cv"] = acct["pnl_std"] / (acct["avg_daily_pnl"].abs() + 1)  # coeff of variation

# Segments
freq_med  = acct["avg_trades"].median()
size_med  = acct["avg_size"].median()
cv_med    = acct["pnl_cv"].median()

acct["Freq_Seg"]  = np.where(acct["avg_trades"] > freq_med,  "Frequent",    "Infrequent")
acct["Size_Seg"]  = np.where(acct["avg_size"]   > size_med,  "Large-Size",  "Small-Size")
acct["Cons_Seg"]  = np.where(acct["pnl_cv"]     < cv_med,    "Consistent",  "Inconsistent")

daily = daily.merge(acct[["account","Freq_Seg","Size_Seg","Cons_Seg"]], on="account", how="left")

print(f"  Account stats : {acct.shape}")
print(f"  Segmentation medians — freq:{freq_med:.1f}  size:${size_med:,.0f}")

# Save summary stats
perf = (
    daily.groupby("sentiment")
    .agg(
        n_account_days  = ("account", "count"),
        avg_pnl         = ("daily_pnl",  "mean"),
        median_pnl      = ("daily_pnl",  "median"),
        avg_win_rate    = ("win_rate",   "mean"),
        avg_trades      = ("n_trades",   "mean"),
        avg_size        = ("avg_size",   "mean"),
        avg_ls_ratio    = ("ls_ratio_c", "mean"),
    )
    .reset_index()
)
print("\n  ── Performance by Sentiment ──")
print(perf.to_string(index=False))
perf.to_csv("charts/performance_by_sentiment.csv", index=False)

print("\n[A] ✓ Data preparation complete.\n")


# =============================================================================
# PART B – ANALYSIS
# =============================================================================
print(DIVIDER)
print("PART B — ANALYSIS")
print(DIVIDER)

order = ["Fear", "Greed"]
pal   = [PALETTE[s] for s in order]

# ── Chart 1: PnL & Win-Rate by Sentiment ────────────────────────────────────
print("\n[Chart 1] Performance – PnL & Win-Rate by Sentiment …")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Chart 1: Trader Performance vs Market Sentiment", fontsize=14, fontweight="bold")

# Avg PnL
sns.barplot(data=daily, x="sentiment", y="daily_pnl", order=order, palette=pal,
            estimator=np.mean, ci=95, capsize=.05, ax=axes[0])
axes[0].set_title("Mean Daily PnL (USD)")
axes[0].set_xlabel("Sentiment"); axes[0].set_ylabel("Avg Daily PnL ($)")
for bar, val in zip(axes[0].patches, [perf[perf.sentiment==s]["avg_pnl"].values[0] for s in order]):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
                 f"${val:,.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

# Median PnL
medians = daily.groupby("sentiment")["daily_pnl"].median().reindex(order)
axes[1].bar(order, medians.values, color=pal, edgecolor="white", linewidth=1.5)
axes[1].set_title("Median Daily PnL (USD)")
axes[1].set_xlabel("Sentiment"); axes[1].set_ylabel("Median Daily PnL ($)")
for i,(s,v) in enumerate(zip(order, medians.values)):
    axes[1].text(i, v+5, f"${v:,.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

# Win Rate
sns.barplot(data=daily.dropna(subset=["win_rate"]), x="sentiment", y="win_rate",
            order=order, palette=pal, estimator=np.mean, ci=95, capsize=.05, ax=axes[2])
axes[2].set_title("Average Win Rate")
axes[2].set_xlabel("Sentiment"); axes[2].set_ylabel("Win Rate")
axes[2].yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))

plt.tight_layout()
save(fig, "chart1_performance_vs_sentiment")

# ── Chart 2: Behavioral Changes ─────────────────────────────────────────────
print("[Chart 2] Behavior – Frequency, Size, LS-Ratio by Sentiment …")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Chart 2: Trader Behavior Changes by Sentiment", fontsize=14, fontweight="bold")

# Trade frequency
sns.violinplot(data=daily, x="sentiment", y="n_trades", order=order, palette=pal,
               inner="quartile", ax=axes[0])
axes[0].set_title("Daily Trade Frequency Distribution")
axes[0].set_xlabel("Sentiment"); axes[0].set_ylabel("# Trades per Day")
axes[0].set_ylim(0, daily["n_trades"].quantile(0.95))

# Avg size
sns.boxplot(data=daily, x="sentiment", y="avg_size", order=order, palette=pal,
            showfliers=False, ax=axes[1])
axes[1].set_title("Avg Position Size (USD)")
axes[1].set_xlabel("Sentiment"); axes[1].set_ylabel("Avg Size (USD)")

# Long/Short ratio
sns.boxplot(data=daily.dropna(subset=["ls_ratio"]), x="sentiment", y="ls_ratio_c",
            order=order, palette=pal, showfliers=False, ax=axes[2])
axes[2].set_title("Long/Short Ratio")
axes[2].set_xlabel("Sentiment"); axes[2].set_ylabel("L/S Ratio (clamped at 5)")
axes[2].axhline(1, color="grey", ls="--", linewidth=1, label="Equal L/S")
axes[2].legend()

plt.tight_layout()
save(fig, "chart2_behavior_vs_sentiment")

# ── Chart 3: Segments – PnL breakdown ───────────────────────────────────────
print("[Chart 3] Segment Analysis …")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Chart 3: Segment PnL by Sentiment", fontsize=14, fontweight="bold")

for ax, seg, title in zip(axes,
    ["Freq_Seg", "Size_Seg", "Cons_Seg"],
    ["Frequent vs Infrequent", "Large-Size vs Small-Size", "Consistent vs Inconsistent"]):
    sns.barplot(data=daily, x="sentiment", y="daily_pnl", hue=seg,
                order=order, palette="Set1", estimator=np.mean,
                ci=95, capsize=.05, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Sentiment"); ax.set_ylabel("Avg Daily PnL ($)")
    ax.legend(title=seg.replace("_Seg",""))

plt.tight_layout()
save(fig, "chart3_segments_vs_sentiment")

# ── Chart 4: PnL distribution – Fear vs Greed ───────────────────────────────
print("[Chart 4] PnL distribution …")
fig, ax = plt.subplots(figsize=(10, 5))
for s in order:
    data = daily[daily.sentiment == s]["daily_pnl"].clip(-5000, 30000)
    ax.hist(data, bins=60, alpha=0.55, label=s, color=PALETTE[s], edgecolor="white")
ax.axvline(0, color="black", linewidth=1.5, linestyle="--")
ax.set_title("Chart 4: Daily PnL Distribution – Fear vs Greed", fontsize=13, fontweight="bold")
ax.set_xlabel("Daily PnL (USD, clipped at ±$30k)"); ax.set_ylabel("Count")
ax.legend()
plt.tight_layout()
save(fig, "chart4_pnl_distribution")

# ── Chart 5: Drawdown proxy (negative days proportion) ──────────────────────
print("[Chart 5] Drawdown proxy …")
daily["is_negative_day"] = daily["daily_pnl"] < 0
draw = daily.groupby("sentiment")["is_negative_day"].mean().reindex(order)
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(order, draw.values, color=pal, edgecolor="white", linewidth=1.5)
for bar, v in zip(bars, draw.values):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.005, f"{v:.1%}", ha="center", fontsize=11, fontweight="bold")
ax.set_ylim(0, 1)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.set_title("Chart 5: Proportion of Negative-PnL Days (Drawdown Proxy)", fontsize=12, fontweight="bold")
ax.set_xlabel("Sentiment"); ax.set_ylabel("% Negative Days")
plt.tight_layout()
save(fig, "chart5_drawdown_proxy")

# ── Chart 6: Heatmap – Sentiment vs Coin performance ────────────────────────
print("[Chart 6] Heatmap – Coin × Sentiment …")
top_coins = merged.groupby("coin")["closed_pnl"].sum().nlargest(10).index.tolist()
heat_df   = merged[merged.coin.isin(top_coins)].groupby(["Sentiment","coin"])["closed_pnl"].mean().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(12, 4))
sns.heatmap(heat_df.reindex(index=order), annot=True, fmt=".0f", cmap="RdYlGn",
            center=0, linewidths=0.5, ax=ax)
ax.set_title("Chart 6: Avg Closed PnL by Coin × Sentiment", fontsize=12, fontweight="bold")
ax.set_xlabel("Coin"); ax.set_ylabel("Sentiment")
plt.tight_layout()
save(fig, "chart6_coin_sentiment_heatmap")

# ── Statistical tests ────────────────────────────────────────────────────────
print("\n[B-Stats] Running Mann–Whitney tests …")
fear_pnl  = daily[daily.sentiment=="Fear"]["daily_pnl"].dropna()
greed_pnl = daily[daily.sentiment=="Greed"]["daily_pnl"].dropna()
u, p = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative="two-sided")
print(f"  Mann-Whitney PnL – Fear vs Greed: U={u:.0f}, p={p:.4f}")

fear_wr  = daily[daily.sentiment=="Fear"]["win_rate"].dropna()
greed_wr = daily[daily.sentiment=="Greed"]["win_rate"].dropna()
u2, p2 = stats.mannwhitneyu(fear_wr, greed_wr, alternative="two-sided")
print(f"  Mann-Whitney Win-Rate – Fear vs Greed: U={u2:.0f}, p={p2:.4f}")

fear_fr  = daily[daily.sentiment=="Fear"]["n_trades"].dropna()
greed_fr = daily[daily.sentiment=="Greed"]["n_trades"].dropna()
u3, p3 = stats.mannwhitneyu(fear_fr, greed_fr, alternative="two-sided")
print(f"  Mann-Whitney Freq – Fear vs Greed: U={u3:.0f}, p={p3:.4f}")

print("\n[B] ✓ Analysis complete.\n")


# =============================================================================
# BONUS — Clustering & Predictive Model
# =============================================================================
print(DIVIDER)
print("BONUS — CLUSTERING + PREDICTIVE MODEL")
print(DIVIDER)

# ── K-Means clustering on account lifetime features ──────────────────────────
print("\n[Bonus-1] K-Means clustering …")
features = ["avg_daily_pnl","avg_trades","avg_size","avg_win_rate","pnl_std","avg_ls"]
X = acct[features].fillna(0)
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

km = KMeans(n_clusters=4, random_state=42, n_init=10)
acct["Cluster"] = km.fit_predict(Xs)
cluster_desc = acct.groupby("Cluster")[features].mean().round(2)
print(cluster_desc.to_string())

cluster_names = {
    int(acct.groupby("Cluster")["avg_daily_pnl"].mean().idxmax())  : "Elite Performers",
    int(acct.groupby("Cluster")["avg_trades"].mean().idxmax())     : "High Frenzy",
    int(acct.groupby("Cluster")["pnl_std"].mean().idxmax())        : "High Volatility",
}
acct["Archetype"] = acct["Cluster"].map(cluster_names).fillna("Steady/Mixed")

daily = daily.merge(acct[["account","Cluster","Archetype"]], on="account", how="left")

# ── Chart 7: Cluster scatter ─────────────────────────────────────────────────
print("[Chart 7] Cluster scatter …")
fig, ax = plt.subplots(figsize=(9,6))
cp = sns.color_palette("Set2", 4)
for c in range(4):
    sub = acct[acct.Cluster == c]
    name = cluster_names.get(c, "Steady/Mixed")
    ax.scatter(sub["avg_trades"], sub["avg_daily_pnl"], s=sub["avg_size"]/100,
               alpha=0.75, label=f"Cluster {c}: {name}", color=cp[c], edgecolors="white")
ax.set_xlabel("Avg Daily Trades"); ax.set_ylabel("Avg Daily PnL ($)")
ax.set_title("Chart 7: K-Means Clustering – Trader Archetypes", fontsize=12, fontweight="bold")
ax.axhline(0, color="grey", linestyle="--", linewidth=1)
ax.legend(title="Cluster")
plt.tight_layout()
save(fig, "chart7_kmeans_archetypes")

# ── Predictive Model ─────────────────────────────────────────────────────────
print("\n[Bonus-2] Predictive model – next-day profitability …")
daily_sorted = daily.sort_values(["account","date"]).copy()
daily_sorted["next_pnl_positive"] = (
    daily_sorted.groupby("account")["daily_pnl"].shift(-1) > 0
).astype(float)

feat_cols = ["fg_score","n_trades","avg_size","ls_ratio_c","win_rate"]
model_df  = daily_sorted.dropna(subset=feat_cols + ["next_pnl_positive"])

X_m = model_df[feat_cols].values
y_m = model_df["next_pnl_positive"].values.astype(int)

X_tr, X_te, y_tr, y_te = train_test_split(X_m, y_m, test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
rf.fit(X_tr, y_tr)
print("\n  Classification Report (held-out 20%)\n")
print(classification_report(y_te, rf.predict(X_te), target_names=["Loss Day","Profit Day"]))

importances = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)
print("  Feature importances:\n", importances.to_string())

fig, ax = plt.subplots(figsize=(8,4))
ax.barh(importances.index, importances.values, color=sns.color_palette("viridis", len(importances)))
ax.set_title("Chart 8: Random Forest – Feature Importances (Predict Next-Day Profit)", fontsize=12, fontweight="bold")
ax.set_xlabel("Importance")
plt.tight_layout()
save(fig, "chart8_rf_feature_importance")

print("\n[Bonus] ✓ Complete.\n")

# =============================================================================
# SAVE PROCESSED DATA
# =============================================================================
daily.to_csv("charts/daily_metrics.csv", index=False)
acct.to_csv("charts/account_segments.csv", index=False)
print("✓ Saved daily_metrics.csv, account_segments.csv, performance_by_sentiment.csv")
print("\nAll done. Check the charts/ folder.\n")
