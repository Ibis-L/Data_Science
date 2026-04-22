import pandas as pd
import numpy as np
import json
import os

def generate_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Primetrade.ai - Data Science Intern Assignment\n",
                    "\n",
                    "## Part A: Data Preparation\n",
                    "We start by loading both the Sentiment dataset and the Trader dataset."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "import numpy as np\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "\n",
                    "# Load datasets\n",
                    "sentiment_df = pd.read_csv('sentiment.csv')\n",
                    "trader_df = pd.read_csv('trader_data.csv')\n",
                    "\n",
                    "print(f'Sentiment Data Shape: {sentiment_df.shape}')\n",
                    "print(f'Trader Data Shape: {trader_df.shape}')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "Checking for missing values and duplicates."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "print('Missing Values in Sentiment Data:')\n",
                    "print(sentiment_df.isnull().sum())\n",
                    "print('\\nMissing Values in Trader Data:')\n",
                    "print(trader_df.isnull().sum())\n",
                    "\n",
                    "print(f'\\nDuplicate rows in Sentiment Data: {sentiment_df.duplicated().sum()}')\n",
                    "print(f'Duplicate rows in Trader Data: {trader_df.duplicated().sum()}')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Data Alignment and Preparation\n",
                    "Converting timestamps and aligning them on a daily level."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Sentiment Date Processing\n",
                    "sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])\n",
                    "# Simplify classification into Fear, Greed, and Neutral\n",
                    "sentiment_df['Sentiment'] = sentiment_df['classification'].apply(lambda x: 'Fear' if 'Fear' in x else ('Greed' if 'Greed' in x else 'Neutral'))\n",
                    "\n",
                    "# Trader Date Processing\n",
                    "trader_df['Timestamp IST'] = pd.to_datetime(trader_df['Timestamp IST'], dayfirst=True, format='mixed')\n",
                    "trader_df['date'] = trader_df['Timestamp IST'].dt.normalize()\n",
                    "\n",
                    "# Merge Data\n",
                    "merged_df = pd.merge(trader_df, sentiment_df[['date', 'Sentiment', 'value']], on='date', how='left')\n",
                    "print(f'Missing Sentiment days after merge: {merged_df.Sentiment.isnull().sum()}')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Computing Metrics (Account & Daily level)\n",
                    "Note: The provided dataset didn't explicitly include a `leverage` column, so we will use `Size USD` as a proxy for sizing behavior. "
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Create variables for long/short volumes\n",
                    "merged_df['Buy_Vol'] = np.where(merged_df['Side'] == 'BUY', merged_df['Size USD'], 0)\n",
                    "merged_df['Sell_Vol'] = np.where(merged_df['Side'] == 'SELL', merged_df['Size USD'], 0)\n",
                    "\n",
                    "# Define Win Rate: Count closed positions (PnL != 0)\n",
                    "closed_positions = merged_df[merged_df['Closed PnL'] != 0].copy()\n",
                    "closed_positions['is_win'] = (closed_positions['Closed PnL'] > 0).astype(int)\n",
                    "\n",
                    "win_rates = closed_positions.groupby(['date', 'Account'])['is_win'].agg(['sum', 'count']).reset_index()\n",
                    "win_rates['win_rate'] = win_rates['sum'] / win_rates['count']\n",
                    "\n",
                    "# Daily Account Metrics\n",
                    "daily_metrics = merged_df.groupby(['date', 'Account']).agg(\n",
                    "    daily_pnl=('Closed PnL', 'sum'),\n",
                    "    total_trades=('Trade ID', 'nunique'),\n",
                    "    avg_trade_size=('Size USD', 'mean'),\n",
                    "    buy_volume=('Buy_Vol', 'sum'),\n",
                    "    sell_volume=('Sell_Vol', 'sum'),\n",
                    "    sentiment=('Sentiment', 'first'),\n",
                    "    sentiment_value=('value', 'first')\n",
                    ").reset_index()\n",
                    "\n",
                    "# Calculate Long/Short ratio\n",
                    "daily_metrics['long_short_ratio'] = daily_metrics['buy_volume'] / daily_metrics['sell_volume'].replace(0, np.nan)\n",
                    "\n",
                    "# Merge win rates\n",
                    "daily_metrics = daily_metrics.merge(win_rates[['date', 'Account', 'win_rate']], on=['date', 'Account'], how='left')\n",
                    "daily_metrics['win_rate'].fillna(0, inplace=True)\n",
                    "daily_metrics.head()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Part B: Analysis\n",
                    "Does performance differ between Fear vs Greed days?"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "performance_comp = daily_metrics.dropna(subset=['sentiment']).groupby('sentiment').agg(\n",
                    "    avg_daily_pnl=('daily_pnl', 'mean'),\n",
                    "    median_daily_pnl=('daily_pnl', 'median'),\n",
                    "    avg_win_rate=('win_rate', 'mean'),\n",
                    "    avg_trade_frequency=('total_trades', 'mean'),\n",
                    "    avg_trade_sz=('avg_trade_size', 'mean')\n",
                    ").reset_index()\n",
                    "\n",
                    "import seaborn as sns\n",
                    "sns.set_theme(style=\"whitegrid\")\n",
                    "\n",
                    "fig, ax = plt.subplots(1, 2, figsize=(15, 5))\n",
                    "sns.barplot(data=performance_comp, x='sentiment', y='avg_daily_pnl', ax=ax[0])\n",
                    "ax[0].set_title('Average Daily PnL vs Sentiment')\n",
                    "\n",
                    "sns.barplot(data=performance_comp, x='sentiment', y='avg_trade_frequency', ax=ax[1])\n",
                    "ax[1].set_title('Average Trade Frequency vs Sentiment')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "Traders Behavior Changes (Long/Short Bias, Trade Size)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "fig, ax = plt.subplots(1, 2, figsize=(15, 5))\n",
                    "sns.boxplot(data=daily_metrics.dropna(subset=['sentiment']), x='sentiment', y='avg_trade_size', showfliers=False, ax=ax[0])\n",
                    "ax[0].set_title('Avg Trade Size by Sentiment')\n",
                    "\n",
                    "# We'll clamp long/short ratio to remove extreme outliers\n",
                    "daily_metrics['ls_ratio_clamped'] = daily_metrics['long_short_ratio'].clip(0, 5)\n",
                    "sns.boxplot(data=daily_metrics.dropna(subset=['sentiment']), x='sentiment', y='ls_ratio_clamped', showfliers=False, ax=ax[1])\n",
                    "ax[1].set_title('Long/Short Ratio by Sentiment')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "### Segmenting Traders\n",
                    "We will divide traders into Heavy Traders vs Light Traders (by frequency), and Big Size vs Small Size."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "account_stats = daily_metrics.groupby('Account').agg(\n",
                    "    total_volume=('avg_trade_size', 'sum'),\n",
                    "    avg_freq=('total_trades', 'mean')\n",
                    ").reset_index()\n",
                    "\n",
                    "freq_med = account_stats['avg_freq'].median()\n",
                    "size_med = account_stats['total_volume'].median()\n",
                    "\n",
                    "account_stats['Freq_Segment'] = np.where(account_stats['avg_freq'] > freq_med, 'Frequent Mover', 'Infrequent Mover')\n",
                    "account_stats['Size_Segment'] = np.where(account_stats['total_volume'] > size_med, 'Whale', 'Retail')\n",
                    "\n",
                    "daily_metrics = daily_metrics.merge(account_stats[['Account', 'Freq_Segment', 'Size_Segment']], on='Account', how='left')\n",
                    "\n",
                    "fig, ax = plt.subplots(1, 2, figsize=(15, 5))\n",
                    "sns.barplot(data=daily_metrics, x='sentiment', y='daily_pnl', hue='Freq_Segment', ax=ax[0])\n",
                    "ax[0].set_title('PnL by Frequency Segment Grouped by Sentiment')\n",
                    "\n",
                    "sns.barplot(data=daily_metrics, x='sentiment', y='daily_pnl', hue='Size_Segment', ax=ax[1])\n",
                    "ax[1].set_title('PnL by Size Segment Grouped by Sentiment')\n",
                    "plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Part C: Actionable Output\n",
                    "1. Strategy Idea 1: Provide liquidity or fade 'Infrequent Movers' on Extreme Fear dates, as they panic sell to a loss.\n",
                    "2. Strategy Idea 2: 'Frequent Movers' thrive or suffer less relatively. We can build an alpha factor mimicking Whales on greed days."
                ]
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.10"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    with open('analysis.ipynb', 'w') as f:
        json.dump(notebook, f, indent=4)

if __name__ == '__main__':
    generate_notebook()
