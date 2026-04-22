import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("Loading data...")
    sentiment_df = pd.read_csv('sentiment.csv')
    trader_df = pd.read_csv('trader_data.csv')

    print("Cleaning data...")
    sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])
    sentiment_df['Sentiment'] = sentiment_df['classification'].apply(lambda x: 'Fear' if 'Fear' in x else ('Greed' if 'Greed' in x else 'Neutral'))

    trader_df['Timestamp IST'] = pd.to_datetime(trader_df['Timestamp IST'], dayfirst=True, format='mixed')
    trader_df['date'] = trader_df['Timestamp IST'].dt.normalize()

    merged_df = pd.merge(trader_df, sentiment_df[['date', 'Sentiment', 'value']], on='date', how='left')

    merged_df['Buy_Vol'] = np.where(merged_df['Side'] == 'BUY', merged_df['Size USD'], 0)
    merged_df['Sell_Vol'] = np.where(merged_df['Side'] == 'SELL', merged_df['Size USD'], 0)

    closed_positions = merged_df[merged_df['Closed PnL'] != 0].copy()
    closed_positions['is_win'] = (closed_positions['Closed PnL'] > 0).astype(int)
    win_rates = closed_positions.groupby(['date', 'Account'])['is_win'].agg(['sum', 'count']).reset_index()
    win_rates['win_rate'] = win_rates['sum'] / win_rates['count']

    daily_metrics = merged_df.groupby(['date', 'Account']).agg(
        daily_pnl=('Closed PnL', 'sum'),
        total_trades=('Trade ID', 'nunique'),
        avg_trade_size=('Size USD', 'mean'),
        buy_volume=('Buy_Vol', 'sum'),
        sell_volume=('Sell_Vol', 'sum'),
        sentiment=('Sentiment', 'first'),
        sentiment_value=('value', 'first')
    ).reset_index()

    daily_metrics['long_short_ratio'] = daily_metrics['buy_volume'] / daily_metrics['sell_volume'].replace(0, np.nan)
    daily_metrics = daily_metrics.merge(win_rates[['date', 'Account', 'win_rate']], on=['date', 'Account'], how='left')
    daily_metrics['win_rate'].fillna(0, inplace=True)

    print("--- Stats by Sentiment ---")
    performance_comp = daily_metrics.dropna(subset=['sentiment']).groupby('sentiment').agg(
        avg_daily_pnl=('daily_pnl', 'mean'),
        median_daily_pnl=('daily_pnl', 'median'),
        avg_win_rate=('win_rate', 'mean'),
        avg_trade_frequency=('total_trades', 'mean'),
        avg_trade_size=('avg_trade_size', 'mean'),
        avg_long_short=('long_short_ratio', lambda x: x.replace(np.inf, np.nan).mean())
    ).reset_index()
    print(performance_comp.to_string())
    print("\n")

    account_stats = daily_metrics.groupby('Account').agg(
        total_volume=('avg_trade_size', 'sum'),
        avg_freq=('total_trades', 'mean')
    ).reset_index()

    freq_med = account_stats['avg_freq'].median()
    size_med = account_stats['total_volume'].median()

    account_stats['Freq_Segment'] = np.where(account_stats['avg_freq'] > freq_med, 'Frequent Mover', 'Infrequent Mover')
    account_stats['Size_Segment'] = np.where(account_stats['total_volume'] > size_med, 'Whale', 'Retail')

    daily_metrics = daily_metrics.merge(account_stats[['Account', 'Freq_Segment', 'Size_Segment']], on='Account', how='left')

    sns.set_theme(style="whitegrid")
    
    # Plot 1: Performance
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    sns.barplot(data=performance_comp, x='sentiment', y='avg_daily_pnl', ax=ax[0])
    ax[0].set_title('Average Daily PnL vs Sentiment')
    sns.barplot(data=performance_comp, x='sentiment', y='avg_trade_frequency', ax=ax[1])
    ax[1].set_title('Average Trade Frequency vs Sentiment')
    plt.savefig('performance_vs_sentiment.png')
    plt.close()

    # Plot 2: Behavior
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    sns.boxplot(data=daily_metrics.dropna(subset=['sentiment']), x='sentiment', y='avg_trade_size', showfliers=False, ax=ax[0])
    ax[0].set_title('Avg Trade Size by Sentiment')
    daily_metrics['ls_ratio_clamped'] = daily_metrics['long_short_ratio'].clip(0, 5)
    sns.boxplot(data=daily_metrics.dropna(subset=['sentiment']), x='sentiment', y='ls_ratio_clamped', showfliers=False, ax=ax[1])
    ax[1].set_title('Long/Short Ratio by Sentiment')
    plt.savefig('behavior_vs_sentiment.png')
    plt.close()

    # Plot 3: Segments
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    sns.barplot(data=daily_metrics, x='sentiment', y='daily_pnl', hue='Freq_Segment', ax=ax[0])
    ax[0].set_title('PnL by Frequency Segment vs Sentiment')
    sns.barplot(data=daily_metrics, x='sentiment', y='daily_pnl', hue='Size_Segment', ax=ax[1])
    ax[1].set_title('PnL by Size Segment vs Sentiment')
    plt.savefig('segments_vs_sentiment.png')
    plt.close()

if __name__ == '__main__':
    main()
