import pandas as pd

perf = pd.read_csv('charts/performance_by_sentiment.csv')
acct = pd.read_csv('charts/account_segments.csv')

for r in perf.to_dict(orient='records'):
    print("Sentiment:", r['sentiment'])
    print("  n_account_days :", r['n_account_days'])
    print("  avg_pnl        :", round(r['avg_pnl'], 2))
    print("  median_pnl     :", round(r['median_pnl'], 2))
    print("  avg_win_rate   :", round(r['avg_win_rate'], 4))
    print("  avg_trades     :", round(r['avg_trades'], 2))
    print("  avg_size       :", round(r['avg_size'], 2))
    print("  avg_ls_ratio   :", round(r['avg_ls_ratio'], 4))
    print()

print("Account segments:")
print(acct[['Freq_Seg','Size_Seg','Cons_Seg','Archetype','avg_daily_pnl','avg_trades','avg_size','avg_win_rate']].to_string(index=False))
