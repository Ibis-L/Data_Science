import pandas as pd
import json

def explore():
    print("Reading files...")
    sentiment = pd.read_csv('sentiment.csv')
    try:
        trader = pd.read_csv('trader_data.csv')
    except Exception as e:
        print(f"Error reading trader csv: {e}")
        return
        
    with open('exploration.txt', 'w') as f:
        f.write("Sentiment Shape: " + str(sentiment.shape) + "\n")
        f.write("Sentiment Columns: " + str(list(sentiment.columns)) + "\n")
        f.write("Sentiment Head:\n" + sentiment.head().to_string() + "\n\n")
        
        f.write("Trader Shape: " + str(trader.shape) + "\n")
        f.write("Trader Columns: " + str(list(trader.columns)) + "\n")
        f.write("Trader Head:\n" + trader.head().to_string() + "\n\n")
        
        f.write("Missing Sentiment:\n" + sentiment.isnull().sum().to_string() + "\n\n")
        f.write("Missing Trader:\n" + trader.isnull().sum().to_string() + "\n\n")

if __name__ == '__main__':
    explore()
