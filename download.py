import gdown
import os

sentiment_id = "1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf"
trader_id = "1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs"

def download_file(file_id, output_name):
    print(f"Downloading {output_name}...")
    gdown.download(id=file_id, output=output_name, quiet=False)

if __name__ == "__main__":
    download_file(sentiment_id, "sentiment.csv")
    download_file(trader_id, "trader_data.csv")
    print("Download completed.")
