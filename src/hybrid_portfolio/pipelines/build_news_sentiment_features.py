"""
Build daily news sentiment features and save to parquet.

Output:
- data/external/news_sentiment_daily.parquet
"""

from pathlib import Path

import pandas as pd

from hybrid_portfolio.data_ingestion.news_sentiment_fetcher import (
    fetch_news_headlines,
    build_daily_sentiment,
)


OUTPUT_PATH = Path("data/external/news_sentiment_daily.parquet")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def run_pipeline():
    print("[SENTIMENT] Fetching news headlines...")
    news = fetch_news_headlines()

    print(f"[SENTIMENT] Headlines fetched: {len(news)}")

    print("[SENTIMENT] Building daily sentiment features...")
    daily = build_daily_sentiment(news)

    daily.to_parquet(OUTPUT_PATH)
    print("[SENTIMENT] Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    run_pipeline()
