"""
MVP News Sentiment Fetcher

- Fetches financial news headlines via public RSS feeds
- Computes sentiment score using NLP (TextBlob)
- Returns daily aggregated sentiment features

This module demonstrates how unstructured textual data
can be transformed into numerical features for ML models.
"""

from datetime import datetime
from typing import List

import feedparser
import pandas as pd
from textblob import TextBlob


RSS_FEEDS = {
    "yahoo_finance": "https://finance.yahoo.com/rss/topstories",
    # Możesz dodać kolejne źródła (Reuters, CNBC RSS itd.)
}


def fetch_news_headlines(limit: int = 200) -> pd.DataFrame:
    """Fetch recent news headlines from RSS feeds."""
    rows = []

    for source, url in RSS_FEEDS.items():
        feed = feedparser.parse(url)
        for entry in feed.entries[:limit]:
            rows.append(
                {
                    "date": pd.to_datetime(entry.published, errors="coerce").date(),
                    "text": entry.title,
                    "source": source,
                }
            )

    df = pd.DataFrame(rows).dropna(subset=["date", "text"])
    return df


def score_sentiment(text: str) -> float:
    """Compute sentiment polarity score in [-1, 1]."""
    return TextBlob(text).sentiment.polarity


def build_daily_sentiment(df_news: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sentiment scores to daily features."""
    df_news["sentiment"] = df_news["text"].apply(score_sentiment)

    daily = (
        df_news
        .groupby("date")["sentiment"]
        .agg(
            sentiment_mean="mean",
            sentiment_std="std",
            sentiment_count="count",
        )
        .reset_index()
    )

    daily["sentiment_std"] = daily["sentiment_std"].fillna(0.0)
    return daily
