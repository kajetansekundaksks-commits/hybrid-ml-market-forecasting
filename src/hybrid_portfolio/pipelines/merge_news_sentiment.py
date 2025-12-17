"""
Merge daily news-sentiment features into the main market dataset (by date).

Input:
- data/processed/thesis_features.parquet   (MultiIndex: date, ticker)
- data/external/news_sentiment_daily.parquet (index or column: date)

Output:
- data/processed/thesis_features_with_news_sentiment.parquet
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd


DATA_MAIN = Path("data/processed/thesis_features.parquet")
DATA_SENT = Path("data/external/news_sentiment_daily.parquet")
OUT_PATH = Path("data/processed/thesis_features_with_news_sentiment.parquet")


def _ensure_date_index(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """
    Ensure df has a DatetimeIndex named 'date' (or can be converted to it).
    Accepts:
      - df.index already datetime-like
      - a 'date' column
    """
    if isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
        df.index.name = df.index.name or "date"
        return df

    if "date" in df.columns:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        return df

    raise ValueError(f"[MERGE] {name}: cannot find a date index or a 'date' column.")


def run_merge() -> None:
    print("[MERGE] Loading main dataset:", DATA_MAIN)
    main = pd.read_parquet(DATA_MAIN)

    # main should be MultiIndex (date, ticker)
    if not isinstance(main.index, pd.MultiIndex) or main.index.nlevels != 2:
        raise ValueError("[MERGE] Main dataset must have MultiIndex with 2 levels: (date, ticker).")

    # extract date level
    date_level = main.index.get_level_values(0)
    if not isinstance(date_level, pd.DatetimeIndex):
        # try to convert
        main = main.copy()
        new_date = pd.to_datetime(main.index.get_level_values(0))
        main.index = pd.MultiIndex.from_arrays(
            [new_date, main.index.get_level_values(1)],
            names=["date", "ticker"],
        )

    print("[MERGE] Loading sentiment dataset:", DATA_SENT)
    sent = pd.read_parquet(DATA_SENT)
    sent = _ensure_date_index(sent, "sentiment")

    # Avoid name collisions
    sent = sent.copy()
    sent_cols = list(sent.columns)
    sent = sent.rename(columns={c: f"news_{c}" for c in sent_cols})

    # Merge: align by date, broadcast to all tickers on that date
    # Approach: join on date level using a left join
    print("[MERGE] Joining sentiment features by date...")
    out = main.join(sent, how="left", on="date")

    # Fill missing sentiment with neutral defaults
    # (We only fill the news_* columns, not market features.)
    news_cols = [c for c in out.columns if c.startswith("news_")]
    if news_cols:
        out[news_cols] = out[news_cols].fillna(0.0)

    print("[MERGE] Saving merged dataset to:", OUT_PATH)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PATH)

    print("[MERGE] Done.")
    print("[MERGE] Added columns:", news_cols)


if __name__ == "__main__":
    run_merge()
