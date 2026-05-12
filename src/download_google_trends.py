"""
Download Google Trends data for oil-related search terms and align to a
trading-day index for use as features in a WTI direction-prediction model.

Usage:
    pip install pytrends pandas
    python download_google_trends.py

Outputs:
    google_trends_oil_raw.csv      - raw Trends output (likely weekly granularity)
    google_trends_oil_daily.csv    - forward-filled to daily, lagged by 7 days
                                     to avoid look-ahead bias
"""

import time
import pandas as pd
from pytrends.request import TrendReq

# --- Config -------------------------------------------------------------------

KEYWORDS = ['oil price', 'gas prices', 'OPEC', 'crude oil']
START_DATE = '2018-01-01'
END_DATE = '2024-12-31'
GEO = 'US'                  # '' for worldwide
LAG_DAYS = 7                # shift Trends so day t only uses prior-week info
MAX_RETRIES = 3
RETRY_SLEEP_SECS = 30


# --- Download -----------------------------------------------------------------

def fetch_trends(keywords, start, end, geo):
    """Query Google Trends with simple retry handling for 429s."""
    pytrends = TrendReq(hl='en-US', tz=360)
    timeframe = f'{start} {end}'

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            pytrends.build_payload(keywords, timeframe=timeframe, geo=geo)
            df = pytrends.interest_over_time()
            if df.empty:
                raise RuntimeError("Google Trends returned an empty dataframe.")
            return df
        except Exception as e:
            print(f"Attempt {attempt} failed: {e}")
            if attempt < MAX_RETRIES:
                print(f"Sleeping {RETRY_SLEEP_SECS}s before retry...")
                time.sleep(RETRY_SLEEP_SECS)
            else:
                raise


def main():
    print(f"Querying Google Trends for {KEYWORDS}")
    print(f"Window: {START_DATE} to {END_DATE} | Geo: {GEO or 'worldwide'}")

    raw = fetch_trends(KEYWORDS, START_DATE, END_DATE, GEO)

    # Drop the isPartial flag if present (marks incomplete current period)
    raw = raw.drop(columns=['isPartial'], errors='ignore')

    # --- Inspect what came back ----------------------------------------------
    spacing = raw.index[1] - raw.index[0]
    print(f"\nReturned {len(raw)} rows. Index spacing: {spacing}")
    if spacing.days >= 28:
        granularity = 'monthly'
    elif spacing.days >= 7:
        granularity = 'weekly'
    else:
        granularity = 'daily'
    print(f"Detected granularity: {granularity}")

    raw.to_csv('google_trends_oil_raw.csv')
    print("Saved raw data -> google_trends_oil_raw.csv")

    # --- Align to daily and lag to prevent leakage ---------------------------
    # Forward-fill into a daily index. Each daily value reflects the most
    # recent COMPLETED period, then we lag by LAG_DAYS so day t's features
    # only contain information that would have been available at end of t-LAG_DAYS.
    daily = raw.resample('D').ffill()
    daily_lagged = daily.shift(LAG_DAYS)

    daily_lagged.to_csv('google_trends_oil_daily.csv')
    print(f"Saved daily, lagged data -> google_trends_oil_daily.csv "
          f"(lag = {LAG_DAYS} days)")

    print("\nPreview of lagged daily data:")
    print(daily_lagged.dropna().head())

    print("\nDone. To merge with your WTI trading-day frame:")
    print("    merged = wti_df.join(daily_lagged, how='left')")


if __name__ == '__main__':
    main()