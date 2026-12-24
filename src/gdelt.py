"""
GDELT Data Extraction Script
=============================
Creates daily oil-related sentiment features from GDELT via BigQuery.

This script does not download full articles, it aggregates GDELT records 
into daily features for our machine learning models.

Output:
    data/gdelt_oil_daily_{year}.parquet
"""

import os
import argparse
from google.cloud import bigquery
from google.oauth2 import service_account
from google.api_core.exceptions import Conflict


# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ID = "gdelt-oil-analysis"
# Path to a Google Cloud service account key with BigQuery access. Never commit it:
# credentials/ is in .gitignore.
KEY_PATH = os.getenv("GDELT_KEY_PATH", "credentials/gdelt-oil-analysis.json")

# Years to download (modify as needed)
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]

# Cost per TB scanned (BigQuery on-demand pricing)
COST_PER_TB = 6.25

# -----------------------------------------------------------------------------
# THEME FILTERS
# -----------------------------------------------------------------------------
# Add or remove themes to filter articles

THEMES = ["OIL", "CRUDE", "PETROLEUM", "OPEC"]

GEO_THEMES = ["IRAN", "UKRAINE", "WAR", "CONFLICT", "SANCTION"]


# -----------------------------------------------------------------------------
# US NEWS SOURCES
# -----------------------------------------------------------------------------

US_SOURCES = """
    -- Major National - Center
    'yahoo.com', 'msn.com', 'aol.com', 'go.com',
    'nytimes.com', 'washingtonpost.com', 'cbsnews.com', 'nbcnews.com',
    'apnews.com', 'npr.org', 'newsweek.com', 'forbes.com', 'usatoday.com',
    'time.com', 'politico.com', 'thehill.com', 'theatlantic.com',
    -- Conservative
    'foxnews.com', 'breitbart.com', 'washingtonexaminer.com',
    'washingtontimes.com', 'nypost.com', 'dailycaller.com',
    'townhall.com', 'redstate.com',
    -- Liberal
    'cnn.com', 'latimes.com', 'thedailybeast.com',
    'salon.com', 'slate.com', 'huffpost.com', 'vox.com',
    -- Major Regional
    'bostonglobe.com', 'chicagotribune.com', 'sandiegouniontribune.com',
    'sun-sentinel.com', 'startribune.com', 'seattletimes.com',
    'dallasnews.com', 'ajc.com', 'mercurynews.com', 'baltimoresun.com',
    'orlandosentinel.com', 'denverpost.com', 'sfchronicle.com',
    'houstonchronicle.com', 'ocregister.com', 'newsday.com',
    'nydailynews.com', 'suntimes.com',
    -- Spanish-language US
    'univision.com', 'laopinion.com',
    -- NBC Local Affiliates
    'nbcnewyork.com', 'nbclosangeles.com', 'nbcchicago.com',
    'nbcphiladelphia.com', 'nbcdfw.com', 'nbcmiami.com',
    'nbcsandiego.com', 'nbcbayarea.com', 'nbcconnecticut.com'
"""


# =============================================================================
# FUNCTIONS
# =============================================================================

def get_bigquery_client():
    """Create authenticated BigQuery client."""
    credentials = service_account.Credentials.from_service_account_file(
        KEY_PATH,
        scopes=["https://www.googleapis.com/auth/bigquery"]
    )
    client = bigquery.Client(project=PROJECT_ID, credentials=credentials)
    print("Connected to BigQuery")
    return client


def setup_dataset(client):
    """Create dataset if it doesn't exist."""
    dataset_id = f"{PROJECT_ID}.gdelt_data"
    try:
        client.create_dataset(dataset_id)
    except Conflict:
        print("Dataset already exists")


def build_query(year):
    start_date = f"{year}0101000000"
    end_date = f"{year + 1}0101000000"

    theme_filters = " OR ".join([
        f"UPPER(V2Themes) LIKE '%{theme.upper()}%'" for theme in THEMES
    ])

    geo_filter = " OR ".join([
        f"UPPER(V2Themes) LIKE '%{theme.upper()}%'" for theme in GEO_THEMES
    ])

    query = f"""
    SELECT
        CAST(SUBSTR(CAST(DATE AS STRING), 1, 8) AS INT64) AS date,
        COUNT(*) AS gdelt_oil_news_count,
        AVG(CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64)) AS gdelt_oil_avg_tone,
        AVG(
            CASE
                WHEN ({geo_filter})
                THEN CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64)
                ELSE NULL
            END
        ) AS gdelt_geopolitical_oil_tone,
        COUNTIF({geo_filter}) AS gdelt_geopolitical_oil_count,
        SAFE_DIVIDE(COUNTIF({geo_filter}), COUNT(*)) AS gdelt_geopolitical_oil_share
    FROM `gdelt-bq.gdeltv2.gkg`
    WHERE
        ({theme_filters})
        AND DATE >= {start_date}
        AND DATE < {end_date}
    GROUP BY date
    ORDER BY date
    """
    return query


def estimate_query_cost(client, query):
    """
    Run a dry-run to estimate query cost without executing.
    Returns (bytes_processed, estimated_cost_usd)
    """
    job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=True)
    query_job = client.query(query, job_config=job_config)
    
    bytes_processed = query_job.total_bytes_processed
    tb_processed = bytes_processed / (1024 ** 4)
    estimated_cost = tb_processed * COST_PER_TB
    
    return bytes_processed, estimated_cost


def format_bytes(bytes_val):
    """Format bytes as human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_val < 1024:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024
    return f"{bytes_val:.2f} PB"


def estimate_all_costs(client, years):
    """Estimate costs for all years and show summary."""
    print("\n" + "=" * 60)
    print("COST ESTIMATION (Dry Run)")
    print("=" * 60)
    
    total_bytes = 0
    total_cost = 0
    
    for year in years:
        query = build_query(year)
        bytes_processed, cost = estimate_query_cost(client, query)
        total_bytes += bytes_processed
        total_cost += cost
        print(f"  {year}: {format_bytes(bytes_processed):>12} → ${cost:.2f}")
    
    print("-" * 60)
    print(f"  TOTAL: {format_bytes(total_bytes):>12} → ${total_cost:.2f}")
    print("=" * 60)
    
    return total_bytes, total_cost


def download_year(client, year):
    """Download GDELT data for a specific year."""
    print(f"\n{'=' * 50}")
    print(f"Processing {year}...")
    print("=" * 50)

    # Build query
    query = build_query(year)

    # Show cost estimate for this query
    bytes_processed, cost = estimate_query_cost(client, query)
    print(f"Estimated: {format_bytes(bytes_processed)} → ${cost:.2f}")

    # Save to a destination table first
    table_id = f"{PROJECT_ID}.gdelt_data.oil_daily_{year}"
    job_config = bigquery.QueryJobConfig(
        destination=table_id,
        write_disposition="WRITE_TRUNCATE"
    )

    print("Running query and saving to BigQuery table...")
    query_job = client.query(query, job_config=job_config)
    query_job.result()  # Wait for job to complete

    # Get row count
    table = client.get_table(table_id)
    print(f"Table has {table.num_rows:,} rows")

    # Download from table
    print("Downloading data...")
    df = client.list_rows(table).to_dataframe()
    print(f"Downloaded {len(df):,} rows")

    # Save as Parquet
    filename = f"data/gdelt_oil_daily_{year}.parquet"
    df.to_parquet(filename, index=False)
    print(f"Saved to {filename}")

    return len(df)


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Create daily GDELT oil sentiment features."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Download GDELT oil daily features")
    parser.add_argument("--dry-run", action="store_true", 
                        help="Only estimate costs, don't run queries")
    parser.add_argument("--no-confirm", action="store_true",
                        help="Skip confirmation prompts")
    parser.add_argument("--year", type=int, 
                        help="Run for a specific year only")
    args = parser.parse_args()
    
    # Determine which years to process
    years = [args.year] if args.year else YEARS
    
    print("=" * 60)
    print("GDELT DATA EXTRACTION")
    print("=" * 60)
    print("Using aggregated daily GDELT features")
    print(f"Theme filters: {', '.join(THEMES)}")
    print(f"Years: {years}")

    # Connect to BigQuery
    client = get_bigquery_client()

    # Always show cost estimate first
    total_bytes, total_cost = estimate_all_costs(client, years)
    
    # If dry-run, stop here
    if args.dry_run:
        print("\n[Dry run complete - no queries executed]")
        print("\nTo run for real, remove the --dry-run flag.")
        print("To run a single year: python gdelt_extraction.py --year 2024")
        return
    
    # Confirm before proceeding
    if not args.no_confirm:
        print(f"\n This will cost approximately ${total_cost:.2f}")
        confirm = input("Proceed? (yes/no): ").strip().lower()
        if confirm != "yes":
            print("Cancelled.")
            return

    # Create data folder
    os.makedirs("data", exist_ok=True)

    # Setup dataset
    setup_dataset(client)

    # Download each year
    total_rows = 0
    for year in years:
        rows = download_year(client, year)
        total_rows += rows

    # Summary
    print("\n" + "=" * 60)
    print("GDELT EXTRACTION COMPLETE!")
    print("=" * 60)
    print(f"\nTotal daily rows created: {total_rows:,}")
    print("\nFiles created:")
    for year in years:
        print(f"  - data/gdelt_oil_daily_{year}.parquet")
        print(f"  - data/gdelt_oil_daily_{year}.parquet")


if __name__ == "__main__":
    main()