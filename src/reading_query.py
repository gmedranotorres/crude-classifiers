from google.cloud import bigquery
from google.oauth2 import service_account
import pandas as pd

PROJECT_ID = "gdelt-oil-analysis"
KEY_PATH = "credentials/gdelt-oil-analysis-fbbcd18e89f8.json"

credentials = service_account.Credentials.from_service_account_file(
    KEY_PATH,
    scopes=["https://www.googleapis.com/auth/bigquery"]
)

client = bigquery.Client(project=PROJECT_ID, credentials=credentials)

table_id = "gdelt-oil-analysis.gdelt_data.oil_daily_2024"

df = client.list_rows(table_id).to_dataframe()

df.to_parquet("data/gdelt_oil_daily_2024.parquet", index=False)

print(len(df))