from pathlib import Path
import os

import snowflake.connector
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_DIR = PROJECT_ROOT.parents[0] / ".env"
OUTPUT_DIR = PROJECT_ROOT / "data" / "formal"
OUTPUT_FILE = OUTPUT_DIR / "ml_dataset.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(ENV_DIR)


conn = snowflake.connector.connect(
    user=os.getenv("SNOWFLAKE_USER"),
    password=os.getenv("SNOWFLAKE_PASSWORD"),
    account=os.getenv("SNOWFLAKE_ACCOUNT"),
    warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"),
    database=os.getenv("SNOWFLAKE_DATABASE"),
    schema=os.getenv("SNOWFLAKE_SCHEMA"),
    role=os.getenv("SNOWFLAKE_ROLE"),
)

query = """
SELECT
    REVIEW_ID,
    CATEGORY,
    STAR_RATING,
    REVIEW_YEAR,
    REVIEW_DATE,
    REVIEW_TEXT,
    WORD_COUNT,
    HELPFUL_VOTES,
    TOTAL_VOTES,
    VERIFIED_PURCHASE,
    IN_CATEGORY_SPLIT,
    TEMPORAL_SPLIT
FROM DATA226GROUPPROJECT.MARTS.ML_DATASET
WHERE
    IN_CATEGORY_SPLIT IN ('train', 'test')
    OR TEMPORAL_SPLIT IN ('train', 'test')
"""

cursor = conn.cursor()
cursor.execute(query)

writer = None
total_rows = 0

try:
    for batch_df in cursor.fetch_pandas_batches():
        batch_df.columns = [column.upper() for column in batch_df.columns]

        table = pa.Table.from_pandas(
            batch_df,
            preserve_index=False
        )

        if writer is None:
            writer = pq.ParquetWriter(
                OUTPUT_FILE,
                table.schema,
                compression="snappy"
            )

        writer.write_table(table)
        total_rows += len(batch_df)

        print(f"Exported rows: {total_rows:,}")

finally:
    if writer is not None:
        writer.close()

    cursor.close()
    conn.close()

print(f"\nSaved to: {OUTPUT_FILE}")
print(f"Total rows: {total_rows:,}")