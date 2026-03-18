"""
ingest.py — Load tweet_eval sentiment dataset from HuggingFace and store
raw records in PostgreSQL.

Table: raw_records
  record_id  SERIAL PRIMARY KEY
  raw_text   TEXT
  source     VARCHAR(50)
  created_at TIMESTAMP
"""

import os
import logging
from datetime import datetime, timezone

import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv
from sqlalchemy import (
    create_engine, text,
    Column, Integer, Text, String, DateTime,
)
from sqlalchemy.orm import DeclarativeBase, Session
from tqdm import tqdm

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DB connection
# ---------------------------------------------------------------------------

def get_engine():
    url = (
        f"postgresql+psycopg2://"
        f"{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', 5432)}"
        f"/{os.environ['POSTGRES_DB']}"
    )
    return create_engine(url, pool_pre_ping=True)


# ---------------------------------------------------------------------------
# ORM model
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class RawRecord(Base):
    __tablename__ = "raw_records"

    record_id  = Column(Integer, primary_key=True, autoincrement=True)
    raw_text   = Column(Text, nullable=False)
    source     = Column(String(50), nullable=False, default="tweet_eval")
    created_at = Column(DateTime(timezone=True), nullable=False)


# ---------------------------------------------------------------------------
# Schema bootstrap
# ---------------------------------------------------------------------------

def create_tables(engine):
    Base.metadata.create_all(engine)
    log.info("Table 'raw_records' ready.")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_tweet_eval() -> pd.DataFrame:
    """Load all splits of tweet_eval/sentiment and return a single DataFrame."""
    log.info("Downloading tweet_eval/sentiment from HuggingFace …")
    ds = load_dataset("tweet_eval", "sentiment")

    frames = []
    for split_name, split_data in ds.items():
        df = split_data.to_pandas()[["text"]]
        df["split"] = split_name
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    log.info("Loaded %d total records across splits: %s", len(combined), list(ds.keys()))
    return combined


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

BATCH_SIZE = 500


def ingest(engine, df: pd.DataFrame) -> int:
    """Insert raw records in batches. Returns count of rows written."""
    now = datetime.now(timezone.utc)
    records = [
        {
            "raw_text":   row["text"],
            "source":     f"tweet_eval/{row['split']}",
            "created_at": now,
        }
        for _, row in df.iterrows()
        if isinstance(row["text"], str) and row["text"].strip()
    ]

    total = len(records)
    log.info("Inserting %d records in batches of %d …", total, BATCH_SIZE)

    with Session(engine) as session:
        for start in tqdm(range(0, total, BATCH_SIZE), desc="Ingesting", unit="batch"):
            batch = records[start : start + BATCH_SIZE]
            session.bulk_insert_mappings(RawRecord, batch)
            session.commit()

    log.info("Ingestion complete. %d rows written to raw_records.", total)
    return total


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    engine = get_engine()
    create_tables(engine)

    # Skip if table already populated
    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM raw_records")).scalar()
    if count > 0:
        log.info("raw_records already contains %d rows — skipping ingestion.", count)
        return

    df = load_tweet_eval()
    ingest(engine, df)


if __name__ == "__main__":
    main()
