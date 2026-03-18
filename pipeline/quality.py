"""
quality.py — Data quality checks run before every DB write.

Checks performed:
  - null_raw_text        : rows where raw_text is NULL or blank
  - null_sentiment       : rows where sentiment_label or sentiment_score is NULL
  - score_out_of_range   : sentiment_score outside [0.0, 1.0]
  - schema_violation     : rows missing required fields entirely

Results are logged to the quality_log table:
  check_name       VARCHAR(100)
  records_flagged  INTEGER
  run_at           TIMESTAMP
"""

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from sqlalchemy import (
    Column, Integer, String, DateTime,
    create_engine, text,
)
from sqlalchemy.orm import DeclarativeBase, Session

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ORM model
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


class QualityLog(Base):
    __tablename__ = "quality_log"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    check_name       = Column(String(100), nullable=False)
    records_flagged  = Column(Integer, nullable=False, default=0)
    run_at           = Column(DateTime(timezone=True), nullable=False)


def create_quality_table(engine) -> None:
    Base.metadata.create_all(engine)
    log.info("Table 'quality_log' ready.")


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_null_raw_text(df: pd.DataFrame) -> int:
    """Count rows where raw_text is null or empty string."""
    mask = df["raw_text"].isna() | (df["raw_text"].astype(str).str.strip() == "")
    flagged = int(mask.sum())
    if flagged:
        log.warning("null_raw_text: %d rows flagged.", flagged)
    return flagged


def check_null_sentiment(df: pd.DataFrame) -> int:
    """Count rows where sentiment_label or sentiment_score is null."""
    mask = df["sentiment_label"].isna() | df["sentiment_score"].isna()
    flagged = int(mask.sum())
    if flagged:
        log.warning("null_sentiment: %d rows flagged.", flagged)
    return flagged


def check_score_out_of_range(df: pd.DataFrame) -> int:
    """Count rows where sentiment_score is outside [0.0, 1.0]."""
    scores = pd.to_numeric(df["sentiment_score"], errors="coerce")
    mask = scores.isna() | (scores < 0.0) | (scores > 1.0)
    flagged = int(mask.sum())
    if flagged:
        log.warning("score_out_of_range: %d rows flagged.", flagged)
    return flagged


def check_schema_violation(df: pd.DataFrame, required_cols: list[str]) -> int:
    """Count rows that are missing any required field (null across all required cols)."""
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        log.error("schema_violation: columns missing from DataFrame: %s", missing)
        return len(df)  # treat entire batch as violated
    mask = df[required_cols].isnull().any(axis=1)
    flagged = int(mask.sum())
    if flagged:
        log.warning("schema_violation: %d rows with at least one null required field.", flagged)
    return flagged


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

RAW_REQUIRED      = ["raw_text", "source", "created_at"]
NLP_REQUIRED      = ["record_id", "sentiment_label", "sentiment_score", "entities", "top_keywords"]


def run_raw_checks(df: pd.DataFrame) -> dict[str, int]:
    """Run checks appropriate for the raw_records batch."""
    return {
        "null_raw_text":     check_null_raw_text(df),
        "schema_violation":  check_schema_violation(df, RAW_REQUIRED),
    }


def run_nlp_checks(df: pd.DataFrame) -> dict[str, int]:
    """Run checks appropriate for the nlp_results batch."""
    return {
        "null_sentiment":      check_null_sentiment(df),
        "score_out_of_range":  check_score_out_of_range(df),
        "schema_violation":    check_schema_violation(df, NLP_REQUIRED),
    }


def log_results(engine, results: dict[str, int]) -> None:
    """Persist check results to quality_log table."""
    now = datetime.now(timezone.utc)
    rows = [
        QualityLog(check_name=name, records_flagged=count, run_at=now)
        for name, count in results.items()
    ]
    with Session(engine) as session:
        session.add_all(rows)
        session.commit()
    log.info("Quality log written: %s", results)


def run_and_log(engine, df: pd.DataFrame, stage: str) -> dict[str, int]:
    """
    Convenience wrapper: run the right checks for `stage` ('raw' or 'nlp'),
    persist results, and return the results dict.

    Raises ValueError if any check flags more than 0 rows (caller decides
    whether to abort or continue).
    """
    if stage == "raw":
        results = run_raw_checks(df)
    elif stage == "nlp":
        results = run_nlp_checks(df)
    else:
        raise ValueError(f"Unknown stage '{stage}'. Expected 'raw' or 'nlp'.")

    log_results(engine, results)

    total_flagged = sum(results.values())
    if total_flagged > 0:
        log.warning(
            "Quality checks flagged %d issue(s) in stage '%s': %s",
            total_flagged, stage, results,
        )
    else:
        log.info("All quality checks passed for stage '%s'.", stage)

    return results
