"""
process.py — NLP processing pipeline.

For each batch of raw_records:
  1. Sentiment classification  (DistilBERT fine-tuned on SST-2)
  2. Named entity recognition  (spaCy en_core_web_sm)
  3. TF-IDF top keywords       (per batch of 1000)

Results written to nlp_results table:
  record_id        INTEGER  (FK → raw_records)
  sentiment_label  VARCHAR(10)
  sentiment_score  FLOAT
  entities         JSONB
  top_keywords     JSONB

Quality checks run before every DB write.
"""

import json
import logging
import os

import pandas as pd
import spacy
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy import (
    Column, Float, Integer, String, Text,
    create_engine, text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Session
from tqdm import tqdm
from transformers import pipeline as hf_pipeline

from quality import create_quality_table, run_and_log

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
SPACY_MODEL     = "en_core_web_sm"
BATCH_SIZE      = 64    # sentiment inference batch size
TFIDF_CHUNK     = 1000  # records per TF-IDF window
TOP_K_KEYWORDS  = 20

# ---------------------------------------------------------------------------
# DB
# ---------------------------------------------------------------------------

def get_engine():
    url = (
        f"postgresql+psycopg2://"
        f"{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', 5432)}"
        f"/{os.environ['POSTGRES_DB']}"
    )
    return create_engine(url, pool_pre_ping=True)


class Base(DeclarativeBase):
    pass


class NlpResult(Base):
    __tablename__ = "nlp_results"

    record_id       = Column(Integer, primary_key=True)
    sentiment_label = Column(String(10), nullable=False)
    sentiment_score = Column(Float, nullable=False)
    entities        = Column(JSONB, nullable=False)
    top_keywords    = Column(JSONB, nullable=False)


def create_tables(engine):
    Base.metadata.create_all(engine)
    log.info("Table 'nlp_results' ready.")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_sentiment_model():
    log.info("Loading sentiment model: %s", SENTIMENT_MODEL)
    return hf_pipeline(
        "sentiment-analysis",
        model=SENTIMENT_MODEL,
        truncation=True,
        max_length=512,
        batch_size=BATCH_SIZE,
    )


def load_spacy_model():
    log.info("Loading spaCy model: %s", SPACY_MODEL)
    return spacy.load(SPACY_MODEL, disable=["parser", "tagger", "lemmatizer"])


# ---------------------------------------------------------------------------
# NLP steps
# ---------------------------------------------------------------------------

def run_sentiment(texts: list[str], classifier) -> list[dict]:
    """Return list of {label, score} dicts aligned with input texts."""
    results = []
    for out in tqdm(
        classifier(texts, batch_size=BATCH_SIZE),
        total=len(texts),
        desc="Sentiment",
        unit="rec",
        leave=False,
    ):
        results.append({"label": out["label"], "score": round(out["score"], 6)})
    return results


def run_ner(texts: list[str], nlp) -> list[list[dict]]:
    """Return list of entity lists aligned with input texts."""
    entity_lists = []
    for doc in tqdm(
        nlp.pipe(texts, batch_size=256),
        total=len(texts),
        desc="NER",
        unit="rec",
        leave=False,
    ):
        ents = [{"text": e.text, "label": e.label_} for e in doc.ents]
        entity_lists.append(ents)
    return entity_lists


def compute_tfidf_keywords(texts: list[str], top_k: int = TOP_K_KEYWORDS) -> list[str]:
    """Compute top-k TF-IDF keywords for a batch of texts."""
    if not texts:
        return []
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return []

    feature_names = vectorizer.get_feature_names_out()
    scores = tfidf_matrix.sum(axis=0).A1
    top_indices = scores.argsort()[::-1][:top_k]
    return [feature_names[i] for i in top_indices]


# ---------------------------------------------------------------------------
# Raw data fetch
# ---------------------------------------------------------------------------

def fetch_unprocessed(engine) -> pd.DataFrame:
    query = text("""
        SELECT r.record_id, r.raw_text
        FROM   raw_records r
        LEFT JOIN nlp_results n USING (record_id)
        WHERE  n.record_id IS NULL
        ORDER  BY r.record_id
    """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    log.info("Fetched %d unprocessed records.", len(df))
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process(engine, df: pd.DataFrame, classifier, nlp_model) -> None:
    total = len(df)
    if total == 0:
        log.info("No unprocessed records found — pipeline complete.")
        return

    texts      = df["raw_text"].tolist()
    record_ids = df["record_id"].tolist()

    log.info("Running sentiment classification on %d records …", total)
    sentiments = run_sentiment(texts, classifier)

    log.info("Running NER on %d records …", total)
    entities = run_ner(texts, nlp_model)

    # Assign TF-IDF keywords in chunks of TFIDF_CHUNK
    log.info("Computing TF-IDF keywords in chunks of %d …", TFIDF_CHUNK)
    keywords_per_record: list[list[str]] = []
    for start in range(0, total, TFIDF_CHUNK):
        chunk_texts = texts[start : start + TFIDF_CHUNK]
        chunk_kws   = compute_tfidf_keywords(chunk_texts)
        keywords_per_record.extend([chunk_kws] * len(chunk_texts))

    # Build result DataFrame
    result_df = pd.DataFrame({
        "record_id":       record_ids,
        "sentiment_label": [s["label"] for s in sentiments],
        "sentiment_score": [s["score"] for s in sentiments],
        "entities":        [json.dumps(e) for e in entities],
        "top_keywords":    [json.dumps(k) for k in keywords_per_record],
    })

    # Quality checks before write
    check_df = result_df.copy()
    check_df["entities"]     = entities       # use Python objects for checks
    check_df["top_keywords"] = keywords_per_record
    run_and_log(engine, check_df, stage="nlp")

    # Write to DB
    log.info("Writing %d NLP results to database …", len(result_df))
    records = result_df.to_dict(orient="records")

    with Session(engine) as session:
        for start in tqdm(range(0, len(records), 500), desc="Writing", unit="batch"):
            batch = records[start : start + 500]
            session.bulk_insert_mappings(NlpResult, batch)
            session.commit()

    log.info("Pipeline complete. %d records processed.", total)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    engine = get_engine()
    create_tables(engine)
    create_quality_table(engine)

    df = fetch_unprocessed(engine)

    classifier = load_sentiment_model()
    nlp_model  = load_spacy_model()

    process(engine, df, classifier, nlp_model)


if __name__ == "__main__":
    main()
