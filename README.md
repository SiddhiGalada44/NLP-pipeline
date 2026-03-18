# NLP Insights Pipeline — Text Analytics for Structured Reporting

A production-style NLP pipeline that ingests 50k+ tweets, classifies sentiment with DistilBERT, extracts named entities with spaCy, computes TF-IDF keywords, stores results in PostgreSQL with automated data quality checks, and exposes everything through a Flask REST API visualised in a single-page Chart.js dashboard — all containerised with Docker Compose.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Docker Compose                        │
│                                                              │
│  ┌─────────────┐    ┌──────────────────────────────────┐    │
│  │  HuggingFace │    │          pipeline service         │    │
│  │  tweet_eval  │───▶│  ingest.py  ──▶  process.py      │    │
│  │  (dataset)   │    │  (raw load)     (DistilBERT +    │    │
│  └─────────────┘    │                  spaCy + TF-IDF)  │    │
│                      │                  quality.py        │    │
│                      └────────────┬─────────────────────┘    │
│                                   │ writes                    │
│                      ┌────────────▼─────────────────────┐    │
│                      │           PostgreSQL               │    │
│                      │  raw_records │ nlp_results        │    │
│                      │  quality_log                       │    │
│                      └────────────┬─────────────────────┘    │
│                                   │ reads                     │
│                      ┌────────────▼─────────────────────┐    │
│                      │         Flask API (port 5000)     │    │
│                      │  /report/summary                  │    │
│                      │  /report/trends                   │    │
│                      │  /report/topics                   │    │
│                      │  /report/quality                  │    │
│                      └────────────┬─────────────────────┘    │
│                                   │ HTTP (fetch)              │
│                      ┌────────────▼─────────────────────┐    │
│                      │   frontend/index.html (Chart.js)  │    │
│                      └──────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────┘
```

---

## Database Schema

### `raw_records`
| Column | Type | Description |
|---|---|---|
| `record_id` | `SERIAL PRIMARY KEY` | Auto-incremented unique ID |
| `raw_text` | `TEXT` | Original tweet text |
| `source` | `VARCHAR(50)` | Dataset split identifier (e.g. `tweet_eval/train`) |
| `created_at` | `TIMESTAMP WITH TIME ZONE` | UTC timestamp of ingestion |

### `nlp_results`
| Column | Type | Description |
|---|---|---|
| `record_id` | `INTEGER PRIMARY KEY` | FK → `raw_records.record_id` |
| `sentiment_label` | `VARCHAR(10)` | `POSITIVE` or `NEGATIVE` |
| `sentiment_score` | `FLOAT` | Model confidence score in `[0, 1]` |
| `entities` | `JSONB` | Array of `{text, label}` NER entities |
| `top_keywords` | `JSONB` | Array of top TF-IDF keywords for the record's batch |

### `quality_log`
| Column | Type | Description |
|---|---|---|
| `id` | `SERIAL PRIMARY KEY` | Auto-incremented row ID |
| `check_name` | `VARCHAR(100)` | Name of the quality check (e.g. `null_sentiment`) |
| `records_flagged` | `INTEGER` | Number of records that failed the check |
| `run_at` | `TIMESTAMP WITH TIME ZONE` | UTC timestamp of the check run |

---

## How to Run Locally

**Prerequisites:** Docker and Docker Compose installed.

```bash
# 1. Clone the repo
git clone https://github.com/yourusername/nlp-insights-pipeline.git
cd nlp-insights-pipeline

# 2. (Optional) edit credentials
cp .env .env.local   # .env defaults work out of the box

# 3. Build and start all services
docker compose up --build
```

The pipeline service will:
1. Wait for PostgreSQL to be healthy
2. Download and ingest the `tweet_eval` dataset (~45k records)
3. Run DistilBERT sentiment + spaCy NER + TF-IDF on every record
4. Write quality check results to `quality_log`

The Flask API starts in parallel and is ready at `http://localhost:5000` once Postgres is healthy.

Open `frontend/index.html` in your browser (no server needed — it fetches from the API directly).

---

## API Reference

### `GET /report/summary`

Overall sentiment breakdown with counts and percentages.

```json
{
  "total": 45615,
  "breakdown": {
    "POSITIVE": { "count": 28000, "percentage": 61.4 },
    "NEGATIVE": { "count": 17615, "percentage": 38.6 }
  }
}
```

---

### `GET /report/trends`

Daily sentiment counts (based on ingestion timestamp).

```json
{
  "trends": [
    { "date": "2024-01-15", "POSITIVE": 120, "NEGATIVE": 45 },
    { "date": "2024-01-16", "POSITIVE": 98,  "NEGATIVE": 61 }
  ]
}
```

---

### `GET /report/topics`

Top 20 TF-IDF keywords aggregated across all processed records.

```json
{
  "top_keywords": [
    { "keyword": "climate change", "score": 412 },
    { "keyword": "breaking news",  "score": 380 },
    { "keyword": "stock market",   "score": 301 }
  ]
}
```

---

### `GET /report/quality`

Most recent data quality check results.

```json
{
  "run_at": "2024-01-15T10:22:00+00:00",
  "checks": {
    "null_sentiment":    0,
    "score_out_of_range": 2,
    "schema_violation":  0,
    "null_raw_text":     0
  }
}
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Dataset | HuggingFace `datasets` — `tweet_eval/sentiment` |
| Sentiment | `distilbert-base-uncased-finetuned-sst-2-english` |
| NER | spaCy `en_core_web_sm` |
| Keywords | scikit-learn `TfidfVectorizer` |
| Database | PostgreSQL 16 |
| ORM | SQLAlchemy 2 |
| API | Flask 3 + Flask-CORS |
| Frontend | Vanilla JS + Chart.js 4 |
| Container | Docker Compose |
