"""
routes.py — API endpoints.

GET /report/summary  — overall sentiment breakdown (counts + percentages)
GET /report/trends   — sentiment counts grouped by date
GET /report/topics   — top 20 keywords across all records
GET /report/quality  — latest quality check stats
"""

import json
from collections import Counter

from flask import Blueprint, current_app, jsonify
from sqlalchemy import text

bp = Blueprint("report", __name__, url_prefix="/report")


def get_engine():
    return current_app.config["ENGINE"]


# ---------------------------------------------------------------------------
# GET /report/summary
# ---------------------------------------------------------------------------

@bp.get("/summary")
def summary():
    """
    Returns overall sentiment breakdown.

    Example response:
    {
      "total": 45615,
      "breakdown": {
        "POSITIVE": {"count": 28000, "percentage": 61.4},
        "NEGATIVE": {"count": 17615, "percentage": 38.6}
      }
    }
    """
    query = text("""
        SELECT sentiment_label, COUNT(*) AS cnt
        FROM   nlp_results
        GROUP  BY sentiment_label
        ORDER  BY cnt DESC
    """)
    with get_engine().connect() as conn:
        rows = conn.execute(query).fetchall()

    total = sum(r.cnt for r in rows)
    breakdown = {
        r.sentiment_label: {
            "count": r.cnt,
            "percentage": round(r.cnt / total * 100, 2) if total else 0,
        }
        for r in rows
    }
    return jsonify({"total": total, "breakdown": breakdown})


# ---------------------------------------------------------------------------
# GET /report/trends
# ---------------------------------------------------------------------------

@bp.get("/trends")
def trends():
    """
    Returns daily sentiment counts based on raw_records.created_at.

    Example response:
    {
      "trends": [
        {"date": "2024-01-15", "POSITIVE": 120, "NEGATIVE": 45},
        ...
      ]
    }
    """
    query = text("""
        SELECT
            DATE(r.created_at)  AS day,
            n.sentiment_label,
            COUNT(*)            AS cnt
        FROM   nlp_results n
        JOIN   raw_records  r USING (record_id)
        GROUP  BY day, n.sentiment_label
        ORDER  BY day
    """)
    with get_engine().connect() as conn:
        rows = conn.execute(query).fetchall()

    # Pivot: {date -> {label -> count}}
    pivoted: dict[str, dict] = {}
    for row in rows:
        day = str(row.day)
        pivoted.setdefault(day, {"date": day})
        pivoted[day][row.sentiment_label] = row.cnt

    return jsonify({"trends": list(pivoted.values())})


# ---------------------------------------------------------------------------
# GET /report/topics
# ---------------------------------------------------------------------------

@bp.get("/topics")
def topics():
    """
    Returns the top 20 keywords aggregated across all nlp_results.

    Example response:
    {
      "top_keywords": [
        {"keyword": "climate change", "score": 412},
        ...
      ]
    }
    """
    query = text("SELECT top_keywords FROM nlp_results")
    with get_engine().connect() as conn:
        rows = conn.execute(query).fetchall()

    counter: Counter = Counter()
    for row in rows:
        kws = row.top_keywords
        if isinstance(kws, str):
            kws = json.loads(kws)
        if isinstance(kws, list):
            counter.update(kws)

    top = [{"keyword": kw, "score": cnt} for kw, cnt in counter.most_common(20)]
    return jsonify({"top_keywords": top})


# ---------------------------------------------------------------------------
# GET /report/quality
# ---------------------------------------------------------------------------

@bp.get("/quality")
def quality():
    """
    Returns the most recent quality check run results.

    Example response:
    {
      "run_at": "2024-01-15T10:22:00Z",
      "checks": {
        "null_sentiment": 0,
        "score_out_of_range": 2,
        "schema_violation": 0,
        "null_raw_text": 0
      }
    }
    """
    query = text("""
        SELECT check_name, records_flagged, run_at
        FROM   quality_log
        WHERE  run_at = (SELECT MAX(run_at) FROM quality_log)
        ORDER  BY check_name
    """)
    with get_engine().connect() as conn:
        rows = conn.execute(query).fetchall()

    if not rows:
        return jsonify({"message": "No quality checks recorded yet."}), 404

    run_at = rows[0].run_at.isoformat() if rows[0].run_at else None
    checks = {r.check_name: r.records_flagged for r in rows}
    return jsonify({"run_at": run_at, "checks": checks})
