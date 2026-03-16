"""
utils/database.py — SQLite database for storing results, trends, and logs.

Tables:
  reviews          — every analysed review
  processing_logs  — execution time logs (from decorators)

SQLite requires no installation — it's built into Python.
"""

import sqlite3
import os
from datetime import datetime

DB_PATH = "data/cinescope.db"


def get_connection():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    cur  = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            text         TEXT    NOT NULL,
            sentiment    TEXT    NOT NULL,
            confidence   REAL    NOT NULL,
            model_name   TEXT    NOT NULL,
            language     TEXT    NOT NULL DEFAULT 'english',
            source       TEXT    NOT NULL DEFAULT 'manual',
            movie_title  TEXT,
            analysed_at  TEXT    NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS processing_logs (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            function_name  TEXT NOT NULL,
            execution_ms   REAL NOT NULL,
            status         TEXT NOT NULL DEFAULT 'success',
            logged_at      TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_review(text: str, sentiment: str, confidence: float,
                model_name: str, language: str = 'english',
                source: str = 'manual', movie_title: str = None):
    """Persist a single classified review to the database."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO reviews (text, sentiment, confidence, model_name,
                             language, source, movie_title, analysed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (text[:2000], sentiment, round(confidence, 4),
          model_name, language, source, movie_title,
          datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()


def save_batch(reviews: list, model_name: str, language: str = 'english',
               source: str = 'batch', movie_title: str = None):
    """Persist a list of Review objects to the database."""
    conn = get_connection()
    now  = datetime.utcnow().isoformat()
    conn.executemany("""
        INSERT INTO reviews (text, sentiment, confidence, model_name,
                             language, source, movie_title, analysed_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, [
        (r.raw_text[:2000], r.sentiment_label, round(r.confidence, 4),
         model_name, language, source, movie_title, now)
        for r in reviews if r.sentiment_label
    ])
    conn.commit()
    conn.close()


def log_execution(function_name: str, execution_ms: float, status: str = 'success'):
    """Store a decorator log entry."""
    conn = get_connection()
    conn.execute("""
        INSERT INTO processing_logs (function_name, execution_ms, status, logged_at)
        VALUES (?, ?, ?, ?)
    """, (function_name, round(execution_ms, 2), status,
          datetime.utcnow().isoformat()))
    conn.commit()
    conn.close()


def get_trend_data(movie_title: str = None, model_name: str = None,
                   days: int = 30) -> list:
    """
    Return daily sentiment counts for trend chart.
    Filters by movie_title and/or model_name if provided.
    """
    conn  = get_connection()
    query = """
        SELECT DATE(analysed_at) as day,
               sentiment,
               COUNT(*)          as count
        FROM   reviews
        WHERE  analysed_at >= DATE('now', ?)
    """
    params = [f'-{days} days']

    if movie_title:
        query  += " AND movie_title = ?"
        params.append(movie_title)
    if model_name:
        query  += " AND model_name = ?"
        params.append(model_name)

    query += " GROUP BY day, sentiment ORDER BY day"
    rows   = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_reviews(limit: int = 500, model_name: str = None) -> list:
    """Fetch recent reviews for the history / export view."""
    conn   = get_connection()
    query  = "SELECT * FROM reviews"
    params = []
    if model_name:
        query += " WHERE model_name = ?"
        params.append(model_name)
    query += " ORDER BY analysed_at DESC LIMIT ?"
    params.append(limit)
    rows  = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_summary_stats() -> dict:
    """Return overall statistics across all stored reviews."""
    conn  = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    by_sentiment = conn.execute("""
        SELECT sentiment, COUNT(*) as count
        FROM reviews GROUP BY sentiment
    """).fetchall()
    by_model = conn.execute("""
        SELECT model_name, COUNT(*) as count
        FROM reviews GROUP BY model_name
    """).fetchall()
    conn.close()
    return {
        'total':        total,
        'by_sentiment': {r['sentiment']: r['count'] for r in by_sentiment},
        'by_model':     {r['model_name']: r['count'] for r in by_model},
    }