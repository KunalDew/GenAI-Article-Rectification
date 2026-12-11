import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import litellm


DATABASE_PATH = Path(__file__).resolve().with_name("usage.sqlite3")


def estimate_cost_usd(
    model: str,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
) -> Optional[float]:
    if prompt_tokens is None or completion_tokens is None:
        return None

    model_info = litellm.get_model_info(model)
    input_rate = model_info.get("input_cost_per_token")
    output_rate = model_info.get("output_cost_per_token")
    if input_rate is None or output_rate is None:
        return None

    return prompt_tokens * float(input_rate) + completion_tokens * float(output_rate)


def record_usage(
    model: str,
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    estimated_cost_usd: Optional[float],
) -> None:
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    try:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS api_usage (
                    id INTEGER PRIMARY KEY,
                    occurred_at TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    estimated_cost_usd REAL
                )
                """
            )
            connection.execute(
                """
                INSERT INTO api_usage (
                    occurred_at, model, prompt_tokens, completion_tokens,
                    estimated_cost_usd
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    model,
                    prompt_tokens,
                    completion_tokens,
                    estimated_cost_usd,
                ),
            )
    finally:
        connection.close()


def get_usage_summary(model: str) -> Dict[str, Optional[float]]:
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS api_usage (
                id INTEGER PRIMARY KEY,
                occurred_at TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                estimated_cost_usd REAL
            )
            """
        )
        row = connection.execute(
            """
            SELECT COUNT(*),
                   COALESCE(SUM(prompt_tokens), 0),
                   COALESCE(SUM(completion_tokens), 0),
                   SUM(estimated_cost_usd),
                   COALESCE(SUM(estimated_cost_usd IS NULL), 0)
            FROM api_usage
            WHERE model = ?
            """,
            (model,),
        ).fetchone()
    finally:
        connection.close()

    return {
        "calls": row[0],
        "prompt_tokens": row[1],
        "completion_tokens": row[2],
        "estimated_cost_usd": row[3],
        "unpriced_calls": row[4],
    }
