"""Local reviewer persistence with one editable record per reviewer and sample."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

LABELS = ("SUPPORTED", "REFUTED", "NEI", "AMBIGUOUS / NEEDS REVIEW")
REASONS = ("Missing outcome", "Population mismatch", "Timeframe mismatch", "Partial evidence",
           "Uncertain findings", "Negation", "Other")
ROLES = ("reviewer", "adjudicator")


def validate(record, sample_ids):
    if record["sample_id"] not in sample_ids or record["label"] not in LABELS:
        raise ValueError("Unknown sample or invalid label.")
    if (record["role"] not in ROLES or not isinstance(record["reviewer_id"], str)
        or not record["reviewer_id"].strip() or record["reviewer_id"] != record["reviewer_id"].strip()
        or record["human_attestation"] is not True):
        raise ValueError("A named human reviewer and explicit attestation are required.")
    if (type(record["relevant"]) is not bool or not isinstance(record["rationale"], str)
        or not isinstance(record["reasons"], list) or any(reason not in REASONS for reason in record["reasons"])):
        raise ValueError("Invalid annotation fields.")
    if record["role"] == "adjudicator" and not record["rationale"].strip():
        raise ValueError("Adjudication needs a rationale.")


def connect(path):
    db = sqlite3.connect(path, timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS annotation (
        queue_hash TEXT, sample_id TEXT, reviewer_id TEXT, payload TEXT NOT NULL,
        PRIMARY KEY(queue_hash, sample_id, reviewer_id)
    )""")
    return db


def save(path, queue_hash, record, sample_ids):
    validate(record, sample_ids)
    with closing(connect(path)) as db, db:
        db.execute("""INSERT INTO annotation VALUES (?, ?, ?, ?)
                      ON CONFLICT(queue_hash,sample_id,reviewer_id) DO UPDATE SET payload=excluded.payload""",
                   (queue_hash, record["sample_id"], record["reviewer_id"],
                    json.dumps({**record, "updated_utc": datetime.now(timezone.utc).isoformat()})))


def records(path, queue_hash):
    with closing(connect(path)) as db:
        rows = db.execute("SELECT payload FROM annotation WHERE queue_hash=? ORDER BY sample_id,reviewer_id",
                          (queue_hash,)).fetchall()
    return [json.loads(row[0]) for row in rows]
