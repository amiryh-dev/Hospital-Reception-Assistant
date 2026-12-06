"""Log every question/answer to SQLite (data/logs.db) for auditing and evaluation."""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

LOG_DB = Path(__file__).parent / "data" / "logs.db"


def log_result(result):
    conn = sqlite3.connect(LOG_DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS query_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT, asked_at TEXT, question TEXT, plan TEXT,
        agents TEXT, answer TEXT, reflection_score REAL, privacy REAL, passed INTEGER, revisions INTEGER)""")
    r = result["reflection"]
    conn.execute("INSERT INTO query_log (asked_at, question, plan, agents, answer, reflection_score, privacy, "
                 "passed, revisions) VALUES (?,?,?,?,?,?,?,?,?)",
                 (datetime.now().isoformat(timespec="seconds"), result["question"], json.dumps(result["plan"]),
                  json.dumps([a for a, _ in result["trace"]]), result["answer"], r["score"], r["privacy"],
                  int(r["passed"]), result["revisions"]))
    conn.commit()
    conn.close()
