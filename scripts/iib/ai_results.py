"""Path-keyed local AI results and searchable labels."""

import json
import math
import os
import re
from sqlite3 import Connection

from scripts.iib.ai_inference import score_to_stars

AI_TAG_TYPE = "AI Object"
AI_CAPTION_TAG_TYPE = "AI Caption"
AI_STARS_TAG_TYPE = "AI Stars"
AI_TAG_TYPES = (AI_TAG_TYPE, AI_CAPTION_TAG_TYPE, AI_STARS_TAG_TYPE)
TASKS = {"score", "caption", "objects"}
FORMAT_VERSION = 1


def create_table(conn: Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS ai_result (
            path TEXT NOT NULL,
            task TEXT NOT NULL,
            version INTEGER NOT NULL,
            value_json TEXT NOT NULL,
            model TEXT NOT NULL,
            revision TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (path, task)
        )"""
    )


def validate_result(result: dict) -> dict:
    if not isinstance(result, dict):
        raise ValueError("AI result must be an object")
    path = result.get("path")
    task = result.get("task")
    value = result.get("value")
    if not isinstance(path, str) or not path or not os.path.isabs(path):
        raise ValueError("AI result path must be absolute")
    if not isinstance(task, str) or task not in TASKS:
        raise ValueError("Unknown AI task")
    if type(result.get("version")) is not int or result["version"] != FORMAT_VERSION:
        raise ValueError("Unsupported AI result version")
    if not all(isinstance(result.get(key), str) and result[key]
               for key in ("model", "revision", "created_at")):
        raise ValueError("AI result requires model, revision and timestamp")
    if task == "score":
        if (not isinstance(value, dict) or type(value.get("score")) not in (int, float)
                or not math.isfinite(value["score"])
                or type(value.get("stars")) is not int
                or value["stars"] != score_to_stars(value["score"])):
            raise ValueError("Invalid AI score or star proposal")
    elif task == "caption":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("AI caption must be nonempty text")
    else:
        if (not isinstance(value, list) or
                any(not isinstance(item, str) or not item.strip() for item in value) or
                len({item.casefold() for item in value}) != len(value)):
            raise ValueError("AI object labels must be unique nonempty text")
    return {
        "path": os.path.normpath(path), "task": task, "version": FORMAT_VERSION,
        "value": value, "model": result["model"], "revision": result["revision"],
        "created_at": result["created_at"],
    }


def list_results(conn: Connection, path: str | None = None) -> list[dict]:
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ai_result'"
    ).fetchone():
        return []
    sql = "SELECT path, task, version, value_json, model, revision, created_at FROM ai_result"
    params = ()
    if path is not None:
        sql += " WHERE path = ?"
        params = (os.path.normpath(path),)
    sql += " ORDER BY path, task"
    return [
        {"path": row[0], "task": row[1], "version": row[2],
         "value": json.loads(row[3]), "model": row[4], "revision": row[5],
         "created_at": row[6]}
        for row in conn.execute(sql, params)
    ]


def save_result(conn: Connection, result: dict, *, overwrite: bool = True) -> bool:
    """Save in the caller's transaction and update the task's AI-owned tags."""
    result = validate_result(result)
    sql = """INSERT INTO ai_result
        (path, task, version, value_json, model, revision, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(path, task) """
    sql += ("""DO UPDATE SET version=excluded.version, value_json=excluded.value_json,
              model=excluded.model, revision=excluded.revision, created_at=excluded.created_at"""
            if overwrite else "DO NOTHING")
    cur = conn.execute(sql, (
        result["path"], result["task"], result["version"],
        json.dumps(result["value"], ensure_ascii=False, allow_nan=False),
        result["model"], result["revision"], result["created_at"],
    ))
    if not cur.rowcount:
        return False
    sync_result_tags(conn, result["path"], result["task"], result["value"])
    return True


def sync_result_tags(conn: Connection, path: str, task: str, value) -> None:
    if task == "objects":
        tag_type, labels = AI_TAG_TYPE, value
    elif task == "score":
        tag_type, labels = AI_STARS_TAG_TYPE, [str(value["stars"])]
    elif task == "caption":
        tag_type = AI_CAPTION_TAG_TYPE
        labels = sorted(set(re.findall(r"[^\W_]+(?:['\u2019][^\W_]+)*", value.casefold())))
    else:
        raise ValueError(f"Unknown AI task: {task}")

    image = conn.execute("SELECT id FROM image WHERE path = ?", (path,)).fetchone()
    if image is None:
        return
    image_id = image[0]
    old_ids = {row[0] for row in conn.execute(
        """SELECT tag.id FROM tag JOIN image_tag ON tag.id=image_tag.tag_id
           WHERE image_tag.image_id=? AND tag.type=?""", (image_id, tag_type)
    )}
    new_ids = set()
    for label in labels:
        conn.execute(
            """INSERT INTO tag(name, score, type, count, color) VALUES (?, 0, ?, 0, '')
               ON CONFLICT(name, type) DO NOTHING""", (label, tag_type)
        )
        tag_id = conn.execute(
            "SELECT id FROM tag WHERE name=? AND type=?", (label, tag_type)
        ).fetchone()[0]
        new_ids.add(tag_id)
    for tag_id in old_ids - new_ids:
        conn.execute(
            "DELETE FROM image_tag WHERE image_id=? AND tag_id=?", (image_id, tag_id)
        )
        conn.execute("UPDATE tag SET count=count-1 WHERE id=?", (tag_id,))
    for tag_id in new_ids - old_ids:
        conn.execute(
            "INSERT OR IGNORE INTO image_tag(image_id, tag_id, created_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
            (image_id, tag_id),
        )
        conn.execute("UPDATE tag SET count=count+1 WHERE id=?", (tag_id,))


def restore_result_tags(conn: Connection, path: str) -> None:
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ai_result'"
    ).fetchone():
        return
    rows = conn.execute(
        "SELECT task, value_json FROM ai_result WHERE path=?",
        (os.path.normpath(path),),
    ).fetchall()
    for task, value_json in rows:
        sync_result_tags(conn, path, task, json.loads(value_json))


def backfill_search_tags(conn: Connection) -> None:
    """Materialize caption and star tags from existing indexed AI results once."""
    conn.execute("CREATE TABLE IF NOT EXISTS ai_tag_migration (name TEXT PRIMARY KEY)")
    name = "caption_and_stars_v1"
    if conn.execute("SELECT 1 FROM ai_tag_migration WHERE name=?", (name,)).fetchone():
        return
    conn.execute("SAVEPOINT ai_tag_backfill")
    try:
        inserted = conn.execute(
            "INSERT OR IGNORE INTO ai_tag_migration(name) VALUES (?)", (name,)
        ).rowcount
        if inserted:
            rows = conn.execute(
                """SELECT ai_result.path, ai_result.task, ai_result.value_json
                   FROM ai_result JOIN image ON image.path=ai_result.path
                   WHERE ai_result.task IN ('caption', 'score')"""
            )
            for path, task, value_json in rows:
                sync_result_tags(conn, path, task, json.loads(value_json))
        conn.execute("RELEASE ai_tag_backfill")
    except Exception:
        conn.execute("ROLLBACK TO ai_tag_backfill")
        conn.execute("RELEASE ai_tag_backfill")
        raise
