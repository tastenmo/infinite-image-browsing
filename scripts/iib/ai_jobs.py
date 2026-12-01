"""Persistent, explicitly started local AI analysis jobs."""

import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from typing import Callable, Literal

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from scripts.iib.ai_inference import (
    FLORENCE_MODEL, FLORENCE_REVISION, JOY_MODEL, JOY_REVISION, MUSIQ_REVISION,
    florence_phase, joycaption_phase, musiq_phase, score_to_stars,
)
from scripts.iib.ai_results import FORMAT_VERSION, list_results, save_result
from scripts.iib.ai_sidecar import SidecarError, embedded_metadata, merge_sidecar, sidecar_path
from scripts.iib.db.datamodel import DataBase
from scripts.iib.logger import logger
from scripts.iib.tool import is_image_file

_model_lock = threading.Lock()


class AnalysisRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    album_id: int | None = None
    recursive: bool = False
    tasks: list[Literal["score", "caption", "objects"]] = Field(
        default_factory=lambda: ["score", "caption", "objects"]
    )
    device: Literal["cuda", "cpu"] = "cuda"
    caption_model: Literal["florence", "joycaption"] = "florence"
    check_anatomy: bool = False
    reprocess: bool = False
    write_sidecar: bool = False


def _now():
    return datetime.now(timezone.utc).isoformat()


def create_tables(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS ai_job (
        id TEXT PRIMARY KEY, status TEXT NOT NULL, device TEXT NOT NULL,
        reprocess INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
        cancel_requested INTEGER NOT NULL DEFAULT 0, error TEXT,
        caption_model TEXT NOT NULL DEFAULT 'florence',
        check_anatomy INTEGER NOT NULL DEFAULT 0
    )""")
    if "caption_model" not in {row[1] for row in conn.execute("PRAGMA table_info(ai_job)")}:
        conn.execute("ALTER TABLE ai_job ADD COLUMN caption_model TEXT NOT NULL DEFAULT 'florence'")
    if "check_anatomy" not in {row[1] for row in conn.execute("PRAGMA table_info(ai_job)")}:
        conn.execute("ALTER TABLE ai_job ADD COLUMN check_anatomy INTEGER NOT NULL DEFAULT 0")
    conn.execute("""CREATE TABLE IF NOT EXISTS ai_job_item (
        job_id TEXT NOT NULL, path TEXT NOT NULL, task TEXT NOT NULL,
        status TEXT NOT NULL, error TEXT, PRIMARY KEY(job_id, path, task)
    )""")


def recover_interrupted(conn):
    create_tables(conn)
    conn.execute(
        "UPDATE ai_job SET status='interrupted', updated_at=? WHERE status IN ('queued','running')",
        (_now(),),
    )
    conn.execute(
        """UPDATE ai_job_item SET status='pending' WHERE status='running'
           AND job_id IN (SELECT id FROM ai_job WHERE status='interrupted')"""
    )
    conn.commit()


def _job(conn, job_id):
    row = conn.execute(
        "SELECT id,status,device,reprocess,created_at,updated_at,cancel_requested,error,caption_model,check_anatomy FROM ai_job WHERE id=?",
        (job_id,),
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="AI job not found")
    items = conn.execute(
        "SELECT path,task,status,error FROM ai_job_item WHERE job_id=? ORDER BY path,task",
        (job_id,),
    ).fetchall()
    return dict(zip(
        ("id", "status", "device", "reprocess", "created_at", "updated_at", "cancel_requested", "error", "caption_model", "check_anatomy"),
        row,
    )) | {"items": [dict(zip(("path", "task", "status", "error"), item)) for item in items]}


def _job_summary(conn, job_id):
    row = conn.execute(
        "SELECT id,status,device,reprocess,created_at,updated_at,cancel_requested,error,caption_model,check_anatomy FROM ai_job WHERE id=?",
        (job_id,),
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="AI job not found")
    counts = dict(conn.execute(
        "SELECT status, COUNT(*) FROM ai_job_item WHERE job_id=? GROUP BY status", (job_id,)
    ))
    errors = conn.execute(
        """SELECT path,task,status,error FROM ai_job_item
           WHERE job_id=? AND error IS NOT NULL ORDER BY path,task LIMIT 50""", (job_id,)
    ).fetchall()
    return dict(zip(
        ("id", "status", "device", "reprocess", "created_at", "updated_at", "cancel_requested", "error", "caption_model", "check_anatomy"),
        row,
    )) | {"counts": counts, "items": [dict(zip(("path", "task", "status", "error"), item)) for item in errors]}


def _cancelled(conn, job_id):
    return bool(conn.execute("SELECT cancel_requested FROM ai_job WHERE id=?", (job_id,)).fetchone()[0])


def _state(conn, job_id, status, error=None):
    conn.execute(
        "UPDATE ai_job SET status=?,error=?,updated_at=? WHERE id=?",
        (status, error, _now(), job_id),
    )
    conn.commit()


def _write_sidecar(conn, job_id, path, validate_path, catalog_metadata):
    task_states = dict(conn.execute(
        "SELECT task,status FROM ai_job_item WHERE job_id=? AND path=? AND task <> 'sidecar'",
        (job_id, path),
    ))
    values = {row["task"]: row["value"] for row in list_results(conn, path)
              if task_states.get(row["task"]) in ("completed", "skipped")}
    if not values:
        raise ValueError("No completed AI results are available for the sidecar")
    validate_path(path)
    embedded = embedded_metadata(path)
    metadata = catalog_metadata(conn, path) if catalog_metadata else {}
    metadata = metadata or {}
    captions = [item.get("text", "") for item in metadata.get("captions", [])]
    captions += [value for key, value in embedded.items()
                 if any(key.startswith(prefix) for prefix in (
                     "XMP-dc:Description", "IPTC:Caption-Abstract", "EXIF:ImageDescription",
                     "PNG:Description", "PNG:Comment", "JPEG:Comment", "EXIF:UserComment",
                     "IFD0:ImageDescription", "ExifIFD:UserComment",
                 )) and isinstance(value, str)]
    caption = next((value for value in captions if isinstance(value, str) and value.strip()), None)
    title = next((value for key, value in embedded.items()
                  if key.startswith("XMP-dc:Title") and isinstance(value, str)), None)
    rating = metadata.get("rating")
    if type(rating) is not int or rating < 0:
        rating = None
    if any(key.rsplit(":", 1)[-1] in ("Rating", "RatingPercent") for key in embedded):
        rating = 0
    keywords = []
    for key in ("XMP-dc:Subject", "IPTC:Keywords"):
        value = embedded.get(key, [])
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ValueError(f"Unexpected embedded keyword format: {key}")
        keywords.extend(value)
    people = metadata.get("persons", [])
    if not isinstance(people, list) or any(not isinstance(person, str) for person in people):
        raise ValueError("Unexpected digiKam person metadata")
    keywords.extend(people)
    tags = metadata.get("tags", [])
    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
        raise ValueError("Unexpected digiKam tag metadata")
    keywords.extend(tags)
    keywords.extend(values.get("objects", []))
    score = values.get("score", {})
    return merge_sidecar(
        path, caption=values.get("caption"), keywords=keywords,
        score=score.get("score"), proposed_rating=score.get("stars"),
        existing_caption=caption, existing_title=title, existing_rating=rating, people=people,
        validate_write=validate_path,
    )


def _run(job_id: str, validate_path: Callable[[str], None], catalog_metadata=None):
    conn = DataBase.init()
    try:
        with _model_lock:
            if _cancelled(conn, job_id):
                _state(conn, job_id, "cancelled")
                return
            _state(conn, job_id, "running")
            job = _job(conn, job_id)
            florence_tasks = ("caption", "objects") if job["caption_model"] == "florence" else ("objects",)
            phases = [(musiq_phase, ("score",)), (florence_phase, florence_tasks)]
            if job["caption_model"] == "joycaption":
                phases.append((joycaption_phase, ("caption",)))
            for phase, tasks in phases:
                pending = conn.execute(
                    """SELECT path, task FROM ai_job_item WHERE job_id=? AND status='pending'
                       AND task IN ({}) ORDER BY path,task""".format(",".join("?" * len(tasks))),
                    (job_id, *tasks),
                ).fetchall()
                if not pending or _cancelled(conn, job_id):
                    continue
                try:
                    with phase(job["device"]) as infer:
                        for path, task in pending:
                            if _cancelled(conn, job_id):
                                break
                            try:
                                validate_path(path)
                                if not os.path.isfile(path) or not is_image_file(path):
                                    raise ValueError(f"Image is unavailable or unsupported: {path}")
                                conn.execute(
                                    "UPDATE ai_job_item SET status='running',error=NULL WHERE job_id=? AND path=? AND task=?",
                                    (job_id, path, task),
                                )
                                conn.commit()
                                if phase is joycaption_phase:
                                    metadata = catalog_metadata(conn, path) if catalog_metadata else None
                                    metadata = metadata if metadata is not None else {}
                                    tags = metadata.get("tags", [])
                                    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
                                        raise ValueError("Unexpected digiKam tag metadata")
                                    album = metadata.get("album")
                                    if album:
                                        if not isinstance(album, str):
                                            raise ValueError("Unexpected digiKam album metadata")
                                        tags = [*tags, album]
                                    value = infer(
                                        path, tags=tags, location=metadata.get("location"),
                                        position=metadata.get("position"),
                                    )
                                elif task == "score":
                                    value = infer(path)
                                else:
                                    value = infer(path, "<DETAILED_CAPTION>" if task == "caption" else "<OD>")
                                if task == "score":
                                    value = {"score": value, "stars": score_to_stars(value)}
                                validate_path(path)
                                save_result(conn, {
                                    "path": path, "task": task, "version": FORMAT_VERSION, "value": value,
                                    "model": ("pyiqa/musiq-koniq10k" if task == "score" else
                                              JOY_MODEL if phase is joycaption_phase else FLORENCE_MODEL),
                                    "revision": (MUSIQ_REVISION if task == "score" else
                                                 JOY_REVISION if phase is joycaption_phase else FLORENCE_REVISION),
                                    "created_at": _now(),
                                })
                                conn.execute(
                                    "UPDATE ai_job_item SET status='completed' WHERE job_id=? AND path=? AND task=?",
                                    (job_id, path, task),
                                )
                                conn.commit()
                            except Exception as exc:
                                conn.rollback()
                                logger.exception("AI analysis failed for %s (%s)", path, task)
                                conn.execute(
                                    "UPDATE ai_job_item SET status='failed',error=? WHERE job_id=? AND path=? AND task=?",
                                    (str(exc) or type(exc).__name__, job_id, path, task),
                                )
                                conn.commit()
                except Exception as exc:
                    conn.rollback()
                    logger.exception("Could not initialize AI model for job %s", job_id)
                    conn.executemany(
                        "UPDATE ai_job_item SET status='failed',error=? WHERE job_id=? AND path=? AND task=? AND status='pending'",
                        [(str(exc) or type(exc).__name__, job_id, path, task) for path, task in pending],
                    )
                    conn.commit()
            sidecars = conn.execute(
                "SELECT path FROM ai_job_item WHERE job_id=? AND task='sidecar' AND status='pending' ORDER BY path",
                (job_id,),
            ).fetchall()
            for (path,) in sidecars:
                if _cancelled(conn, job_id):
                    break
                try:
                    conn.execute(
                        "UPDATE ai_job_item SET status='running',error=NULL WHERE job_id=? AND path=? AND task='sidecar'",
                        (job_id, path),
                    )
                    conn.commit()
                    _write_sidecar(conn, job_id, path, validate_path, catalog_metadata)
                    conn.execute(
                        "UPDATE ai_job_item SET status='completed' WHERE job_id=? AND path=? AND task='sidecar'",
                        (job_id, path),
                    )
                    conn.commit()
                except Exception as exc:
                    conn.rollback()
                    logger.exception("AI sidecar write failed for %s", path)
                    conn.execute(
                        "UPDATE ai_job_item SET status='failed',error=? WHERE job_id=? AND path=? AND task='sidecar'",
                        (str(exc) or type(exc).__name__, job_id, path),
                    )
                    conn.commit()
            if _cancelled(conn, job_id):
                _state(conn, job_id, "cancelled")
            elif conn.execute(
                "SELECT 1 FROM ai_job_item WHERE job_id=? AND status='failed' LIMIT 1", (job_id,)
            ).fetchone():
                _state(conn, job_id, "failed")
            else:
                _state(conn, job_id, "completed")
    except Exception as exc:
        conn.rollback()
        logger.exception("AI job %s failed", job_id)
        _state(conn, job_id, "failed", str(exc) or type(exc).__name__)
    finally:
        conn.close()


def _launch(job_id, validate_path, catalog_metadata):
    threading.Thread(target=_run, args=(job_id, validate_path, catalog_metadata), daemon=True).start()


def mount_ai_routes(app, base, verify_secret, write_permission_required, check_write_trust, album_paths, catalog_metadata):
    recover_interrupted(DataBase.get_conn())

    def validate_path(path):
        if not os.path.isabs(path) or os.path.normpath(path) != path:
            raise HTTPException(status_code=400, detail=f"Expected a normalized absolute path: {path}")
        check_write_trust(path)

    def authorized_job(conn, job_id):
        job = _job(conn, job_id)
        for path in {item["path"] for item in job["items"]}:
            validate_path(path)
        return job

    def authorized_summary(conn, job_id):
        for (path,) in conn.execute(
            "SELECT DISTINCT path FROM ai_job_item WHERE job_id=?", (job_id,)
        ):
            validate_path(path)
        return _job_summary(conn, job_id)

    def resolve_paths(req):
        if req.album_id is not None and req.paths:
            raise HTTPException(status_code=400, detail="Choose either an album or explicit image paths")
        paths = list(dict.fromkeys(
            album_paths(req.album_id, req.recursive) if req.album_id is not None else req.paths
        ))
        tasks = list(dict.fromkeys(req.tasks))
        if not paths or not tasks:
            raise HTTPException(status_code=400, detail="At least one image and task are required")
        if "caption" in tasks and req.caption_model == "joycaption" and req.device != "cuda":
            raise HTTPException(status_code=400, detail="JoyCaption 4-bit requires CUDA; select CUDA or use Florence")
        if req.write_sidecar and not shutil.which("exiftool"):
            raise HTTPException(status_code=501, detail="ExifTool is required for XMP sidecar writes")
        for path in paths:
            validate_path(path)
        return paths, tasks

    @app.post(base + "/ai/preview", dependencies=[Depends(verify_secret), Depends(write_permission_required)])
    def preview(req: AnalysisRequest):
        paths, _ = resolve_paths(req)
        examples = []
        conflicts = 0
        existing = 0
        if req.write_sidecar:
            for path in paths:
                try:
                    destination = sidecar_path(path)
                    validate_path(str(destination))
                    present = destination.exists()
                    existing += int(present)
                    record = {"path": path, "sidecar": str(destination), "existing": present, "error": None}
                except (SidecarError, OSError) as exc:
                    conflicts += 1
                    record = {"path": path, "sidecar": None, "existing": False, "error": str(exc)}
                if len(examples) < 20:
                    examples.append(record)
        return {
            "count": len(paths), "paths": paths, "existing_sidecars": existing,
            "conflicts": conflicts, "examples": examples,
        }

    @app.post(base + "/ai/jobs", dependencies=[Depends(verify_secret), Depends(write_permission_required)])
    def start(req: AnalysisRequest):
        paths, tasks = resolve_paths(req)
        conn = DataBase.get_conn()
        job_id = uuid.uuid4().hex
        now = _now()
        conn.execute(
            "INSERT INTO ai_job(id,status,device,reprocess,created_at,updated_at,caption_model,check_anatomy) VALUES (?, 'queued', ?, ?, ?, ?, ?, ?)",
            (job_id, req.device, req.reprocess, now, now, req.caption_model, req.check_anatomy),
        )
        for path in paths:
            completed = {item["task"]: item for item in list_results(conn, path)}
            caption_model = JOY_MODEL if req.caption_model == "joycaption" else FLORENCE_MODEL
            conn.executemany(
                "INSERT INTO ai_job_item(job_id,path,task,status) VALUES (?,?,?,?)",
                [(job_id, path, task, "pending" if (
                    req.reprocess or task not in completed or
                    (task == "caption" and completed[task]["model"] != caption_model)
                ) else "skipped")
                 for task in tasks],
            )
            if req.write_sidecar:
                conn.execute(
                    "INSERT INTO ai_job_item(job_id,path,task,status) VALUES (?,?,'sidecar','pending')",
                    (job_id, path),
                )
        conn.commit()
        _launch(job_id, validate_path, catalog_metadata)
        return _job_summary(conn, job_id)

    @app.get(base + "/ai/jobs", dependencies=[Depends(verify_secret)])
    def jobs():
        conn = DataBase.get_conn()
        return [authorized_summary(conn, row[0]) for row in conn.execute(
            "SELECT id FROM ai_job ORDER BY created_at DESC LIMIT 20"
        )]

    @app.get(base + "/ai/jobs/{job_id}", dependencies=[Depends(verify_secret)])
    def get_job(job_id: str):
        return authorized_job(DataBase.get_conn(), job_id)

    @app.post(base + "/ai/jobs/{job_id}/cancel", dependencies=[Depends(verify_secret), Depends(write_permission_required)])
    def cancel(job_id: str):
        conn = DataBase.get_conn()
        job = authorized_job(conn, job_id)
        if job["status"] not in ("queued", "running"):
            raise HTTPException(status_code=409, detail="Job is not running")
        conn.execute("UPDATE ai_job SET cancel_requested=1,updated_at=? WHERE id=?", (_now(), job_id))
        conn.commit()
        return _job_summary(conn, job_id)

    @app.post(base + "/ai/jobs/{job_id}/resume", dependencies=[Depends(verify_secret), Depends(write_permission_required)])
    def resume(job_id: str):
        conn = DataBase.get_conn()
        job = authorized_job(conn, job_id)
        if job["status"] not in ("interrupted", "failed", "cancelled"):
            raise HTTPException(status_code=409, detail="Job cannot be resumed")
        for item in job["items"]:
            if item["status"] in ("failed", "running", "pending"):
                validate_path(item["path"])
        updated = conn.execute(
            """UPDATE ai_job SET status='queued',cancel_requested=0,error=NULL,updated_at=?
               WHERE id=? AND status IN ('interrupted','failed','cancelled')""",
            (_now(), job_id),
        )
        if not updated.rowcount:
            conn.rollback()
            raise HTTPException(status_code=409, detail="Job has already been resumed")
        conn.execute(
            """UPDATE ai_job_item SET status='pending',error=NULL
               WHERE job_id=? AND task='sidecar' AND status='completed'
               AND EXISTS (SELECT 1 FROM ai_job_item AS failed
                   WHERE failed.job_id=ai_job_item.job_id AND failed.path=ai_job_item.path
                     AND failed.task <> 'sidecar' AND failed.status IN ('failed','running','pending'))""",
            (job_id,),
        )
        conn.execute(
            "UPDATE ai_job_item SET status='pending',error=NULL WHERE job_id=? AND status IN ('failed','running')",
            (job_id,),
        )
        conn.commit()
        _launch(job_id, validate_path, catalog_metadata)
        return _job_summary(conn, job_id)

    @app.get(base + "/ai/results", dependencies=[Depends(verify_secret)])
    def results(path: str):
        validate_path(path)
        return list_results(DataBase.get_conn(), path)
