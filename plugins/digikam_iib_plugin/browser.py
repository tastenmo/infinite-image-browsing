"""Live, read-only browser access to a digiKam SQLite catalog."""

import os
import sqlite3
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from scripts.iib.tool import (
    get_created_date_by_stat,
    get_formatted_date,
    human_readable_size,
    is_media_file,
)


@contextmanager
def open_catalog(database):
    try:
        from digikamdb import Digikam
        from sqlalchemy import create_engine
    except ImportError as exc:
        raise RuntimeError(
            "digiKam browsing requires the optional 'digikam-db' dependency. "
            "Install it with: poetry install --extras digikam"
        ) from exc

    source = Path(database).expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"Not a digiKam database file: {source}")
    engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True),
    )
    dk = None
    try:
        dk = Digikam(engine)
        yield dk
    finally:
        try:
            if dk is not None:
                dk.destroy()
        finally:
            engine.dispose()


def _album_record(album):
    return {
        "id": album.id,
        "path": album.abspath,
        "name": os.path.basename(album.abspath.rstrip("/\\")) or album.abspath,
        "relative_path": album.relativePath,
        "parent_path": os.path.dirname(album.abspath.rstrip("/\\")),
        "caption": album.caption or "",
    }


def get_albums(database):
    with open_catalog(database) as dk:
        return [_album_record(album) for album in dk.albums if album.abspath]


def _file_record(image, database):
    path = image.abspath
    if not path or not os.path.isfile(path) or not is_media_file(path):
        return None
    stat = os.stat(path)
    return {
        "type": "file",
        "date": get_formatted_date(stat.st_mtime),
        "size": human_readable_size(stat.st_size),
        "name": os.path.basename(path),
        "bytes": stat.st_size,
        "created_time": get_created_date_by_stat(stat),
        "fullpath": os.path.normpath(path),
        "is_under_scanned_path": False,
        "digikam_db": str(Path(database).expanduser().resolve()),
    }


def get_album_files(database, album_id):
    with open_catalog(database) as dk:
        album = dk.albums[int(album_id)]
        return [
            info
            for image in dk.images.find(album.abspath)
            if image.album and image.album.id == album.id
            if (info := _file_record(image, database)) is not None
        ]


def search_images(database, query, limit=300):
    needle = query.casefold().strip()
    if not needle:
        return []

    ai_search_values = {}
    try:
        from scripts.iib.db.datamodel import DataBase
        conn = DataBase.get_conn()
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='ai_result'"
        ).fetchone():
            import json
            for path, task, value_json in conn.execute(
                "SELECT path, task, value_json FROM ai_result WHERE task IN ('caption', 'score')"
            ):
                try:
                    value = json.loads(value_json)
                except (TypeError, json.JSONDecodeError):
                    continue
                values = ai_search_values.setdefault(path, [])
                if task == "caption" and isinstance(value, str):
                    values.append(value)
                elif task == "score" and isinstance(value, dict):
                    if value.get("score") is not None:
                        values.append(str(value["score"]))
                    if value.get("stars") is not None:
                        values.append(str(value["stars"]))
                        values.append("{} star".format(value["stars"]))
                        values.append("{} stars".format(value["stars"]))
    except Exception:
        ai_search_values = {}

    files = []
    with open_catalog(database) as dk:
        for image in dk.images:
            path = image.abspath
            if not path or not image.album:
                continue
            searchable = [
                image.name,
                path,
                image.album.relativePath,
                *(tag.hierarchicalname() for tag in image.tags),
                *image.titles.values(),
                *(caption[0] for caption in image.captions.values()),
                *ai_search_values.get(os.path.normpath(path), []),
            ]
            if any(needle in str(value).casefold() for value in searchable if value):
                info = _file_record(image, database)
                if info is not None:
                    files.append(info)
                    if len(files) >= limit:
                        break
    return files


def get_image_metadata(database, path, *, allow_missing=False):
    normalized_path = os.path.normpath(path)
    with open_catalog(database) as dk:
        from plugins.digikam_iib_plugin.sync import _metadata

        matches = [image for image in dk.images.find(normalized_path) if image.abspath and os.path.normpath(image.abspath) == normalized_path]
        if len(matches) > 1:
            raise ValueError(f"Multiple digiKam entries match {normalized_path!r}.")
        if not matches:
            if allow_missing:
                return None
            raise ValueError(f"Image is not present in the digiKam database: {normalized_path}")
        return _metadata(dk, matches[0])


@lru_cache(maxsize=16)
def _album_roots(database, database_mtime_ns):
    with open_catalog(database) as dk:
        return tuple(
            os.path.normcase(os.path.realpath(root.abspath))
            for root in dk.albumRoots
            if root.abspath
        )


def is_path_in_catalog(database, path):
    source = Path(database).expanduser().resolve(strict=True)
    roots = _album_roots(str(source), source.stat().st_mtime_ns)
    normalized_path = os.path.normcase(os.path.realpath(path))
    for root in roots:
        try:
            if os.path.commonpath((normalized_path, root)) == root:
                return True
        except ValueError:
            continue
    return False
