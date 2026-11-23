import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from xml.etree import ElementTree

from digikamdb import Digikam
from sqlalchemy import create_engine, text


TAG_PREFIX = "digiKam "


def _region(value):
    try:
        rect = ElementTree.fromstring(value)
        if rect.tag != "rect":
            raise ValueError("not a rectangle")
        result = {key: int(rect.attrib[key]) for key in ("x", "y", "width", "height")}
        if result["width"] <= 0 or result["height"] <= 0:
            raise ValueError("invalid rectangle dimensions")
        return result
    except (ElementTree.ParseError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid digiKam face region: {value!r}") from exc


def _face_records(dk, image):
    rows = dk.session.execute(
        text(
            "SELECT tagid, property, value FROM ImageTagProperties "
            "WHERE imageid = :imageid AND property IN "
            "('tagRegion', 'autodetectedFace', 'ignoredFace', 'autodetectedPerson')"
        ),
        {"imageid": image.id},
    )
    faces = []
    for tag_id, kind, value in rows:
        if kind == "autodetectedPerson":
            suggested_id, _, value = value.split(",", 2)
            tag_id = int(suggested_id)
        tag = dk.tags[tag_id]
        if kind == "tagRegion" and not any(
            prop in tag.properties for prop in ("person", "unknownPerson", "unconfirmedPerson", "ignoredPerson")
        ):
            continue
        faces.append({"person": tag.hierarchicalname(), "kind": kind, "region": _region(value)})
    return faces


def _metadata(dk, image):
    tags = []
    persons = []
    color_label = None
    pick_label = None
    for tag in image.tags:
        internal = "internalTag" in tag.properties
        if internal and tag.name.startswith("Color Label "):
            color_label = tag.name.removeprefix("Color Label ")
        elif internal and tag.name.startswith("Pick Label "):
            pick_label = tag.name.removeprefix("Pick Label ")
        elif not internal:
            tags.append(tag.hierarchicalname())
            if "person" in tag.properties:
                persons.append(tag.hierarchicalname())

    faces = _face_records(dk, image)
    for face in faces:
        if face["person"] not in persons and face["kind"] == "tagRegion":
            persons.append(face["person"])
    return {
        "tags": sorted(set(tags)),
        "persons": sorted(set(persons)),
        "rating": image.information.rating if image.information else None,
        "album": image.album.relativePath,
        "album_caption": image.album.caption,
        "color_label": color_label,
        "pick_label": pick_label,
        "titles": [{"language": language, "text": value} for language, value in image.titles.items()],
        "captions": [
            {"language": language, "author": author, "text": value, "date": date.isoformat() if date else None}
            for (language, author), (value, date) in image.captions.items()
        ],
        "faces": faces,
    }


def _index_tags(metadata):
    result = []
    for key, label in (("tags", "Tag"), ("persons", "Person")):
        result.extend((TAG_PREFIX + label, value) for value in metadata[key] if value)
    for key, label in (("album", "Album"), ("rating", "Rating"),
                       ("color_label", "Color Label"), ("pick_label", "Pick Label")):
        value = metadata[key]
        if value is not None and value != "" and not (key == "rating" and value < 0):
            result.append((TAG_PREFIX + label, str(value)))
    return set(result)


def refresh(conn, dk):
    images = conn.execute("SELECT id, path FROM image").fetchall()
    if not images:
        raise ValueError("The IIB index is empty. Index your image folders before refreshing digiKam metadata.")
    records = []
    for image_id, path in images:
        matches = dk.images.find(path)
        if len(matches) > 1:
            raise ValueError(f"Multiple digiKam entries match {path!r}; configure album roots before refreshing.")
        if matches:
            records.append((image_id, path, _metadata(dk, matches[0])))
    if not records:
        raise ValueError("No indexed images matched the digiKam database; check the database and album roots.")

    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS digikam_metadata (path TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
        conn.execute("DELETE FROM digikam_metadata")
        conn.execute(
            "DELETE FROM image_tag WHERE tag_id IN (SELECT id FROM tag WHERE type LIKE ?)",
            (TAG_PREFIX + "%",),
        )
        for image_id, path, metadata in records:
            conn.execute("INSERT INTO digikam_metadata (path, metadata) VALUES (?, ?)",
                         (path, json.dumps(metadata, ensure_ascii=False)))
            for tag_type, value in _index_tags(metadata):
                conn.execute(
                    "INSERT INTO tag (name, score, type, count, color) VALUES (?, 0, ?, 0, '') "
                    "ON CONFLICT(name, type) DO NOTHING",
                    (value, tag_type),
                )
                tag_id = conn.execute("SELECT id FROM tag WHERE name = ? AND type = ?", (value, tag_type)).fetchone()[0]
                conn.execute("INSERT OR IGNORE INTO image_tag (image_id, tag_id, created_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
                             (image_id, tag_id))
        conn.execute(
            "UPDATE tag SET count = (SELECT COUNT(*) FROM image_tag WHERE tag_id = tag.id) WHERE type LIKE ?",
            (TAG_PREFIX + "%",),
        )
    return len(records), len(images)


def main():
    parser = argparse.ArgumentParser(description="Refresh IIB metadata from a read-only digiKam SQLite catalog.")
    parser.add_argument("database", type=Path, help="Path to digiKam's digikam4.db")
    parser.add_argument("--iib-db", type=Path, help="Path to IIB's database (defaults to IIB_DB_PATH or iib.db)")
    parser.add_argument("--root", action="append", default=[], metavar="ID=PATH",
                        help="Override a digiKam album root ID with its local path; may be repeated")
    args = parser.parse_args()

    roots = {}
    for root in args.root:
        root_id, separator, path = root.partition("=")
        if not separator or not root_id.isdigit() or not path:
            parser.error("--root must be ID=PATH")
        roots[int(root_id)] = os.path.abspath(path)

    from scripts.iib.db.datamodel import DataBase

    source = args.database.expanduser().resolve(strict=True)
    target = (args.iib_db or Path(DataBase.get_db_file_path())).expanduser().resolve(strict=True)
    if source.samefile(target):
        parser.error("The digiKam and IIB databases must be different files")
    engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True),
    )
    try:
        dk = Digikam(engine, root_override={"paths": roots} if roots else None)
        try:
            with closing(sqlite3.connect(f"{target.as_uri()}?mode=rw", uri=True, timeout=30)) as conn:
                count, total = refresh(conn, dk)
        finally:
            dk.destroy()
    finally:
        engine.dispose()
    print(f"Refreshed digiKam metadata for {count} of {total} indexed IIB images.")
