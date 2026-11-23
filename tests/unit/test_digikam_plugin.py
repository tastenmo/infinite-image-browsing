import asyncio
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if importlib.util.find_spec("digikamdb"):
    from plugins.digikam_iib_plugin.sync import _face_records, _region, refresh


class FakeTag:
    def __init__(self, name, properties=(), hierarchical=None):
        self.name = name
        self.properties = set(properties)
        self.hierarchical = hierarchical or name

    def hierarchicalname(self):
        return self.hierarchical


def image():
    return SimpleNamespace(
        id=1,
        album=SimpleNamespace(relativePath="/holiday", caption="Holiday"),
        tags=[
            FakeTag("Alice", {"person"}, "People/Alice"),
            FakeTag("Clouds"),
            FakeTag("Color Label Red", {"internalTag"}),
            FakeTag("Pick Label Accepted", {"internalTag"}),
        ],
        information=SimpleNamespace(rating=4),
        titles={"en": "Sunset"},
        captions={("en", "Alice"): ("A caption", None)},
    )


class FakeDigiKam:
    def __init__(self, values):
        self.images = SimpleNamespace(find=lambda path: values.get(path, []))
        self.tags = {1: FakeTag("Alice", {"person"}, "People/Alice"), 2: FakeTag("Bob")}
        self.session = SimpleNamespace(execute=lambda *args: [
            (1, "tagRegion", '<rect x="1" y="2" width="3" height="4"/>'),
            (1, "autodetectedPerson", '2,0,<rect x="5" y="6" width="7" height="8"/>'),
        ])


@unittest.skipUnless(importlib.util.find_spec("digikamdb"), "digikam-db is not installed")
class DigikamPluginTest(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.executescript("""
            CREATE TABLE image (id INTEGER PRIMARY KEY, path TEXT UNIQUE);
            CREATE TABLE tag (id INTEGER PRIMARY KEY, name TEXT, score INTEGER, type TEXT,
                              count INTEGER, color TEXT, UNIQUE(name, type));
            CREATE TABLE image_tag (image_id INTEGER, tag_id INTEGER, created_at TEXT,
                                    PRIMARY KEY (image_id, tag_id));
            INSERT INTO image VALUES (1, '/photos/image.jpg');
            INSERT INTO tag VALUES (1, 'user', 0, 'custom', 1, '');
            INSERT INTO image_tag (image_id, tag_id) VALUES (1, 1);
        """)

    def tearDown(self):
        self.conn.close()

    def test_refresh_and_repeat_preserve_other_tags(self):
        dk = FakeDigiKam({"/photos/image.jpg": [image()]})
        self.assertEqual(refresh(self.conn, dk), (1, 1))
        metadata = json.loads(self.conn.execute("SELECT metadata FROM digikam_metadata").fetchone()[0])
        self.assertEqual(metadata["persons"], ["People/Alice"])
        self.assertEqual(metadata["captions"][0]["text"], "A caption")
        self.assertEqual(metadata["faces"][0]["region"], {"x": 1, "y": 2, "width": 3, "height": 4})
        self.assertEqual(metadata["faces"][1]["person"], "Bob")
        self.assertEqual(metadata["color_label"], "Red")
        self.assertEqual(metadata["pick_label"], "Accepted")
        refresh(self.conn, dk)
        self.assertEqual(self.conn.execute("SELECT count FROM tag WHERE type = 'digiKam Rating'").fetchone()[0], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM image_tag WHERE tag_id = 1").fetchone()[0], 1)

    def test_no_matches_does_not_remove_existing_metadata(self):
        refresh(self.conn, FakeDigiKam({"/photos/image.jpg": [image()]}))
        with self.assertRaisesRegex(ValueError, "No indexed images matched"):
            refresh(self.conn, FakeDigiKam({}))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM digikam_metadata").fetchone()[0], 1)

    def test_rejects_bad_regions(self):
        with self.assertRaises(ValueError):
            _region('<rect x="1" y="2" width="0" height="4"/>')

    def test_failed_refresh_leaves_previous_metadata_intact(self):
        refresh(self.conn, FakeDigiKam({"/photos/image.jpg": [image()]}))
        invalid = FakeDigiKam({"/photos/image.jpg": [image()]})
        invalid.session.execute = lambda *args: [(1, "tagRegion", "invalid")]
        with self.assertRaises(ValueError):
            refresh(self.conn, invalid)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM digikam_metadata").fetchone()[0], 1)

    def test_write_failure_rolls_back_replacement(self):
        dk = FakeDigiKam({"/photos/image.jpg": [image()]})
        refresh(self.conn, dk)
        original_tags = self.conn.execute("SELECT COUNT(*) FROM image_tag").fetchone()[0]
        self.conn.execute("""
            CREATE TRIGGER reject_digikam_insert BEFORE INSERT ON digikam_metadata
            BEGIN SELECT RAISE(ABORT, 'test failure'); END
        """)
        with self.assertRaises(sqlite3.IntegrityError):
            refresh(self.conn, dk)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM digikam_metadata").fetchone()[0], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM image_tag").fetchone()[0], original_tags)

    def test_rejects_ambiguous_matches(self):
        with self.assertRaisesRegex(ValueError, "Multiple digiKam entries"):
            refresh(self.conn, FakeDigiKam({"/photos/image.jpg": [image(), image()]}))


class DigikamIntegrationTest(unittest.TestCase):
    def test_plugin_does_not_replace_generation_parser(self):
        from PIL import Image, PngImagePlugin
        from scripts.iib.parsers.index import parse_image_info

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "invoke.png")
            info = PngImagePlugin.PngInfo()
            info.add_text("invokeai_metadata", json.dumps({"positive_prompt": "a landscape"}))
            Image.new("RGB", (4, 4)).save(path, pnginfo=info)
            result = parse_image_info(path)
            self.assertEqual(result.params.meta["Source Identifier"], "InvokeAI")
            self.assertIn("a landscape", result.raw_info)

    def test_exif_endpoint_returns_imported_metadata(self):
        from fastapi import FastAPI
        from PIL import Image
        from scripts.iib import api

        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE digikam_metadata (path TEXT PRIMARY KEY, metadata TEXT NOT NULL)")
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, "test.png")
                Image.new("RGB", (2, 2)).save(path)
                conn.execute("INSERT INTO digikam_metadata VALUES (?, ?)", (path, '{"faces": []}'))
                app = FastAPI()
                with patch.object(api.threading, "Timer"), \
                     patch.object(api, "init_worker"), \
                     patch.object(api.DataBase, "get_conn", return_value=conn):
                    api.infinite_image_browsing_api(app)
                    route = next(route for route in app.routes if getattr(route, "path", "").endswith("/image_exif"))
                    result = asyncio.run(route.endpoint(path))
                self.assertEqual(json.loads(result["digiKam"]), {"faces": []})
        finally:
            conn.close()


class DigikamFixtureTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("IIB_DIGIKAM_TEST_DB") and importlib.util.find_spec("digikamdb"),
        "No public digiKam fixture or digikam-db configured",
    )
    def test_read_only_library_and_refresh(self):
        from digikamdb import Digikam
        from sqlalchemy import create_engine, text

        source = Path(os.environ["IIB_DIGIKAM_TEST_DB"]).resolve(strict=True)
        engine = create_engine(f"sqlite:///file:{source.as_posix()}?mode=ro&uri=true")
        dk = Digikam(engine, root_override={"paths": {1: tempfile.gettempdir()}})
        try:
            with self.assertRaises(Exception):
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM Images"))
            img = next(iter(dk.images))
            found = dk.images.find(img.abspath)
            self.assertEqual(found[0].id, img.id)
            self.assertIsInstance(_face_records(dk, img), list)
            conn = sqlite3.connect(":memory:")
            conn.executescript("""
                CREATE TABLE image (id INTEGER PRIMARY KEY, path TEXT UNIQUE);
                CREATE TABLE tag (id INTEGER PRIMARY KEY, name TEXT, score INTEGER, type TEXT,
                                  count INTEGER, color TEXT, UNIQUE(name, type));
                CREATE TABLE image_tag (image_id INTEGER, tag_id INTEGER, created_at TEXT,
                                        PRIMARY KEY (image_id, tag_id));
            """)
            conn.execute("INSERT INTO image VALUES (?, ?)", (1, img.abspath))
            self.assertEqual(refresh(conn, dk), (1, 1))
            metadata = json.loads(conn.execute("SELECT metadata FROM digikam_metadata").fetchone()[0])
            self.assertTrue(metadata["titles"])
            self.assertTrue(metadata["captions"])
            conn.close()
            with tempfile.TemporaryDirectory() as directory:
                escaped_source = Path(directory) / "digi#kam?.db"
                shutil.copyfile(source, escaped_source)
                target = Path(directory) / "iib.db"
                with sqlite3.connect(target) as conn:
                    conn.executescript("""
                        CREATE TABLE image (id INTEGER PRIMARY KEY, path TEXT UNIQUE);
                        CREATE TABLE tag (id INTEGER PRIMARY KEY, name TEXT, score INTEGER, type TEXT,
                                          count INTEGER, color TEXT, UNIQUE(name, type));
                        CREATE TABLE image_tag (image_id INTEGER, tag_id INTEGER, created_at TEXT,
                                                PRIMARY KEY (image_id, tag_id));
                    """)
                    conn.execute("INSERT INTO image VALUES (?, ?)", (1, img.abspath))
                completed = subprocess.run(
                    [sys.executable, "-m", "plugins.digikam_iib_plugin", str(escaped_source),
                     "--iib-db", str(target), "--root", f"1={tempfile.gettempdir()}"],
                    capture_output=True, text=True,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn("1 of 1", completed.stdout)
                with sqlite3.connect(target) as conn:
                    self.assertEqual(conn.execute("SELECT COUNT(*) FROM digikam_metadata").fetchone()[0], 1)
        finally:
            dk.destroy()


if __name__ == "__main__":
    unittest.main()
