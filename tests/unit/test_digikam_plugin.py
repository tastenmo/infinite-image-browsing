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
from types import ModuleType, SimpleNamespace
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
        abspath="/photos/image.jpg",
        album=SimpleNamespace(relativePath="/holiday", caption="Holiday"),
        tags=[
            FakeTag("Alice", {"person"}, "People/Alice"),
            FakeTag("Clouds"),
            FakeTag("Color Label Red", {"internalTag"}),
            FakeTag("Pick Label Accepted", {"internalTag"}),
        ],
        information=SimpleNamespace(rating=4),
        position=(48.1234, -5.6789, 15.0),
        titles={"en": "Sunset"},
        captions={("en", "Alice"): ("A caption", None)},
    )


class FakeDigiKam:
    def __init__(self, values):
        class FakeImages:
            def __iter__(self):
                return iter([item for matches in values.values() for item in matches])

            def find(self, path):
                return values.get(path, [])

        self.images = FakeImages()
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
        self.assertEqual(refresh(self.conn, dk), (1, 1, 0))
        metadata = json.loads(self.conn.execute("SELECT metadata FROM digikam_metadata").fetchone()[0])
        self.assertEqual(metadata["persons"], ["People/Alice"])
        self.assertEqual(metadata["captions"][0]["text"], "A caption")
        self.assertEqual(metadata["faces"][0]["region"], {"x": 1, "y": 2, "width": 3, "height": 4})
        self.assertEqual(metadata["faces"][1]["person"], "Bob")
        self.assertEqual(metadata["color_label"], "Red")
        self.assertEqual(metadata["pick_label"], "Accepted")
        self.assertEqual(metadata["position"], {"latitude": 48.1234, "longitude": -5.6789, "altitude": 15.0})
        refresh(self.conn, dk)
        self.assertEqual(self.conn.execute("SELECT count FROM tag WHERE type = 'digiKam Rating'").fetchone()[0], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM image_tag WHERE tag_id = 1").fetchone()[0], 1)

    def test_metadata_without_position(self):
        catalog_image = image()
        catalog_image.position = None
        refresh(self.conn, FakeDigiKam({"/photos/image.jpg": [catalog_image]}))
        metadata = json.loads(self.conn.execute("SELECT metadata FROM digikam_metadata").fetchone()[0])
        self.assertIsNone(metadata["position"])

    def test_no_matches_does_not_remove_existing_metadata(self):
        refresh(self.conn, FakeDigiKam({"/photos/image.jpg": [image()]}))
        with self.assertRaisesRegex(ValueError, "No indexed images matched"):
            refresh(self.conn, FakeDigiKam({}))
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM digikam_metadata").fetchone()[0], 1)

    def test_rejects_bad_regions(self):
        with self.assertRaises(ValueError):
            _region('<rect x="1" y="2" width="0" height="4"/>')

    def test_unconfirmed_face_is_not_identified(self):
        dk = FakeDigiKam({"/photos/image.jpg": [image()]})
        dk.tags[3] = FakeTag("Unknown", {"person", "unknownPerson"})
        dk.session.execute = lambda *args: [(3, "tagRegion", '<rect x="1" y="2" width="3" height="4"/>')]
        refresh(self.conn, dk)
        metadata = json.loads(self.conn.execute("SELECT metadata FROM digikam_metadata").fetchone()[0])
        self.assertNotIn("Unknown", metadata["persons"])
        self.assertFalse(metadata["faces"][0]["confirmed"])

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

    def test_refresh_indexes_new_local_catalog_media_before_metadata(self):
        from PIL import Image as PILImage

        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "catalog-photo.png")
            PILImage.new("RGB", (4, 4)).save(path)
            catalog_image = image()
            catalog_image.abspath = path
            conn = sqlite3.connect(":memory:")
            conn.executescript("""
                CREATE TABLE image (id INTEGER PRIMARY KEY, path TEXT UNIQUE, exif TEXT,
                                    exif_edited INTEGER DEFAULT 0, size INTEGER, date TEXT);
                CREATE TABLE tag (id INTEGER PRIMARY KEY, name TEXT, score INTEGER, type TEXT,
                                  count INTEGER, color TEXT, UNIQUE(name, type));
                CREATE TABLE image_tag (image_id INTEGER, tag_id INTEGER, created_at TEXT,
                                        PRIMARY KEY (image_id, tag_id));
                CREATE TABLE global_setting (setting_json TEXT, name TEXT PRIMARY KEY,
                                             created_time TEXT, modified_time TEXT);
            """)
            try:
                matched, indexed, added = refresh(
                    conn, FakeDigiKam({path: [catalog_image]})
                )
                self.assertEqual((matched, indexed, added), (1, 1, 1))
                self.assertEqual(conn.execute("SELECT path FROM image").fetchone()[0], path)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM digikam_metadata").fetchone()[0], 1)
                self.assertGreater(
                    conn.execute(
                        "SELECT COUNT(*) FROM tag WHERE type LIKE 'digiKam %'"
                    ).fetchone()[0],
                    0,
                )
            finally:
                conn.close()

    def test_rebuild_keeps_digikam_tags_and_removes_generated_tags(self):
        from scripts.iib.db import update_image_data as index_module

        self.conn.execute(
            "INSERT INTO tag VALUES (2, 'Winter', 0, 'digiKam Tag', 1, '')"
        )
        self.conn.execute(
            "INSERT INTO tag VALUES (3, 'Model X', 0, 'Model', 1, '')"
        )
        self.conn.execute("INSERT INTO image_tag (image_id, tag_id) VALUES (1, 2)")
        self.conn.execute("INSERT INTO image_tag (image_id, tag_id) VALUES (1, 3)")
        with patch.object(index_module.DataBase, "get_conn", return_value=self.conn), \
             patch.object(index_module, "update_image_data") as update:
            index_module.rebuild_image_index([])

        self.assertEqual(
            self.conn.execute(
                "SELECT name FROM tag WHERE type = 'digiKam Tag'"
            ).fetchone()[0],
            "Winter",
        )
        self.assertEqual(
            self.conn.execute(
                "SELECT COUNT(*) FROM image_tag WHERE image_id = 1 AND tag_id = 2"
            ).fetchone()[0],
            1,
        )
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM tag WHERE type = 'Model'").fetchone()[0],
            0,
        )
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM image_tag WHERE image_id = 1 AND tag_id = 3").fetchone()[0],
            0,
        )
        update.assert_called_once_with(search_dirs=[], is_rebuild=True)


class DigikamIntegrationTest(unittest.TestCase):
    def test_browser_search_matches_live_metadata(self):
        from contextlib import contextmanager

        from plugins.digikam_iib_plugin import browser

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "photo.jpg"
            path.write_bytes(b"image")
            image = SimpleNamespace(
                name="photo.jpg",
                abspath=str(path),
                album=SimpleNamespace(relativePath="/collection"),
                tags=[FakeTag("Winter", hierarchical="Places/Winter")],
                titles={"en": "Snowy landscape"},
                captions={("en", "owner"): ("A quiet winter scene", None)},
            )
            catalog = SimpleNamespace(images=[image])

            @contextmanager
            def open_fake_catalog(_database):
                yield catalog

            with patch.object(browser, "open_catalog", open_fake_catalog):
                files = browser.search_images("catalog.db", "winter")

            self.assertEqual(len(files), 1)
            self.assertEqual(files[0]["fullpath"], os.path.normpath(str(path)))
            self.assertEqual(files[0]["digikam_db"], str(Path("catalog.db").resolve()))

    def test_browser_opens_catalog_read_only(self):
        from plugins.digikam_iib_plugin.browser import is_path_in_catalog, open_catalog
        from sqlalchemy.exc import OperationalError

        class FakeDigikam:
            album_roots = []

            def __init__(self, engine):
                self.engine = engine
                self.albumRoots = self.album_roots

            def destroy(self):
                pass

        fake_module = ModuleType("digikamdb")
        fake_module.Digikam = FakeDigikam
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "digikam4.db"
            with sqlite3.connect(database) as conn:
                conn.execute("CREATE TABLE probe (value TEXT)")
                conn.execute("INSERT INTO probe VALUES ('readable')")

            with patch.dict(sys.modules, {"digikamdb": fake_module}):
                FakeDigikam.album_roots = [SimpleNamespace(abspath=directory)]
                with open_catalog(database) as catalog:
                    with catalog.engine.connect() as conn:
                        self.assertEqual(conn.exec_driver_sql("SELECT value FROM probe").scalar(), "readable")
                        with self.assertRaisesRegex(OperationalError, "readonly"):
                            conn.exec_driver_sql("INSERT INTO probe VALUES ('write')")
                self.assertTrue(is_path_in_catalog(database, Path(directory) / "image.jpg"))
                self.assertFalse(is_path_in_catalog(database, Path(directory).parent / "outside" / "image.jpg"))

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

    def test_config_and_refresh_endpoints(self):
        from contextlib import contextmanager
        from fastapi import FastAPI
        from scripts.iib import api
        from scripts.iib.db.datamodel import GlobalSetting

        conn = sqlite3.connect(":memory:")
        GlobalSetting.create_table(conn)
        fake_sync = ModuleType("plugins.digikam_iib_plugin.sync")
        fake_sync.refresh = lambda actual_conn, catalog: (2, 3, 7)
        catalog = object()
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "digikam4.db"
            database.touch()
            app = FastAPI()

            @contextmanager
            def open_fake_catalog(path):
                self.assertEqual(path, str(database.resolve()))
                yield catalog

            try:
                with patch.object(api.threading, "Timer"), \
                     patch.object(api, "init_worker"), \
                     patch.object(api.DataBase, "get_conn", return_value=conn), \
                     patch.object(api, "open_digikam_catalog", open_fake_catalog), \
                     patch.dict(sys.modules, {"plugins.digikam_iib_plugin.sync": fake_sync}):
                    api.infinite_image_browsing_api(app)
                    config_get = next(
                        route.endpoint for route in app.routes
                        if getattr(route, "path", "").endswith("/digikam/config")
                        and "GET" in getattr(route, "methods", set())
                    )
                    config_put = next(
                        route.endpoint for route in app.routes
                        if getattr(route, "path", "").endswith("/digikam/config")
                        and "PUT" in getattr(route, "methods", set())
                    )
                    refresh_endpoint = next(
                        route.endpoint for route in app.routes
                        if getattr(route, "path", "").endswith("/digikam/refresh_index")
                    )

                    saved = config_put(SimpleNamespace(database_path=str(database)))
                    self.assertEqual(saved["database_path"], str(database.resolve()))
                    self.assertEqual(config_get()["database_path"], str(database.resolve()))
                    self.assertEqual(
                        refresh_endpoint(),
                        {"matched": 2, "indexed": 3, "added": 7},
                    )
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
            self.assertEqual(refresh(conn, dk), (1, 1, 0))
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
                self.assertIn("metadata for 1 of 1", completed.stdout)
                with sqlite3.connect(target) as conn:
                    self.assertEqual(conn.execute("SELECT COUNT(*) FROM digikam_metadata").fetchone()[0], 1)
        finally:
            dk.destroy()


if __name__ == "__main__":
    unittest.main()
