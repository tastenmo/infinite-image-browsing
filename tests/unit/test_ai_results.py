import copy
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.iib.ai_results import backfill_search_tags, create_table, list_results, save_result
from scripts.iib.db.datamodel import DataBase, Image as DbImg, ImageTag
from scripts.iib.db.update_image_data import (
    _remove_stale_auto_tags, build_single_img_idx, rebuild_image_index,
)
from scripts.iib.userdata import UserDataError, export_user_data, import_user_data


def result(task, value):
    return {
        "path": "/photos/example.jpg", "task": task, "version": 1, "value": value,
        "model": "fixture", "revision": "revision", "created_at": "2026-01-01",
    }


class AiResultsTest(unittest.TestCase):
    def setUp(self):
        with patch.object(DataBase, "get_db_file_path", return_value=":memory:"):
            self.conn = DataBase.init()
        self.conn.execute(
            "INSERT INTO image (path, exif, exif_edited, size, date) VALUES (?, '', 0, 0, '')",
            ("/photos/example.jpg",),
        )
        self.conn.commit()

    def tearDown(self):
        self.conn.close()

    def tags_for(self, path):
        return self.conn.execute(
            """SELECT tag.type, tag.name FROM image
               JOIN image_tag ON image.id=image_tag.image_id
               JOIN tag ON tag.id=image_tag.tag_id
               WHERE image.path=? ORDER BY tag.type, tag.name""",
            (path,),
        ).fetchall()

    def test_caption_and_star_tags_update_and_preserve_other_tags(self):
        path = "/photos/example.jpg"
        save_result(self.conn, result("objects", ["cat"]))
        save_result(self.conn, result("caption", "Red, RED! Katzen's grün."))
        save_result(self.conn, result("score", {"score": 71.5, "stars": 4}))
        self.assertEqual(self.tags_for(path), [
            ("AI Caption", "grün"), ("AI Caption", "katzen's"),
            ("AI Caption", "red"), ("AI Object", "cat"), ("AI Stars", "4"),
        ])
        self.assertFalse(save_result(self.conn, result("caption", "ignored"), overwrite=False))
        save_result(self.conn, result("caption", "Blue red"))
        save_result(self.conn, result("score", {"score": 82.5, "stars": 5}))
        self.assertEqual(self.tags_for(path), [
            ("AI Caption", "blue"), ("AI Caption", "red"),
            ("AI Object", "cat"), ("AI Stars", "5"),
        ])
        self.assertEqual(self.conn.execute(
            "SELECT count FROM tag WHERE type='AI Caption' AND name='red'"
        ).fetchone()[0], 1)
        self.assertEqual(self.conn.execute(
            "SELECT count FROM tag WHERE type='AI Stars' AND name='4'"
        ).fetchone()[0], 0)
        _remove_stale_auto_tags(self.conn, 1)
        with patch.object(DataBase, "get_conn", return_value=self.conn), \
                patch("scripts.iib.db.update_image_data.update_image_data"):
            rebuild_image_index([])
        self.assertIn(("AI Stars", "5"), self.tags_for(path))
        self.assertIn(("AI Caption", "blue"), self.tags_for(path))

    def test_backfill_is_idempotent_and_rolls_back_on_invalid_result(self):
        self.conn.execute("DELETE FROM ai_tag_migration")
        for task, value in (("caption", '"Green green trees"'),
                            ("score", '{"score": 71.5, "stars": 4}')):
            self.conn.execute(
                "INSERT INTO ai_result VALUES (?, ?, 1, ?, 'm', 'r', 't')",
                ("/photos/example.jpg", task, value),
            )
        self.conn.execute(
            "UPDATE ai_result SET value_json='invalid' WHERE task='score'"
        )
        with self.assertRaises(ValueError):
            backfill_search_tags(self.conn)
        self.assertEqual(self.tags_for("/photos/example.jpg"), [])
        self.assertEqual(self.conn.execute(
            "SELECT COUNT(*) FROM ai_tag_migration"
        ).fetchone()[0], 0)
        self.conn.execute(
            """UPDATE ai_result SET value_json='{"score":71.5,"stars":4}' WHERE task='score'"""
        )
        backfill_search_tags(self.conn)
        backfill_search_tags(self.conn)
        self.assertEqual(self.tags_for("/photos/example.jpg"), [
            ("AI Caption", "green"), ("AI Caption", "trees"), ("AI Stars", "4"),
        ])
        self.assertEqual(self.conn.execute(
            "SELECT count FROM tag WHERE type='AI Caption' AND name='green'"
        ).fetchone()[0], 1)

    def test_star_and_caption_tags_filter_together(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "image.jpg")
            with open(path, "wb") as stream:
                stream.write(b"fixture")
            self.conn.execute("UPDATE image SET path=?", (path,))
            for task, value in (("caption", "Green tree"), ("score", {"score": 71, "stars": 4})):
                entry = result(task, value)
                entry["path"] = path
                save_result(self.conn, entry)
            ids = [row[0] for row in self.conn.execute(
                "SELECT id FROM tag WHERE (type='AI Caption' AND name='green') OR (type='AI Stars' AND name='4')"
            )]
            images, _ = ImageTag.get_images_by_tags(
                self.conn, {"and": ids, "or": [], "not": []}, folder_paths=[directory]
            )
            self.assertEqual(len(ids), 2)
            self.assertEqual([image.path for image in images], [path])

    def test_caption_and_score_are_searchable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "searched.jpg")
            with open(path, "wb") as stream:
                stream.write(b"fixture")
            self.conn.execute(
                "UPDATE image SET path = ? WHERE path = '/photos/example.jpg'",
                (path,),
            )
            self.conn.commit()
            save_result(self.conn, result("caption", "A red mountain at sunrise"))
            save_result(self.conn, result("score", {"score": 82.5, "stars": 5}))
            self.conn.execute(
                "UPDATE ai_result SET path = ? WHERE path = '/photos/example.jpg'",
                (path,),
            )
            self.conn.commit()

            caption_matches, _ = DbImg.find_by_substring(
                self.conn, "mountain", path_only=False
            )
            score_matches, _ = DbImg.find_by_substring(
                self.conn, "82.5", path_only=False
            )
            star_matches, _ = DbImg.find_by_substring(
                self.conn, "stars", path_only=False
            )
            path_only_matches, _ = DbImg.find_by_substring(
                self.conn, "mountain", path_only=True
            )

            self.assertEqual([image.path for image in caption_matches], [path])
            self.assertEqual([image.path for image in score_matches], [path])
            self.assertEqual([image.path for image in star_matches], [path])
            self.assertEqual(path_only_matches, [])

    def test_save_and_reprocess_preserves_other_tags_and_counts(self):
        conn = self.conn
        image_id = conn.execute("SELECT id FROM image").fetchone()[0]
        conn.execute("INSERT INTO tag(name, type, count) VALUES ('person', 'custom', 1)")
        tag_id = conn.execute("SELECT id FROM tag WHERE name='person'").fetchone()[0]
        conn.execute("INSERT INTO image_tag(image_id, tag_id) VALUES (?,?)", (image_id, tag_id))
        save_result(conn, result("objects", ["cat", "dog"]))
        self.assertFalse(save_result(conn, result("objects", ["bird"]), overwrite=False))
        save_result(conn, result("objects", ["dog", "bird"]))
        rows = conn.execute(
            "SELECT name, type, count FROM tag WHERE type IN ('AI Object', 'custom') ORDER BY name"
        ).fetchall()
        self.assertIn(("cat", "AI Object", 0), rows)
        self.assertIn(("dog", "AI Object", 1), rows)
        self.assertIn(("bird", "AI Object", 1), rows)
        self.assertIn(("person", "custom", 1), rows)
        _remove_stale_auto_tags(conn, image_id)
        self.assertEqual(conn.execute(
            "SELECT COUNT(*) FROM image_tag WHERE image_id=?", (image_id,)
        ).fetchone()[0], 3)
        with patch.object(DataBase, "get_conn", return_value=conn), \
                patch("scripts.iib.db.update_image_data.update_image_data"):
            rebuild_image_index([])
        self.assertEqual(conn.execute(
            "SELECT COUNT(*) FROM image_tag WHERE image_id=?", (image_id,)
        ).fetchone()[0], 3)

    def test_backup_restore_and_merge_policy(self):
        save_result(self.conn, result("objects", ["cat"]))
        save_result(self.conn, result("score", {"score": 80.0, "stars": 5}))
        doc = export_user_data(self.conn)
        other = self.conn
        other.execute("DELETE FROM ai_result")
        other.commit()
        self.assertEqual(import_user_data(other, doc, dry_run=True)["ai_results"]["added"], 2)
        self.assertEqual(list_results(other), [])
        import_user_data(other, doc)
        self.assertEqual(len(list_results(other)), 2)
        changed = copy.deepcopy(doc)
        next(x for x in changed["ai_results"] if x["task"] == "objects")["value"] = ["dog"]
        import_user_data(other, changed, mode="merge")
        self.assertEqual(next(x for x in list_results(other) if x["task"] == "objects")["value"], ["cat"])
        import_user_data(other, changed, mode="overwrite")
        self.assertEqual(next(x for x in list_results(other) if x["task"] == "objects")["value"], ["dog"])
        self.assertEqual(other.execute(
            """SELECT tag.name FROM tag JOIN image_tag ON tag.id=image_tag.tag_id
               WHERE tag.type='AI Object'"""
        ).fetchall(), [("dog",)])

    def test_invalid_backup_is_rejected(self):
        doc = export_user_data(self.conn)
        doc["ai_results"] = [result("score", {"score": 90, "stars": 2})]
        with self.assertRaises(UserDataError):
            import_user_data(self.conn, doc)
        self.assertEqual(list_results(self.conn), [])

    def test_backup_preview_does_not_create_result_table(self):
        doc = export_user_data(self.conn)
        doc["ai_results"] = [result("caption", "A caption")]
        self.conn.execute("DROP TABLE ai_result")
        self.conn.commit()
        self.assertEqual(import_user_data(self.conn, doc, dry_run=True)["ai_results"]["added"], 1)
        self.assertEqual(export_user_data(self.conn)["ai_results"], [])
        self.assertIsNone(self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='ai_result'"
        ).fetchone())
        import_user_data(self.conn, doc)
        self.assertEqual(len(list_results(self.conn)), 1)

    def test_unindexed_result_can_be_reattached(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "image.jpg")
            with open(path, "wb") as stream:
                stream.write(b"fixture")
            entry = result("objects", ["tree"])
            entry["path"] = path
            save_result(self.conn, entry)
            for task, value in (("caption", "Green tree"), ("score", {"score": 71, "stars": 4})):
                entry = result(task, value)
                entry["path"] = path
                save_result(self.conn, entry)
            with patch("scripts.iib.db.update_image_data.get_exif_data",
                       return_value=SimpleNamespace(params=None, raw_info="")):
                build_single_img_idx(self.conn, path, False, lambda _: None)
            self.assertEqual(self.conn.execute(
                "SELECT name FROM tag JOIN image_tag ON tag.id=image_tag.tag_id WHERE type='AI Object'"
            ).fetchall(), [("tree",)])
            self.assertEqual(self.tags_for(path), [
                ("AI Caption", "green"), ("AI Caption", "tree"),
                ("AI Object", "tree"), ("AI Stars", "4"),
            ])


if __name__ == "__main__":
    unittest.main()
