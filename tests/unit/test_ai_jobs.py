import os
import json
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image as PilImage

from scripts.iib import ai_jobs
from scripts.iib.ai_results import create_table, list_results
from scripts.iib.db.datamodel import DataBase, ImageTag, Tag, Image


class AiJobsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "test.db")
        self.path = os.path.join(self.tmp.name, "image.jpg")
        with open(self.path, "wb") as stream:
            stream.write(b"fixture")
        self.conn = sqlite3.connect(self.db, check_same_thread=False)
        Image.create_table(self.conn)
        ImageTag.create_table(self.conn)
        Tag.create_table(self.conn)
        create_table(self.conn)
        self.conn.commit()
        self.get_conn = patch.object(DataBase, "get_conn", return_value=self.conn)
        self.get_conn.start()
        self.addCleanup(self.get_conn.stop)
        self.app = FastAPI()

        async def allow():
            return None

        def trust(path):
            if not path.startswith(self.tmp.name + os.sep):
                raise HTTPException(status_code=403, detail="untrusted")

        self.trust = trust
        ai_jobs.mount_ai_routes(
            self.app, "/db", allow, allow, trust, lambda album, recursive: [self.path],
            lambda conn, path: None,
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.conn.close()
        self.tmp.cleanup()

    def create_job(self, **kwargs):
        with patch.object(ai_jobs, "_launch"):
            response = self.client.post("/db/ai/jobs", json={"paths": [self.path], **kwargs})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["id"]

    def run_job(self, job_id, catalog_metadata=None):
        @contextmanager
        def musiq(device):
            yield lambda path: 64.0

        @contextmanager
        def florence(device):
            yield lambda path, task: "A caption" if task == "<DETAILED_CAPTION>" else ["cat"]

        with patch.object(DataBase, "init", side_effect=lambda: sqlite3.connect(self.db)), \
                patch.object(ai_jobs, "musiq_phase", musiq), \
                patch.object(ai_jobs, "florence_phase", florence):
            ai_jobs._run(job_id, self.trust, catalog_metadata)

    def test_job_persists_results_and_skips_completed(self):
        job_id = self.create_job()
        self.run_job(job_id)
        response = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(response["status"], "completed")
        self.assertEqual({item["status"] for item in response["items"]}, {"completed"})
        self.assertEqual({item["task"] for item in list_results(self.conn, self.path)},
                         {"score", "caption", "objects"})
        second = self.create_job()
        self.assertEqual(
            {item["status"] for item in self.client.get(f"/db/ai/jobs/{second}").json()["items"]},
            {"skipped"},
        )

    def test_caption_model_selection_persists_and_replaces_different_model(self):
        first = self.create_job(tasks=["caption", "objects"])
        self.run_job(first)
        joy_job = self.create_job(tasks=["caption", "objects"], caption_model="joycaption")
        job = self.client.get(f"/db/ai/jobs/{joy_job}").json()
        self.assertEqual(job["caption_model"], "joycaption")
        self.assertEqual({i["task"]: i["status"] for i in job["items"]},
                         {"caption": "pending", "objects": "skipped"})

        @contextmanager
        def joy(device):
            self.assertEqual(device, "cuda")
            yield lambda path, **kwargs: "Joy caption"

        with patch.object(DataBase, "init", side_effect=lambda: sqlite3.connect(self.db)), \
                patch.object(ai_jobs, "joycaption_phase", joy):
            ai_jobs._run(joy_job, self.trust)
        result = {item["task"]: item for item in list_results(self.conn, self.path)}
        self.assertEqual(result["caption"]["value"], "Joy caption")
        self.assertEqual(result["caption"]["model"], ai_jobs.JOY_MODEL)
        self.assertEqual(result["caption"]["revision"], ai_jobs.JOY_REVISION)
        self.assertEqual(result["objects"]["model"], ai_jobs.FLORENCE_MODEL)
        same = self.create_job(tasks=["caption"], caption_model="joycaption")
        self.assertEqual(self.client.get(f"/db/ai/jobs/{same}").json()["items"][0]["status"], "skipped")
        back = self.create_job(tasks=["caption"], caption_model="florence")
        self.assertEqual(self.client.get(f"/db/ai/jobs/{back}").json()["items"][0]["status"], "pending")
        self.assertEqual(self.client.post("/db/ai/jobs", json={
            "paths": [self.path], "tasks": ["caption"], "caption_model": "joycaption", "device": "cpu",
        }).status_code, 400)

    def test_old_job_schema_migrates_to_florence(self):
        old = sqlite3.connect(":memory:")
        self.addCleanup(old.close)
        old.execute("""CREATE TABLE ai_job (
            id TEXT PRIMARY KEY, status TEXT NOT NULL, device TEXT NOT NULL,
            reprocess INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            cancel_requested INTEGER NOT NULL DEFAULT 0, error TEXT
        )""")
        old.execute("INSERT INTO ai_job VALUES ('old','running','cuda',0,'a','a',0,NULL)")
        ai_jobs.recover_interrupted(old)
        self.assertEqual(ai_jobs._job(old, "old")["caption_model"], "florence")
        self.assertEqual(ai_jobs._job(old, "old")["check_anatomy"], 0)
        self.assertEqual(ai_jobs._job(old, "old")["status"], "interrupted")

    def test_joycaption_uses_per_image_metadata_and_persisted_anatomy_setting(self):
        second_path = os.path.join(self.tmp.name, "second.jpg")
        with open(second_path, "wb") as stream:
            stream.write(b"fixture")
        with patch.object(ai_jobs, "_launch"):
            response = self.client.post("/db/ai/jobs", json={
                "paths": [self.path, second_path], "tasks": ["caption"],
                "caption_model": "joycaption", "check_anatomy": False,
            })
        self.assertEqual(response.status_code, 200)
        job_id = response.json()["id"]
        self.assertEqual(response.json()["check_anatomy"], 0)
        calls = {}

        @contextmanager
        def joy(device):
            def infer(path, **kwargs):
                calls[path] = kwargs
                return "Caption"
            yield infer

        def metadata(conn, path):
            return ({"tags": ["Travel/Beach"], "persons": ["People/Alice"], "album": "/Ireland",
                     "faces": [{"person": "People/Alice", "kind": "tagRegion",
                                "region": {"x": 1, "y": 2, "width": 3, "height": 4}}],
                     "position": {"latitude": 51.5, "longitude": -9.5, "altitude": None}}
                    if path == self.path else None)

        ai_jobs.recover_interrupted(self.conn)
        with patch.object(ai_jobs, "_launch"):
            self.assertEqual(self.client.post(f"/db/ai/jobs/{job_id}/resume").status_code, 200)
        with patch.object(DataBase, "init", side_effect=lambda: sqlite3.connect(self.db)), \
                patch.object(ai_jobs, "joycaption_phase", joy):
            ai_jobs._run(job_id, self.trust, metadata)
        self.assertEqual(calls[self.path], {
            "tags": ["Travel/Beach", "/Ireland"], "location": None,
            "position": {"latitude": 51.5, "longitude": -9.5, "altitude": None},
        })
        self.assertEqual(calls[second_path], {
            "tags": [], "location": None, "position": None,
        })
        self.assertEqual(self.client.get(f"/db/ai/jobs/{job_id}").json()["status"], "completed")

    def test_path_trust_and_album_resolution(self):
        response = self.client.post("/db/ai/jobs", json={"paths": ["/outside/photo.jpg"]})
        self.assertEqual(response.status_code, 403)
        with patch.object(ai_jobs, "_launch"):
            response = self.client.post("/db/ai/jobs", json={"album_id": 1})
        self.assertEqual(response.status_code, 200)
        job = self.client.get(f"/db/ai/jobs/{response.json()['id']}").json()
        self.assertEqual({item["path"] for item in job["items"]}, {self.path})

    def test_failed_phase_can_be_resumed(self):
        job_id = self.create_job(tasks=["score"])
        @contextmanager
        def failure(device):
            raise RuntimeError("model unavailable")
            yield
        with patch.object(DataBase, "init", side_effect=lambda: sqlite3.connect(self.db)), \
                patch.object(ai_jobs, "musiq_phase", failure):
            ai_jobs._run(job_id, self.trust)
        job = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["items"][0]["error"], "model unavailable")
        with patch.object(ai_jobs, "_launch"):
            response = self.client.post(f"/db/ai/jobs/{job_id}/resume")
        self.assertEqual(response.status_code, 200)
        self.run_job(job_id)
        self.assertEqual(self.client.get(f"/db/ai/jobs/{job_id}").json()["status"], "completed")

    def test_cancel_and_restart_recovery(self):
        job_id = self.create_job()
        self.assertEqual(self.client.post(f"/db/ai/jobs/{job_id}/cancel").status_code, 200)
        self.run_job(job_id)
        self.assertEqual(self.client.get(f"/db/ai/jobs/{job_id}").json()["status"], "cancelled")
        other = self.create_job()
        ai_jobs.recover_interrupted(self.conn)
        self.assertEqual(self.client.get(f"/db/ai/jobs/{other}").json()["status"], "interrupted")

    @unittest.skipUnless(shutil.which("exiftool"), "ExifTool is not installed")
    def test_sidecar_preserves_embedded_and_catalog_metadata(self):
        PilImage.new("RGB", (10, 10), "red").save(self.path)
        subprocess.run(
            ["exiftool", "-overwrite_original", "-XMP-dc:Description=Human caption",
             "-XMP-dc:Subject=human keyword", "-XMP-xmp:Rating=0", self.path],
            check=True, capture_output=True,
        )
        with open(self.path, "rb") as stream:
            original = stream.read()
        job_id = self.create_job(write_sidecar=True)
        self.run_job(job_id, lambda conn, path: {
            "persons": ["People/Alice"], "tags": ["Travel/Paris"],
            "captions": [{"text": "Catalog caption"}], "rating": 3,
        })
        job = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(job["status"], "completed")
        self.assertEqual({item["task"] for item in job["items"]},
                         {"score", "caption", "objects", "sidecar"})
        sidecar = self.path + ".xmp"
        data = json.loads(subprocess.run(
            ["exiftool", "-j", "-XMP-dc:Subject", "-XMP-dc:Description",
             "-XMP-xmp:Rating", sidecar], capture_output=True, text=True, check=True,
        ).stdout)[0]
        self.assertEqual(set(data["Subject"]), {"human keyword", "People/Alice", "Travel/Paris", "cat"})
        self.assertNotIn("Description", data)
        self.assertNotIn("Rating", data)
        with open(sidecar, "rb") as stream:
            self.assertIn(b"People/Alice", stream.read())
        with open(self.path, "rb") as stream:
            self.assertEqual(stream.read(), original)

    @unittest.skipUnless(shutil.which("exiftool"), "ExifTool is not installed")
    def test_sidecar_conflict_keeps_results_and_can_resume(self):
        PilImage.new("RGB", (10, 10), "red").save(self.path)
        sidecar = self.path + ".xmp"
        with open(sidecar, "w", encoding="utf-8") as stream:
            stream.write("<invalid>")
        job_id = self.create_job(tasks=["score"], write_sidecar=True)
        self.run_job(job_id)
        job = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(job["status"], "failed")
        self.assertEqual(len(list_results(self.conn, self.path)), 1)
        self.assertEqual(next(item for item in job["items"] if item["task"] == "sidecar")["status"], "failed")
        with open(sidecar, encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "<invalid>")
        os.unlink(sidecar)
        with patch.object(ai_jobs, "_launch"):
            self.assertEqual(self.client.post(f"/db/ai/jobs/{job_id}/resume").status_code, 200)
        self.run_job(job_id)
        job = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(job["status"], "completed")
        data = json.loads(subprocess.run(
            ["exiftool", "-j", "-XMP-xmp:Rating", sidecar],
            capture_output=True, text=True, check=True,
        ).stdout)[0]
        self.assertEqual(data["Rating"], 4)

    def test_preview_identifies_ambiguous_sidecar(self):
        open(self.path + ".xmp", "w").close()
        open(os.path.splitext(self.path)[0] + ".xmp", "w").close()
        response = self.client.post("/db/ai/preview", json={"paths": [self.path], "write_sidecar": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["conflicts"], 1)
        self.assertIn("Both XMP", response.json()["examples"][0]["error"])

    def test_exiftool_is_required_before_sidecar_job_starts(self):
        with patch("scripts.iib.ai_jobs.shutil.which", return_value=None), patch.object(ai_jobs, "_launch"):
            response = self.client.post("/db/ai/jobs", json={"paths": [self.path], "write_sidecar": True})
        self.assertEqual(response.status_code, 501)
        self.assertIn("ExifTool", response.json()["detail"])

    @unittest.skipUnless(shutil.which("exiftool"), "ExifTool is not installed")
    def test_existing_png_description_is_not_overridden(self):
        from PIL.PngImagePlugin import PngInfo
        path = os.path.join(self.tmp.name, "image.png")
        pnginfo = PngInfo()
        pnginfo.add_text("Description", "Existing human caption")
        PilImage.new("RGB", (10, 10), "red").save(path, pnginfo=pnginfo)
        self.path = path
        job_id = self.create_job(tasks=["caption"], write_sidecar=True)
        self.run_job(job_id)
        job = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(job["status"], "completed")
        data = json.loads(subprocess.run(
            ["exiftool", "-j", "-XMP-dc:Description", path + ".xmp"],
            capture_output=True, text=True, check=True,
        ).stdout)[0]
        self.assertNotIn("Description", data)

    @unittest.skipUnless(shutil.which("exiftool"), "ExifTool is not installed")
    def test_existing_exif_description_is_not_overridden(self):
        PilImage.new("RGB", (10, 10), "red").save(self.path)
        subprocess.run(["exiftool", "-overwrite_original",
                        "-IFD0:ImageDescription=Human caption", self.path],
                       check=True, capture_output=True)
        job_id = self.create_job(tasks=["caption"], write_sidecar=True)
        self.run_job(job_id)
        self.assertEqual(self.client.get(f"/db/ai/jobs/{job_id}").json()["status"], "completed")
        data = json.loads(subprocess.run(
            ["exiftool", "-j", "-XMP-dc:Description", self.path + ".xmp"],
            capture_output=True, text=True, check=True,
        ).stdout)[0]
        self.assertNotIn("Description", data)

    @unittest.skipUnless(shutil.which("exiftool"), "ExifTool is not installed")
    def test_resume_reconciles_sidecar_after_partial_inference(self):
        PilImage.new("RGB", (10, 10), "red").save(self.path)
        job_id = self.create_job(tasks=["score", "caption"], write_sidecar=True)

        @contextmanager
        def good_score(device):
            yield lambda path: 64.0

        @contextmanager
        def failed_caption(device):
            raise RuntimeError("caption model unavailable")
            yield

        with patch.object(DataBase, "init", side_effect=lambda: sqlite3.connect(self.db)), \
                patch.object(ai_jobs, "musiq_phase", good_score), \
                patch.object(ai_jobs, "florence_phase", failed_caption):
            ai_jobs._run(job_id, self.trust)
        job = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(job["status"], "failed")
        self.assertEqual(next(item for item in job["items"] if item["task"] == "sidecar")["status"], "completed")
        with patch.object(ai_jobs, "_launch"):
            self.assertEqual(self.client.post(f"/db/ai/jobs/{job_id}/resume").status_code, 200)
        self.run_job(job_id)
        job = self.client.get(f"/db/ai/jobs/{job_id}").json()
        self.assertEqual(job["status"], "completed")
        data = json.loads(subprocess.run(
            ["exiftool", "-j", "-XMP-dc:Description", self.path + ".xmp"],
            capture_output=True, text=True, check=True,
        ).stdout)[0]
        self.assertEqual(data["Description"], "A caption")


if __name__ == "__main__":
    unittest.main()
