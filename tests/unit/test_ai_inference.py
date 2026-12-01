import math
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import piexif

from scripts.iib.ai_inference import (
    MUSIQ_FILENAME, _exif_gps, _format_joycaption_output, _gps_coordinates, _musiq_weights,
    build_joycaption_prompt, florence_phase, joycaption_phase, musiq_phase, object_labels,
    score_to_stars,
)


class AiInferenceTest(unittest.TestCase):
    def test_score_boundaries(self):
        for score, stars in (
            (-1, 0), (0, 1), (19.9, 1), (20, 2), (39.9, 2), (40, 3),
            (59.9, 3), (60, 4), (79.9, 4), (80, 5), (100, 5),
        ):
            with self.subTest(score=score):
                self.assertEqual(score_to_stars(score), stars)
        for score in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                score_to_stars(score)

    def test_object_labels_are_trimmed_and_deduplicated(self):
        self.assertEqual(object_labels({"labels": [" cat ", "CAT", "", "dog"]}), ["cat", "dog"])
        with self.assertRaises(ValueError):
            object_labels({"labels": [1]})

    def test_cuda_does_not_fall_back_to_cpu(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        with patch.dict(sys.modules, {"torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "select CPU explicitly"):
                with musiq_phase("cuda"):
                    pass

    def test_musiq_rejects_modified_cached_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pyiqa" / MUSIQ_FILENAME
            path.parent.mkdir()
            path.write_bytes(b"modified checkpoint")
            torch = types.SimpleNamespace(hub=types.SimpleNamespace(get_dir=lambda: directory))
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                _musiq_weights(torch)

    def test_florence_uses_decoded_string_and_local_image(self):
        calls = []

        class Inputs(dict):
            def to(self, device, dtype):
                calls.append((device, dtype))
                return self

        class Processor:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                self.assertFalse(kwargs["trust_remote_code"])
                return cls()

            def __call__(self, **kwargs):
                return Inputs()

            def batch_decode(self, ids, skip_special_tokens):
                return ["decoded"]

            def post_process_generation(self, text, task, image_size):
                self.assertions(text, task, image_size)
                return {task: {"labels": ["cat", "Cat"]} if task == "<OD>" else "A cat"}

            @staticmethod
            def assertions(text, task, image_size):
                assert text == "decoded"
                assert image_size == (3, 2)

        class Model:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                self.assertFalse(kwargs["trust_remote_code"])
                return cls()

            def to(self, device):
                return self

            def eval(self):
                return self

            def generate(self, **kwargs):
                return ["ids"]

        torch = types.SimpleNamespace(float16="float16", float32="float32", inference_mode=nullcontext)
        transformers = types.SimpleNamespace(AutoProcessor=Processor, Florence2ForConditionalGeneration=Model)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("RGB", (3, 2)).save(path)
            with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
                with florence_phase("cpu") as infer:
                    self.assertEqual(infer(str(path), "<OD>"), ["cat"])
                    self.assertEqual(infer(str(path), "<DETAILED_CAPTION>"), "A cat")
            self.assertEqual(calls, [("cpu", "float32"), ("cpu", "float32")])

    def test_joycaption_uses_chat_template_and_trims_prompt(self):
        calls = []
        decoded = ["A caption"]

        class Tensor:
            shape = (1, 3)

            def to(self, dtype):
                calls.append(("pixel_dtype", dtype))
                return self

        class Inputs(dict):
            def to(self, device):
                calls.append(("device", device))
                return self

        class Processor:
            tokenizer = None

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                self.assertFalse(kwargs["trust_remote_code"])
                obj = cls()
                obj.tokenizer = obj
                return obj

            def apply_chat_template(self, conversation, **kwargs):
                self.assertions(conversation, kwargs)
                calls.append(("prompt", conversation[1]["content"]))
                return "prompt"

            @staticmethod
            def assertions(conversation, kwargs):
                assert conversation[1]["role"] == "user"
                assert kwargs == {"tokenize": False, "add_generation_prompt": True}

            def __call__(self, **kwargs):
                assert kwargs["text"] == ["prompt"]
                return Inputs(input_ids=Tensor(), pixel_values=Tensor())

            def decode(self, ids, **kwargs):
                assert ids == [4, 5]
                return decoded[0]

        class Model:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                self.assertFalse(kwargs["trust_remote_code"])
                self.assertEqual(kwargs["device_map"], {"": 0})
                return cls()

            def eval(self):
                return self

            def generate(self, **kwargs):
                return [[1, 2, 3, 4, 5]]

        cuda = types.SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda: True,
            empty_cache=lambda: calls.append(("unload",)),
        )
        torch = types.SimpleNamespace(cuda=cuda, bfloat16="bf16", inference_mode=nullcontext)
        def quantization(**kwargs):
            self.assertEqual(kwargs["llm_int8_skip_modules"], ["vision_tower"])
            self.assertEqual(kwargs["bnb_4bit_quant_type"], "nf4")
            return kwargs

        transformers = types.SimpleNamespace(
            AutoProcessor=Processor, LlavaForConditionalGeneration=Model,
            BitsAndBytesConfig=quantization,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (3, 2)).save(path, exif=exif)
            gps_path = Path(directory) / "gps.jpg"
            gps = {
                piexif.GPSIFD.GPSLatitudeRef: b"S",
                piexif.GPSIFD.GPSLatitude: ((12, 1), (30, 1), (0, 1)),
                piexif.GPSIFD.GPSLongitudeRef: b"W",
                piexif.GPSIFD.GPSLongitude: ((100, 1), (15, 1), (0, 1)),
            }
            Image.new("RGB", (3, 2)).save(gps_path, exif=piexif.dump({"GPS": gps}))
            with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                    patch("scripts.iib.ai_inference.nearest_locality",
                          side_effect=lambda coordinates: f"Locality for {coordinates}"):
                with joycaption_phase("cuda") as infer:
                    self.assertEqual(infer(
                        str(path), tags=["beach"], position={"latitude": 51.5, "longitude": -9.5},
                    ), "A caption\n\nA caption")
                    self.assertEqual(infer(str(gps_path)), "A caption\n\nA caption")
                    self.assertEqual(infer(
                        str(gps_path), position={"latitude": 0.0, "longitude": 0.0},
                    ), "A caption\n\nA caption")
                    decoded[0] = " "
                    with self.assertRaisesRegex(ValueError, "empty title or caption"):
                        infer(str(path))
            self.assertIn("beach", calls[0][1])
            self.assertIn("Locality for (51.5, -9.5)", calls[0][1])
            self.assertNotIn("ANATOMY_STATUS", calls[0][1])
            self.assertIn("Locality for (-12.5, -100.25)", calls[6][1])
            self.assertIn("Locality for (0.0, 0.0)", calls[12][1])
            self.assertNotIn("-12.5", calls[12][1])
            self.assertEqual(calls[-1], ("unload",))
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            with joycaption_phase("cpu"):
                pass

    def test_joycaption_prompt_optional_context_and_anatomy(self):
        prompt = build_joycaption_prompt(["landscape"], ["Alice"], "Ireland")
        self.assertIn("Identified People: Alice", prompt)
        self.assertIn("Existing Album/Subject Tags: landscape", prompt)
        self.assertIn("Location: Ireland", prompt)
        self.assertIn("ANATOMY_STATUS: [OK]", prompt)
        self.assertIn("ANATOMY_STATUS: [ISSUES:", prompt)
        empty = build_joycaption_prompt([], check_anatomy=False)
        self.assertIn("No prior tags available", empty)
        self.assertNotIn("ANATOMY_STATUS", empty)
        with self.assertRaises(ValueError):
            build_joycaption_prompt("invalid")

    def test_joycaption_multi_person_prompt_omits_names(self):
        faces = [
            {"person": "Personen/Katrin", "kind": "tagRegion",
             "region": {"x": 1710, "y": 1084, "width": 206, "height": 271}},
            {"person": "Personen/Eva", "kind": "tagRegion",
             "region": {"x": 1439, "y": 1819, "width": 168, "height": 194}},
            {"person": "Personen/Other", "kind": "autodetectedPerson",
             "region": {"x": 100, "y": 100, "width": 5, "height": 5}},
            {"person": "Personen/Eva", "kind": "tagRegion", "confirmed": False,
             "region": {"x": 10, "y": 10, "width": 5, "height": 5}},
        ]
        with patch("scripts.iib.ai_inference.nearest_locality", return_value="Example, Region, Country (approximately 1.0 km from the GPS coordinates)") as lookup:
            prompt = build_joycaption_prompt(
                ["Personen/Eva", "Personen/Katrin", "/2025 Kroation"],
                ["Eva", "Katrin"], check_anatomy=False,
                faces=faces, image_size=(3000, 4000), coordinates=(45.5, -12.25),
            )
        lookup.assert_called_once_with((45.5, -12.25))
        self.assertNotIn("Eva", prompt)
        self.assertNotIn("Katrin", prompt)
        self.assertNotIn("face regions", prompt)
        self.assertNotIn("Other", prompt)
        self.assertIn("/2025 Kroation", prompt)
        self.assertIn("Do not name or identify people", prompt)
        self.assertIn("Approximate nearest known locality (not an exact address): Example, Region, Country", prompt)
        self.assertNotIn("45.500000", prompt)
        with patch("scripts.iib.ai_inference.nearest_locality", return_value="Eva, Country"):
            prompt = build_joycaption_prompt(
                ["Party with Eva", "Eva_Katrin", "Travel"], ["Eva", "Katrin"], location="Eva's home",
                coordinates=(45.5, -12.25),
            )
        self.assertNotIn("Eva", prompt)
        self.assertIn("Travel", prompt)

    def test_single_person_face_region_validation_is_preserved(self):
        faces = [{"person": "Personen/Eva", "kind": "tagRegion",
                  "region": {"x": 1439, "y": 1819, "width": 168, "height": 194}}]
        prompt = build_joycaption_prompt([], ["Eva"], faces=faces, image_size=(3000, 4000))
        self.assertIn("Eva: left 48.0%, top 45.5%, width 5.6%, height 4.8%", prompt)
        self.assertIn("Use face regions to match names to people", prompt)
        with self.assertRaisesRegex(ValueError, "outside"):
            build_joycaption_prompt([], ["Eva"], faces=faces, image_size=(10, 10))
        with self.assertRaisesRegex(ValueError, "image dimensions"):
            build_joycaption_prompt([], ["Eva"], faces=faces)

    def test_exif_gps_and_catalog_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gps.jpg"
            gps = {
                piexif.GPSIFD.GPSLatitudeRef: b"S",
                piexif.GPSIFD.GPSLatitude: ((12, 1), (30, 1), (0, 1)),
                piexif.GPSIFD.GPSLongitudeRef: b"W",
                piexif.GPSIFD.GPSLongitude: ((100, 1), (15, 1), (0, 1)),
            }
            Image.new("RGB", (4, 3)).save(path, exif=piexif.dump({"GPS": gps}))
            with Image.open(path) as image:
                self.assertEqual(_exif_gps(image), (-12.5, -100.25))
            self.assertEqual(_gps_coordinates({"latitude": 0.0, "longitude": 0.0}), (0.0, 0.0))
            self.assertIsNone(_gps_coordinates(None))
            for position in ({"latitude": 91, "longitude": 0},
                             {"latitude": 0, "longitude": None},
                             {"latitude": float("nan"), "longitude": 0}):
                with self.subTest(position=position):
                    self.assertIsNone(_gps_coordinates(position))

    def test_joycaption_anatomy_status_format(self):
        self.assertEqual(_format_joycaption_output("A house. ANATOMY_STATUS: [OK]", True),
                         "A house.\nANATOMY_STATUS: [OK]")
        self.assertEqual(_format_joycaption_output("A person.\nANATOMY_STATUS: [ISSUES: extra fingers]", True),
                         "A person.\nANATOMY_STATUS: [ISSUES: extra fingers]")
        self.assertEqual(_format_joycaption_output("Caption", False), "Caption")
        for value in ("Caption", "Caption ANATOMY_STATUS: [ISSUES: ]", "Caption ANATOMY_STATUS: [OK] extra"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _format_joycaption_output(value, True)


if __name__ == "__main__":
    unittest.main()
