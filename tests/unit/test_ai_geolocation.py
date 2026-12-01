import importlib.util
import unittest
from unittest.mock import patch

from scripts.iib.ai_geolocation import _offline_geocoder, nearest_locality
from scripts.iib.ai_inference import build_joycaption_prompt

if importlib.util.find_spec("reverse_geocode"):
    import reverse_geocode


@unittest.skipUnless(importlib.util.find_spec("reverse_geocode"), "offline geocoder is not installed")
class AiGeolocationTest(unittest.TestCase):
    def test_known_localities_use_bundled_data(self):
        with patch.object(reverse_geocode, "urlopen", side_effect=AssertionError("unexpected network access")):
            london = nearest_locality((51.5074, -0.1278))
            paris = nearest_locality((48.8566, 2.3522))
            ocean = nearest_locality((0.0, 0.0))
        self.assertIn("London, England, United Kingdom", london)
        self.assertIn("approximately 0.", london)
        self.assertIn("Paris, Île-de-France, France", paris)
        self.assertIn("km from the GPS coordinates", ocean)
        self.assertNotIn("approximately 0.", ocean)
        prompt = build_joycaption_prompt([], check_anatomy=False, coordinates=(51.5074, -0.1278))
        self.assertIn("Approximate nearest known locality (not an exact address): London, England, United Kingdom", prompt)
        self.assertNotIn("51.5074", prompt)

    def test_missing_dataset_never_downloads(self):
        _offline_geocoder.cache_clear()
        try:
            with patch("scripts.iib.ai_geolocation.Path.is_file", return_value=False), \
                    patch.object(reverse_geocode, "urlopen", side_effect=AssertionError("unexpected network access")):
                with self.assertRaisesRegex(RuntimeError, "dataset is missing"):
                    _offline_geocoder()
        finally:
            _offline_geocoder.cache_clear()

    def test_dataset_disappearing_does_not_download(self):
        _offline_geocoder.cache_clear()
        try:
            with patch.object(reverse_geocode.os.path, "exists", return_value=False), \
                    patch.object(reverse_geocode, "urlopen", side_effect=AssertionError("unexpected network access")):
                with self.assertRaisesRegex(RuntimeError, "dataset is missing"):
                    _offline_geocoder()
        finally:
            _offline_geocoder.cache_clear()

    def test_bad_lookup_is_reported(self):
        with patch("scripts.iib.ai_geolocation._offline_geocoder") as geocoder:
            geocoder.return_value.query.return_value = [{"city": "London"}]
            with self.assertRaisesRegex(ValueError, "incomplete locality"):
                nearest_locality((51.5, -0.1))


if __name__ == "__main__":
    unittest.main()
