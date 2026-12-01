import json
import errno
import math
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from lxml import etree

from scripts.iib.ai_sidecar import SidecarError, embedded_metadata, merge_sidecar, sidecar_path


@unittest.skipUnless(shutil.which("exiftool"), "ExifTool not installed")
class AiSidecarTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.image = Path(self.directory.name) / "photo.jpg"
        self.image.write_bytes(b"fixture")

    def tearDown(self):
        self.directory.cleanup()

    def exif(self, path):
        result = subprocess.run(
            ["exiftool", "-json", "-XMP-dc:Description", "-XMP-dc:Subject",
             "-XMP-xmp:Rating", str(path)],
            capture_output=True, text=True, check=True,
        )
        return json.loads(result.stdout)[0]

    def test_create_and_merge_without_replacing_human_values(self):
        path = merge_sidecar(
            str(self.image), caption="First caption", keywords=["cat", "sky"],
            score=76.4, proposed_rating=4, people=["People/Alice"],
        )
        self.assertEqual(path.name, "photo.jpg.xmp")
        content = path.read_text(encoding="utf-8")
        self.assertIn('xmlns:dc="http://purl.org/dc/elements/1.1/"', content)
        self.assertIn('xmlns:xmp="http://ns.adobe.com/xap/1.0/"', content)
        self.assertIn('xmlns:iib="https://infinite-image-browsing.org/ns/ai/1.0/"', content)
        self.assertNotIn("xmlns:ns0=", content)
        self.assertNotIn("xmlns:ns1=", content)
        self.assertNotIn("xmlns:ns2=", content)
        before = self.exif(path)
        self.assertEqual(before["Description"], "First caption")
        self.assertEqual(before["Subject"], ["cat", "sky"])
        self.assertEqual(before["Rating"], 4)
        merge_sidecar(
            str(self.image), caption="New caption", keywords=["cat", "tree"],
            score=88.0, proposed_rating=5,
        )
        after = self.exif(path)
        self.assertEqual(after["Description"], "First caption")
        self.assertEqual(after["Subject"], ["cat", "sky", "tree"])
        self.assertEqual(after["Rating"], 4)
        self.assertEqual(self.image.read_bytes(), b"fixture")

    def test_existing_catalog_rating_prevents_new_xmp_rating(self):
        path = merge_sidecar(
            str(self.image), caption="AI caption", existing_caption="human caption",
            proposed_rating=5, existing_rating=0,
        )
        result = self.exif(path)
        self.assertNotIn("Rating", result)
        self.assertNotIn("Description", result)
        self.assertIn(b"AI caption", path.read_bytes())

    def test_existing_zero_rating_and_other_fields_are_preserved(self):
        path = Path(str(self.image) + ".xmp")
        path.write_text(
            '<x:xmpmeta xmlns:x="adobe:ns:meta/" '
            'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
            '<rdf:RDF><rdf:Description rdf:about="" xmp:Rating="0">'
            '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
            '</rdf:li></rdf:Alt></dc:description>'
            '</rdf:Description></rdf:RDF></x:xmpmeta>', encoding="utf-8",
        )
        merge_sidecar(str(self.image), caption="AI caption", proposed_rating=4)
        result = self.exif(path)
        self.assertEqual(result["Description"], "AI caption")
        self.assertEqual(result["Rating"], 0)

    def test_updates_digikam_attribute_properties_and_preserves_metadata(self):
        path = Path(str(self.image) + ".xmp")
        path.write_text(
            '<?xpacket begin=""?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/" '
            'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
            'xmlns:ai="https://infinite-image-browsing.org/ns/ai/1.0/">'
            '<rdf:RDF><rdf:Description rdf:about="" xmp:Rating="3" '
            'ai:caption="old" ai:qualityScore="42" ai:proposedRating="3">'
            '<dc:description><rdf:Alt><rdf:li xml:lang="x-default">'
            'Human caption</rdf:li></rdf:Alt></dc:description>'
            '<dc:subject><rdf:Bag><rdf:li>Human tag</rdf:li></rdf:Bag></dc:subject>'
            '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>',
            encoding="utf-8",
        )
        merge_sidecar(
            str(self.image), caption="new", score=88.5, proposed_rating=5,
            keywords=["AI tag"], people=["People/Alice"],
        )
        root = etree.parse(str(path))
        ns = {"rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#"}
        description = root.find(".//rdf:Description", ns)
        ai = "https://infinite-image-browsing.org/ns/ai/1.0/"
        self.assertEqual(description.get(f"{{{ai}}}caption"), "new")
        self.assertEqual(description.get(f"{{{ai}}}qualityScore"), "88.5")
        self.assertEqual(description.get(f"{{{ai}}}proposedRating"), "5")
        self.assertEqual(description.find(f"{{{ai}}}knownPeople/rdf:Bag/rdf:li", ns).text, "People/Alice")
        data = self.exif(path)
        self.assertEqual(data["Description"], "Human caption")
        self.assertEqual(data["Rating"], 3)
        self.assertEqual(set(data["Subject"]), {"Human tag", "AI tag"})
        self.assertIn('<?xpacket end="w"?>', path.read_text(encoding="utf-8"))

    def test_rejects_duplicate_scalar_properties_without_writing(self):
        path = Path(str(self.image) + ".xmp")
        for duplicate in (
            '<ai:caption>duplicate</ai:caption>',
            '</rdf:Description><rdf:Description rdf:about="" ai:caption="duplicate">',
        ):
            content = (
                '<x:xmpmeta xmlns:x="adobe:ns:meta/" '
                'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
                'xmlns:ai="https://infinite-image-browsing.org/ns/ai/1.0/">'
                '<rdf:RDF><rdf:Description rdf:about="" ai:caption="original">'
                f'{duplicate}</rdf:Description></rdf:RDF></x:xmpmeta>'
            )
            path.write_text(content, encoding="utf-8")
            with self.subTest(duplicate=duplicate), self.assertRaisesRegex(SidecarError, "ambiguous"):
                merge_sidecar(str(self.image), caption="new")
            self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_rejects_structured_scalar_property_without_writing(self):
        path = Path(str(self.image) + ".xmp")
        content = (
            '<x:xmpmeta xmlns:x="adobe:ns:meta/" '
            'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:ai="https://infinite-image-browsing.org/ns/ai/1.0/">'
            '<rdf:RDF><rdf:Description rdf:about="">'
            '<ai:caption><rdf:Alt><rdf:li>original</rdf:li></rdf:Alt></ai:caption>'
            '</rdf:Description></rdf:RDF></x:xmpmeta>'
        )
        path.write_text(content, encoding="utf-8")
        with self.assertRaisesRegex(SidecarError, "structured"):
            merge_sidecar(str(self.image), caption="new")
        self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_detects_sidecar_change_before_replacement(self):
        path = merge_sidecar(str(self.image), caption="old")
        real_fsync = os.fsync

        def change_sidecar(fd):
            real_fsync(fd)
            path.write_bytes(b"external edit")

        with patch("scripts.iib.ai_sidecar.os.fsync", side_effect=change_sidecar):
            with self.assertRaisesRegex(SidecarError, "changed while writing"):
                merge_sidecar(str(self.image), caption="new")
        self.assertEqual(path.read_bytes(), b"external edit")

    def test_preserves_xmp_packet_processing_instructions(self):
        path = Path(str(self.image) + ".xmp")
        path.write_text(
            '<?xpacket begin=""?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/" '
            'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:RDF><rdf:Description rdf:about=""/></rdf:RDF></x:xmpmeta>'
            '<?xpacket end="w"?>', encoding="utf-8",
        )
        merge_sidecar(str(self.image), caption="caption")
        content = path.read_text(encoding="utf-8")
        self.assertIn('<?xpacket begin=""?>', content)
        self.assertIn('<?xpacket end="w"?>', content)
        self.assertEqual(self.exif(path)["Description"], "caption")

    def test_rejects_ambiguous_sidecar_names(self):
        Path(str(self.image) + ".xmp").touch()
        self.image.with_suffix(".xmp").touch()
        with self.assertRaisesRegex(SidecarError, "Both XMP"):
            sidecar_path(str(self.image))

    def test_rejects_shared_basename_sidecar(self):
        self.image.with_suffix(".png").touch()
        self.image.with_suffix(".xmp").touch()
        with self.assertRaisesRegex(SidecarError, "shared"):
            sidecar_path(str(self.image))

    def test_invalid_xmp_is_not_overwritten(self):
        path = Path(str(self.image) + ".xmp")
        path.write_text("<broken>", encoding="utf-8")
        with self.assertRaises(SidecarError):
            merge_sidecar(str(self.image), caption="AI caption")
        self.assertEqual(path.read_text(encoding="utf-8"), "<broken>")

    def test_invalid_score_or_rating_does_not_create_sidecar(self):
        for values in ({"score": math.nan}, {"proposed_rating": 6}, {"proposed_rating": 2.5}):
            with self.subTest(values=values), self.assertRaises(SidecarError):
                merge_sidecar(str(self.image), **values)
        self.assertFalse(Path(str(self.image) + ".xmp").exists())

    def test_refuses_sidecar_symlink(self):
        target = Path(self.directory.name) / "target.xmp"
        target.touch()
        Path(str(self.image) + ".xmp").symlink_to(target)
        with self.assertRaisesRegex(SidecarError, "not a regular file"):
            sidecar_path(str(self.image))

    def test_refuses_hard_linked_sidecar(self):
        path = Path(str(self.image) + ".xmp")
        path.touch()
        os.link(path, Path(self.directory.name) / "other.xmp")
        with self.assertRaisesRegex(SidecarError, "multiple hard links"):
            sidecar_path(str(self.image))

    def test_recoverable_microsoft_namespace_warning(self):
        Image.new("RGB", (10, 10), "red").save(self.image)
        xmp = (
            b'http://ns.adobe.com/xap/1.0/\x00'
            b'<x:xmpmeta xmlns:x="adobe:ns:meta/" '
            b'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            b'xmlns:MicrosoftPhoto="http://ns.microsoft.com/photo/1.0/" '
            b'xmlns:dc="http://purl.org/dc/elements/1.1/">'
            b'<rdf:RDF><rdf:Description rdf:about="" MicrosoftPhoto:Rating="75">'
            b'<dc:subject><rdf:Bag><rdf:li>person</rdf:li></rdf:Bag></dc:subject>'
            b'</rdf:Description></rdf:RDF></x:xmpmeta>'
        )
        data = self.image.read_bytes()
        self.image.write_bytes(data[:2] + b"\xff\xe1" + (len(xmp) + 2).to_bytes(2, "big") + xmp + data[2:])
        with self.assertLogs("scripts.iib.logger", level="WARNING") as logs:
            result = embedded_metadata(str(self.image))
        self.assertIn("Fixed incorrect URI for xmlns:MicrosoftPhoto", logs.output[0])
        self.assertEqual(result["XMP-dc:Subject"], "person")
        self.assertEqual(result["XMP-microsoft:RatingPercent"], 75)

    def test_other_warnings_and_duplicate_warnings_are_rejected(self):
        response = subprocess.CompletedProcess([], 0, stdout=(
            '[{"ExifTool:Warning":"unexpected metadata warning",'
            '"ExifTool:Warning":"[minor] Fixed incorrect URI for xmlns:MicrosoftPhoto"}]'
        ), stderr="")
        with patch("scripts.iib.ai_sidecar.subprocess.run", return_value=response):
            with self.assertRaisesRegex(SidecarError, "unexpected metadata warning"):
                embedded_metadata(str(self.image))

    def test_unsupported_hard_link_does_not_create_sidecar(self):
        with patch("scripts.iib.ai_sidecar.os.link", side_effect=OSError(errno.EOPNOTSUPP, "unsupported")):
            with self.assertRaisesRegex(SidecarError, "hard links unsupported"):
                merge_sidecar(str(self.image), caption="caption")
        self.assertFalse(Path(str(self.image) + ".xmp").exists())
        self.assertEqual(list(self.image.parent.glob(".iib-ai-*.xmp")), [])
        self.assertEqual(self.image.read_bytes(), b"fixture")


if __name__ == "__main__":
    unittest.main()
