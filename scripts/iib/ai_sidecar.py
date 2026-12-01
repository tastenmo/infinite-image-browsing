"""Conservative XMP sidecar updates for local AI analysis."""

import hashlib
import errno
import io
import math
import os
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from lxml import etree

from scripts.iib.logger import logger


RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
DC = "http://purl.org/dc/elements/1.1/"
XMP = "http://ns.adobe.com/xap/1.0/"
IIB_AI = "https://infinite-image-browsing.org/ns/ai/1.0/"
XML = "http://www.w3.org/XML/1998/namespace"
X = "adobe:ns:meta/"
_SAFE_EXIFTOOL_WARNINGS = {"[minor] Fixed incorrect URI for xmlns:MicrosoftPhoto"}


def _normalize_xmp_namespaces(document):
    etree.register_namespace("dc", DC)
    etree.register_namespace("xmp", XMP)
    etree.register_namespace("iib", IIB_AI)
    etree.cleanup_namespaces(
        document,
        top_nsmap={
            "x": X,
            "rdf": RDF,
            "dc": DC,
            "xmp": XMP,
            "iib": IIB_AI,
        },
    )


class SidecarError(ValueError):
    pass


def _is_symlink_path(path: Path) -> bool:
    return os.path.realpath(path) != os.path.abspath(path)


def sidecar_path(image_path: str) -> Path:
    image = Path(image_path).absolute()
    if not image.is_file():
        raise SidecarError(f"Image is not an accessible file: {image}")
    if _is_symlink_path(image):
        raise SidecarError(f"Cannot safely write a sidecar through a symlink: {image}")
    full = Path(str(image) + ".xmp")
    compatible = image.with_suffix(".xmp")
    full_exists = full.exists() or full.is_symlink()
    compatible_exists = compatible.exists() or compatible.is_symlink()
    if full_exists and compatible_exists:
        raise SidecarError(f"Both XMP sidecar conventions exist for {image}")
    result = compatible if compatible_exists else full
    if result.is_symlink() or (result.exists() and not result.is_file()):
        raise SidecarError(f"XMP sidecar is not a regular file: {result}")
    if result.exists():
        stat = result.stat()
        if stat.st_nlink != 1:
            raise SidecarError(f"XMP sidecar has multiple hard links: {result}")
        if hasattr(os, "geteuid") and stat.st_uid != os.geteuid():
            raise SidecarError(f"XMP sidecar belongs to another user: {result}")
    if compatible_exists:
        other_files = [
            item for item in image.parent.iterdir()
            if item != image and item.is_file()
            and item.stem == image.stem and item.suffix.lower() != ".xmp"
        ]
        if other_files:
            raise SidecarError(f"Compatible XMP sidecar may be shared by multiple files: {result}")
    return result


def _field(description, namespace: str, name: str):
    return description.find(f"{{{namespace}}}{name}")


def _existing_property(descriptions, namespace: str, name: str) -> bool:
    key = f"{{{namespace}}}{name}"
    return any(key in description.attrib or description.find(key) is not None
               for description in descriptions)


def _set_text(descriptions, namespace: str, name: str, value: str):
    key = f"{{{namespace}}}{name}"
    owners = [item for item in descriptions
              if key in item.attrib or item.find(key) is not None]
    if len(owners) == 1 and key in owners[0].attrib:
        if owners[0].find(key) is not None:
            raise SidecarError(f"Cannot safely update ambiguous XMP property: {name}")
        owners[0].set(key, value)
        return
    element = _writable_property(descriptions, namespace, name)
    if len(element) or element.attrib:
        raise SidecarError(f"Cannot safely update structured XMP property: {name}")
    element.text = value


def _writable_property(descriptions, namespace: str, name: str):
    key = f"{{{namespace}}}{name}"
    owners = [item for item in descriptions
              if key in item.attrib or item.find(key) is not None]
    if (len(owners) > 1 or
            (owners and (key in owners[0].attrib or len(owners[0].findall(key)) > 1))):
        raise SidecarError(f"Cannot safely update ambiguous XMP property: {name}")
    description = owners[0] if owners else descriptions[0]
    element = _field(description, namespace, name)
    if element is None:
        element = etree.SubElement(description, f"{{{namespace}}}{name}")
    return element


def _fill_empty_caption(descriptions, caption, name="description"):
    key = f"{{{DC}}}{name}"
    owners = [item for item in descriptions
              if key in item.attrib or item.find(key) is not None]
    if not owners:
        field = etree.SubElement(descriptions[0], key)
        alt = etree.SubElement(field, f"{{{RDF}}}Alt")
        etree.SubElement(alt, f"{{{RDF}}}li", {f"{{{XML}}}lang": "x-default"}).text = caption
        return
    if len(owners) != 1 or key in owners[0].attrib:
        return
    field = owners[0].find(key)
    alt = field.find(f"{{{RDF}}}Alt")
    if alt is None or any((item.text or "").strip() for item in alt):
        return
    default = next((item for item in alt if item.get(f"{{{XML}}}lang") == "x-default"), None)
    if default is None:
        default = etree.SubElement(alt, f"{{{RDF}}}li", {f"{{{XML}}}lang": "x-default"})
    default.text = caption


def _merge_keywords(description, keywords):
    subject = _field(description, DC, "subject")
    if subject is None:
        subject = etree.SubElement(description, f"{{{DC}}}subject")
    bag = subject.find(f"{{{RDF}}}Bag")
    if bag is None:
        if len(subject) or (subject.text and subject.text.strip()):
            raise SidecarError("Cannot safely merge an unexpected XMP subject format")
        bag = etree.SubElement(subject, f"{{{RDF}}}Bag")
    existing = {item.text for item in bag.findall(f"{{{RDF}}}li")}
    for keyword in keywords:
        if keyword and keyword not in existing:
            etree.SubElement(bag, f"{{{RDF}}}li").text = keyword
            existing.add(keyword)


def embedded_metadata(image_path: str) -> dict:
    executable = shutil.which("exiftool")
    if not executable:
        raise SidecarError("ExifTool is required to preserve embedded metadata when writing XMP")
    result = subprocess.run(
        [executable, "-j", "-G1", "-a", "-n",
         "-XMP-dc:Description", "-XMP-dc:Title", "-IPTC:Caption-Abstract", "-EXIF:ImageDescription",
         "-Rating", "-RatingPercent",
         "-PNG:Description", "-PNG:Comment", "-JPEG:Comment", "-EXIF:UserComment",
         "-XMP-dc:Subject", "-IPTC:Keywords", "-Warning", "-Error", image_path],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise SidecarError(f"ExifTool could not read image metadata: {result.stderr.strip()}")
    problems = []

    def collect_problems(pairs):
        for key, value in pairs:
            if key.rsplit(":", 1)[-1] in ("Warning", "Error"):
                problems.append((key.rsplit(":", 1)[-1], str(value)))
        return dict(pairs)

    try:
        values = json.loads(result.stdout, object_pairs_hook=collect_problems)
    except json.JSONDecodeError as exc:
        raise SidecarError(f"ExifTool returned invalid metadata: {exc}") from exc
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], dict):
        raise SidecarError("ExifTool returned an unexpected metadata result")
    unsafe = [value for kind, value in problems
              if kind != "Warning" or value not in _SAFE_EXIFTOOL_WARNINGS]
    if unsafe:
        raise SidecarError(f"ExifTool could not reliably read metadata: {'; '.join(unsafe)}")
    for _, warning in problems:
        logger.warning("ExifTool recovered metadata for %s: %s", image_path, warning)
    return values[0]


def merge_sidecar(
    image_path: str,
    *,
    caption: Optional[str] = None,
    keywords=(),
    score: Optional[float] = None,
    proposed_rating: Optional[int] = None,
    existing_rating: Optional[int] = None,
    existing_caption: Optional[str] = None,
    existing_title: Optional[str] = None,
    people=(),
    validate_write=None,
) -> Path:
    """Merge AI fields without replacing existing human metadata."""
    if score is not None and not math.isfinite(score):
        raise SidecarError("AI quality score must be finite")
    if proposed_rating is not None and (
        type(proposed_rating) is not int or proposed_rating not in range(6)
    ):
        raise SidecarError("AI proposed rating must be between 0 and 5")
    destination = sidecar_path(image_path)
    if validate_write:
        validate_write(image_path)
        validate_write(str(destination))
    original = destination.read_bytes() if destination.exists() else None
    original_hash = hashlib.sha256(original).digest() if original is not None else None
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
    try:
        if original is None:
            root = etree.Element(f"{{{X}}}xmpmeta", nsmap={"x": X})
            rdf = etree.SubElement(root, f"{{{RDF}}}RDF", nsmap={"rdf": RDF})
            etree.SubElement(rdf, f"{{{RDF}}}Description", {f"{{{RDF}}}about": ""})
            document = etree.ElementTree(root)
        else:
            document = etree.parse(io.BytesIO(original), parser)
            root = document.getroot()
        rdf_nodes = ([root] if root.tag == f"{{{RDF}}}RDF"
                     else root.findall(f".//{{{RDF}}}RDF"))
        if len(rdf_nodes) != 1:
            raise SidecarError(f"Expected exactly one RDF container: {destination}")
        descriptions = rdf_nodes[0].findall(f"{{{RDF}}}Description")
        if not descriptions:
            raise SidecarError(f"No RDF description found in XMP sidecar: {destination}")
        description = descriptions[0]
        if caption:
            _set_text(descriptions, IIB_AI, "caption", caption)
            title, _, body = caption.partition("\n\n")
            if not body.strip():
                title, body = "", caption
            if title.strip() and not (existing_title and existing_title.strip()):
                _fill_empty_caption(descriptions, title.strip(), "title")
            if not existing_caption or not existing_caption.strip():
                _fill_empty_caption(descriptions, body.strip())
        if keywords:
            subjects = [item for item in descriptions
                        if _field(item, DC, "subject") is not None
                        or f"{{{DC}}}subject" in item.attrib]
            if len(subjects) > 1 or (subjects and f"{{{DC}}}subject" in subjects[0].attrib):
                raise SidecarError("Cannot safely merge multiple or abbreviated XMP keyword fields")
            _merge_keywords(subjects[0] if subjects else description, keywords)
        if score is not None:
            _set_text(descriptions, IIB_AI, "qualityScore", str(score))
        if people:
            field = _writable_property(descriptions, IIB_AI, "knownPeople")
            field.clear()
            bag = etree.SubElement(field, f"{{{RDF}}}Bag")
            for person in sorted(set(people)):
                etree.SubElement(bag, f"{{{RDF}}}li").text = person
        if proposed_rating is not None:
            _set_text(descriptions, IIB_AI, "proposedRating", str(proposed_rating))
            if existing_rating is None and not _existing_property(descriptions, XMP, "Rating"):
                _set_text(descriptions, XMP, "Rating", str(proposed_rating))
        _normalize_xmp_namespaces(document)
        result = etree.tostring(document, encoding="utf-8", xml_declaration=True)
    except (etree.XMLSyntaxError, ValueError) as exc:
        raise SidecarError(f"Cannot safely parse or update {destination}: {exc}") from exc

    fd, temp_path = tempfile.mkstemp(prefix=".iib-ai-", suffix=".xmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(result)
            stream.flush()
            os.fsync(stream.fileno())
        if sidecar_path(image_path) != destination:
            raise SidecarError(f"Sidecar location changed while writing: {destination}")
        if validate_write:
            validate_write(image_path)
            validate_write(str(destination))
        if original_hash is None:
            try:
                os.link(temp_path, destination)
            except FileExistsError as exc:
                raise SidecarError(f"Sidecar was created while writing: {destination}") from exc
            except OSError as exc:
                if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
                    raise
                raise SidecarError(
                    f"Cannot safely create XMP sidecar on this filesystem (hard links unsupported): "
                    f"{destination}. Keep results in IIB's database or use a filesystem that supports hard links."
                ) from exc
        else:
            if hashlib.sha256(destination.read_bytes()).digest() != original_hash:
                raise SidecarError(f"Sidecar changed while writing: {destination}")
            os.chmod(temp_path, destination.stat().st_mode & 0o777)
            os.replace(temp_path, destination)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    return destination
