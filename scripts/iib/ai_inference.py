"""Local-only MUSIQ, Florence-2 and JoyCaption inference helpers."""

import gc
import hashlib
import math
import os
import re
from contextlib import contextmanager
from pathlib import Path

from PIL import Image, ImageOps

from scripts.iib.ai_geolocation import nearest_locality


FLORENCE_MODEL = "florence-community/Florence-2-large"
FLORENCE_REVISION = "4271c66b88cdbc05735372ec13b2360108de5317"
JOY_MODEL = "fancyfeast/llama-joycaption-alpha-two-hf-llava"
JOY_REVISION = "de9952a6b2c4ef782630c7c2b6c76bc7b3ba770a"
MUSIQ_REVISION = "f480f1d8f73dfa374670097cb4098d4a13704165"
MUSIQ_SHA256 = "e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa"
MUSIQ_FILENAME = "musiq_koniq_ckpt-e95806b9.pth"
MUSIQ_URL = (
    "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/"
    f"{MUSIQ_REVISION}/{MUSIQ_FILENAME}"
)


def _gps_coordinates(position):
    if position is None:
        return None
    if not isinstance(position, dict):
        return None
    latitude, longitude = position.get("latitude"), position.get("longitude")
    if latitude is None and longitude is None:
        return None
    if (isinstance(latitude, bool) or not isinstance(latitude, (int, float))
            or isinstance(longitude, bool) or not isinstance(longitude, (int, float))
            or not math.isfinite(latitude) or not math.isfinite(longitude)
            or not -90 <= latitude <= 90 or not -180 <= longitude <= 180):
        return None
    return latitude, longitude


def _exif_gps(image):
    try:
        return _exif_gps_strict(image)
    except Exception:
        return None


def _exif_gps_strict(image):
    gps = image.getexif().get_ifd(0x8825)
    if not gps:
        return None
    if not any(key in gps for key in (1, 2, 3, 4)):
        return None

    def coordinate(value, ref, positive, negative):
        if ref not in (positive, negative) or not isinstance(value, (tuple, list)) or len(value) != 3:
            raise ValueError("Invalid EXIF GPS coordinates")
        try:
            degrees, minutes, seconds = (float(part) for part in value)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            raise ValueError("Invalid EXIF GPS coordinates") from exc
        if (not all(math.isfinite(part) for part in (degrees, minutes, seconds))
                or degrees < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60):
            raise ValueError("Invalid EXIF GPS coordinates")
        result = degrees + minutes / 60 + seconds / 3600
        return -result if ref == negative else result

    position = {
        "latitude": coordinate(gps.get(2), gps.get(1), "N", "S"),
        "longitude": coordinate(gps.get(4), gps.get(3), "E", "W"),
    }
    return _gps_coordinates(position)


def _face_context(faces, people, image_size):
    if not isinstance(faces, list):
        raise ValueError("JoyCaption face metadata must be a list")
    if not faces:
        return []
    if image_size is None:
        raise ValueError("JoyCaption face regions require image dimensions")
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("JoyCaption image dimensions must be positive")
    result = []
    for face in faces:
        if not isinstance(face, dict):
            raise ValueError("Invalid digiKam face metadata")
        if face.get("kind") != "tagRegion" or face.get("confirmed") is False:
            continue
        person, rect = face.get("person"), face.get("region")
        if not isinstance(person, str) or not isinstance(rect, dict):
            raise ValueError("Invalid digiKam face metadata")
        name = person.rsplit("/", 1)[-1].strip()
        if name not in people:
            continue
        values = [rect.get(key) for key in ("x", "y", "width", "height")]
        if any(type(value) is not int for value in values):
            raise ValueError("Invalid digiKam face region")
        x, y, face_width, face_height = values
        if (x < 0 or y < 0 or face_width <= 0 or face_height <= 0
                or x + face_width > width or y + face_height > height):
            raise ValueError("digiKam face region is outside the oriented image")
        result.append((x + face_width / 2, name, x, y, face_width, face_height))
    result.sort()
    return [
        f"{name}: left {100 * x / width:.1f}%, top {100 * y / height:.1f}%, "
        f"width {100 * face_width / width:.1f}%, height {100 * face_height / height:.1f}%"
        for _, name, x, y, face_width, face_height in result
    ]


def _contains_person_name(text, people):
    return any(
        re.search(r"(?<![^\W_])" + re.escape(person) + r"(?![^\W_])", text, re.IGNORECASE)
        for person in people if person
    )


def build_joycaption_prompt(
    tags_list, people_list=None, location=None, check_anatomy=True,
    faces=None, image_size=None, coordinates=None,
):
    for label, values in (("tags", tags_list), ("people", people_list or [])):
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError(f"JoyCaption {label} must be a list of strings")
    if location is not None and not isinstance(location, str):
        raise ValueError("JoyCaption location must be text")
    people = [person.strip() for person in (people_list or []) if person.strip()]
    tags = [tag.strip() for tag in tags_list if tag.strip()]
    anonymous_people = len(people) > 1
    if anonymous_people:
        tags = [tag for tag in tags if not _contains_person_name(tag, people)]
        if location and _contains_person_name(location, people):
            location = None
    context = []
    if people and not anonymous_people:
        context.append("- Identified People: " + ", ".join(people))
    regions = [] if anonymous_people else _face_context(
        faces if faces is not None else [], people, image_size
    )
    if regions:
        context.append(
            "- Confirmed face regions (percent of oriented image, origin top-left; sorted left to right):\n"
            + "\n".join(f"  - {region}" for region in regions)
        )
    if tags:
        context.append("- Existing Album/Subject Tags: " + ", ".join(tags))
    if location and location.strip():
        context.append("- Location: " + location.strip())
    if coordinates is not None:
        checked = _gps_coordinates({"latitude": coordinates[0], "longitude": coordinates[1]})
        locality = nearest_locality(checked) if checked else None
        if locality and (not anonymous_people or not _contains_person_name(locality, people)):
            context.append("- Approximate nearest known locality (not an exact address): " + locality)
    context_str = "\n".join(context) if context else "- No prior tags available."
    anatomy = ""
    if check_anatomy:
        anatomy = """
6. ANATOMY & ARTIFACT CHECK:
   - Carefully inspect hands, fingers, limbs, facial features, and body structure for possible flaws.
   - At the very end, add one line:
     ANATOMY_STATUS: [OK]
     OR
     ANATOMY_STATUS: [ISSUES: list specific issues]
"""
    face_instruction = (
        " Use face regions to match names to people; do not guess when uncertain."
        if regions else ""
    )
    people_instruction = (
        "Do not name or identify people. Distinguish them by visible appearance or position instead."
        if anonymous_people else
        f"Use identified people's names ({', '.join(people) if people else 'the subject'}) naturally instead of generic terms.{face_instruction}"
    )
    return f"""You are an expert image captioner and visual inspector for AI dataset curation.
Analyze the provided image and generate a detailed caption.

Known Metadata Context:
{context_str}

Instructions:
1. Describe subject, composition, pose, clothing, expression, background, lighting, and style.
2. {people_instruction}
3. Expand on existing tags with precise visual details.
4. Avoid meta-phrases like "This is a photo of". Start directly with the visual description.
5. Write in clear, natural English sentences.{anatomy}"""


def build_joycaption_simple_prompt(tags_list, location=None, coordinates=None):
    context = []
    tags = [tag.strip() for tag in tags_list if isinstance(tag, str) and tag.strip()]
    if tags:
        context.append("Album/tags: " + ", ".join(tags) + ".")
    if isinstance(location, str) and location.strip():
        context.append("Location: " + location.strip() + ".")
    if coordinates is not None:
        checked = _gps_coordinates({"latitude": coordinates[0], "longitude": coordinates[1]})
        if checked:
            context.append("Approximate nearest known locality: " + nearest_locality(checked) + ".")
    hint = (" Context, use only if it fits the image: " + " ".join(context)) if context else ""
    return (
        "Write a straightforward caption for this holiday or family photo in 1-3 plain English sentences. "
        "Describe only what is clearly visible; never name people or guess text or brands."
        + hint
    )


JOY_TITLE_PROMPT = (
    "Write a short title for this photo in 3 to 8 words. "
    "Answer with the title only, without quotes or a trailing period."
)


_TITLE_TAIL_WORDS = {"a", "an", "the", "and", "or", "with", "of", "in", "on", "at", "under", "by", "to", "for"}


_TITLE_PREFIX = re.compile(
    r"^(an?|the)?\s*(close-up |aerial |wide )?(photograph|photo|picture|image)\s+(of|showing)\s+(an?\s+|the\s+)?",
    re.IGNORECASE,
)
_TITLE_CUT = re.compile(r"\s+(with|in|on|at|under|featuring|while|wearing|standing|sitting)\s+", re.IGNORECASE)


def _short_title(title: str, fallback: str = "") -> str:
    # JoyCaption often ignores length limits, so shorten at a natural break.
    def shorten(text):
        first = text.strip().splitlines()[0] if text.strip() else ""
        first = _TITLE_PREFIX.sub("", first.split(",")[0].split(".")[0].strip().strip("\"'"))
        words = first.split()
        if len(words) > 6:
            cut = next((m for m in _TITLE_CUT.finditer(first) if len(first[:m.start()].split()) >= 2), None)
            words = (first[:cut.start()] if cut else first).split()[:6]
        while words and words[-1].lower() in _TITLE_TAIL_WORDS:
            words.pop()
        result = " ".join(words)
        return result[:1].upper() + result[1:]

    result = shorten(title)
    if len(result.split()) < 2 and fallback:
        result = shorten(fallback)
    return result


def _format_simple_output(title: str, caption: str) -> str:
    title = _short_title(title, caption)
    caption = caption.strip()
    if not title or not caption:
        raise ValueError("JoyCaption returned an empty title or caption")
    return f"{title}\n\n{caption}"


def _format_joycaption_output(caption: str, check_anatomy: bool) -> str:
    caption = caption.strip()
    if not caption:
        raise ValueError("JoyCaption returned an empty caption")
    if not check_anatomy:
        return caption
    status = re.search(r"ANATOMY_STATUS:\s*\[(OK|ISSUES:\s*[^\]\r\n]+)\]\s*$", caption)
    if (not status or not caption[:status.start()].strip() or
            (status.group(1).startswith("ISSUES:") and not status.group(1)[7:].strip())):
        raise ValueError("JoyCaption did not return a valid final ANATOMY_STATUS line")
    return f"{caption[:status.start()].rstrip()}\nANATOMY_STATUS: [{status.group(1).strip()}]"


def score_to_stars(score: float) -> int:
    if not math.isfinite(score):
        raise ValueError("MUSIQ returned a non-finite score")
    return sum(score >= bound for bound in (0, 20, 40, 60, 80))


def object_labels(result) -> list[str]:
    if not isinstance(result, dict) or not isinstance(result.get("labels"), list):
        raise ValueError("Florence returned an invalid object-detection result")
    labels = []
    seen = set()
    for label in result["labels"]:
        if not isinstance(label, str):
            raise ValueError("Florence returned a non-text object label")
        label = label.strip()
        if label and label.casefold() not in seen:
            labels.append(label)
            seen.add(label.casefold())
    return labels


def _torch_for_device(device):
    import torch

    if device not in ("cpu", "cuda"):
        raise ValueError(f"Unsupported AI device: {device}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; select CPU explicitly to use it")
    return torch


def _musiq_weights(torch):
    directory = Path(torch.hub.get_dir()) / "pyiqa"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MUSIQ_FILENAME
    if not path.exists():
        torch.hub.download_url_to_file(MUSIQ_URL, str(path), hash_prefix=MUSIQ_SHA256)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != MUSIQ_SHA256:
        raise RuntimeError(f"MUSIQ weight checksum mismatch: {path}")
    return torch.load(os.fspath(path), map_location="cpu", weights_only=True)


@contextmanager
def musiq_phase(device: str):
    torch = _torch_for_device(device)
    import pyiqa

    weights = _musiq_weights(torch)
    model = pyiqa.create_metric("musiq", device=device, pretrained=False)
    try:
        model.net.load_state_dict(weights, strict=True)
        del weights
        def score_image(path):
            with torch.inference_mode():
                score = float(model(path).item())
            score_to_stars(score)
            return score

        yield score_image
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


@contextmanager
def florence_phase(device: str):
    torch = _torch_for_device(device)
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    dtype = torch.float16 if device == "cuda" else torch.float32
    model = Florence2ForConditionalGeneration.from_pretrained(
        FLORENCE_MODEL, revision=FLORENCE_REVISION, torch_dtype=dtype,
        trust_remote_code=False,
    )
    try:
        model = model.to(device).eval()
        processor = AutoProcessor.from_pretrained(
            FLORENCE_MODEL, revision=FLORENCE_REVISION, trust_remote_code=False,
        )

        def run_image(path, task):
            if task not in ("<DETAILED_CAPTION>", "<OD>"):
                raise ValueError(f"Unsupported Florence task: {task}")
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            try:
                inputs = processor(text=task, images=image, return_tensors="pt").to(device, dtype)
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=512, num_beams=3)
                text = processor.batch_decode(ids, skip_special_tokens=False)[0]
                result = processor.post_process_generation(text, task=task, image_size=image.size)
                if task not in result:
                    raise ValueError(f"Florence did not return a result for {task}")
                if task == "<OD>":
                    return object_labels(result[task])
                if not isinstance(result[task], str) or not result[task].strip():
                    raise ValueError("Florence returned an empty caption")
                return result[task].strip()
            finally:
                image.close()

        yield run_image
    finally:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()


@contextmanager
def joycaption_phase(device: str):
    if device != "cuda":
        raise ValueError("JoyCaption 4-bit requires CUDA; select CUDA or use Florence")
    torch = _torch_for_device(device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("JoyCaption requires a CUDA device with bfloat16 support")
    from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        JOY_MODEL, revision=JOY_REVISION, trust_remote_code=False,
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["vision_tower"],
    )
    model = LlavaForConditionalGeneration.from_pretrained(
        JOY_MODEL, revision=JOY_REVISION, torch_dtype=torch.bfloat16,
        quantization_config=quantization, device_map={"": 0}, trust_remote_code=False,
    )
    try:
        model.eval()
        def caption_image(path, tags=None, people=None, location=None, check_anatomy=True,
                          faces=None, position=None):
            with Image.open(path) as source:
                coordinates = _gps_coordinates(position)
                if coordinates is None:
                    coordinates = _exif_gps(source)
                image = ImageOps.exif_transpose(source).convert("RGB")
            try:
                prompt_text = build_joycaption_simple_prompt(
                    tags if tags is not None else [], location, coordinates,
                )
                def generate(text, limit):
                    conversation = [
                        {"role": "system", "content": "You are a helpful image captioner."},
                        {"role": "user", "content": text},
                    ]
                    prompt = processor.apply_chat_template(
                        conversation, tokenize=False, add_generation_prompt=True,
                    )
                    inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(device)
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
                    with torch.inference_mode():
                        ids = model.generate(
                            **inputs, max_new_tokens=limit, do_sample=True, temperature=0.6,
                            top_p=0.9, top_k=None, suppress_tokens=None, use_cache=True,
                        )[0]
                    return processor.tokenizer.decode(
                        ids[inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    ).strip()

                caption = generate(prompt_text, 200)
                title = generate(JOY_TITLE_PROMPT, 64)
                return _format_simple_output(title, caption)
            finally:
                image.close()

        yield caption_image
    finally:
        del model
        del processor
        gc.collect()
        torch.cuda.empty_cache()
