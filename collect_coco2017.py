"""Collect a fixed 150-image vehicle-detection subset from COCO 2017 val."""

import hashlib
import json
import random
import shutil
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data"
SUBSET = DATA / "coco_subset"
ARCHIVE = DATA / "annotations_trainval2017.zip"
MANIFEST = PROJECT / "image_ids.txt"
ANNOTATION_MEMBER = "annotations/instances_val2017.json"
VALIDATION_JSON = DATA / "instances_val2017.json"
ANNOTATIONS_URL = (
    "https://huggingface.co/datasets/pcuenq/coco2017-instances/"
    "resolve/main/instances_val2017.json"
)
ANNOTATIONS_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
IMAGES_URL = "https://huggingface.co/datasets/merve/coco/resolve/main/val2017"
VEHICLES = {3, 4, 6, 8}
SEED = 42
POSITIVE_COUNT = 120
NEGATIVE_COUNT = 30


def is_jpeg(path):
    if not path.is_file() or path.stat().st_size < 4:
        return False
    with path.open("rb") as image:
        if image.read(2) != b"\xff\xd8":
            return False
        image.seek(-2, 2)
        return image.read(2) == b"\xff\xd9"


def download(url, destination, is_valid):
    if is_valid(destination):
        return
    partial = destination.with_name(destination.name + ".part")
    for attempt in range(1, 4):
        try:
            with urlopen(url, timeout=30) as response, partial.open("wb") as output:
                expected_size = response.headers.get("Content-Length")
                shutil.copyfileobj(response, output)
            if expected_size and partial.stat().st_size != int(expected_size):
                raise ValueError("Incomplete download")
            if not is_valid(partial):
                raise ValueError("Downloaded file is not in the expected format")
            partial.replace(destination)
            return
        except (OSError, HTTPException, ValueError) as exc:
            partial.unlink(missing_ok=True)
            if attempt == 3:
                raise RuntimeError(f"Could not download {destination.name}: {exc}") from exc
            print(f"Retrying {destination.name} after attempt {attempt}: {exc}", flush=True)


def is_validation_json(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == ANNOTATIONS_SHA256


def load_annotations():
    if is_zipfile(ARCHIVE):
        with ZipFile(ARCHIVE) as archive, archive.open(ANNOTATION_MEMBER) as stream:
            return json.load(stream)

    if not is_validation_json(VALIDATION_JSON):
        print("Downloading the COCO validation annotations (20 MB)...", flush=True)
        download(ANNOTATIONS_URL, VALIDATION_JSON, is_validation_json)
    with VALIDATION_JSON.open(encoding="utf-8") as stream:
        return json.load(stream)


def pick_images(annotations):
    by_id = {image["id"]: image for image in annotations["images"]}
    any_vehicle = {
        obj["image_id"] for obj in annotations["annotations"]
        if obj["category_id"] in VEHICLES
    }
    individual_vehicle = {
        obj["image_id"] for obj in annotations["annotations"]
        if obj["category_id"] in VEHICLES and not obj.get("iscrowd", 0)
    }
    negatives = by_id.keys() - any_vehicle
    if len(individual_vehicle) < POSITIVE_COUNT or len(negatives) < NEGATIVE_COUNT:
        raise ValueError("The annotations do not contain enough images for this subset.")

    rng = random.Random(SEED)
    selected = sorted(
        rng.sample(sorted(individual_vehicle), POSITIVE_COUNT)
        + rng.sample(sorted(negatives), NEGATIVE_COUNT)
    )
    return [by_id[image_id] for image_id in selected]


def main():
    images_dir = SUBSET / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    annotations = load_annotations()
    images = pick_images(annotations)
    selected_ids = {image["id"] for image in images}
    manifest_text = "".join(f"{image['id']}\n" for image in images)
    if MANIFEST.exists() and MANIFEST.read_text(encoding="utf-8") != manifest_text:
        raise ValueError(f"{MANIFEST.name} already contains a different image list.")

    for index, image in enumerate(images, start=1):
        name = image["file_name"]
        download(f"{IMAGES_URL}/{name}", images_dir / name, is_jpeg)
        if index % 10 == 0:
            print(f"Verified {index}/{len(images)} images", flush=True)

    subset = {
        **annotations,
        "images": images,
        "annotations": [
            obj for obj in annotations["annotations"] if obj["image_id"] in selected_ids
        ],
    }
    annotation_path = SUBSET / "instances_val2017_subset.json"
    annotation_path.write_text(json.dumps(subset, separators=(",", ":")), encoding="utf-8")
    MANIFEST.write_text(manifest_text, encoding="utf-8", newline="\n")
    print(f"Ready: {len(images)} images ({POSITIVE_COUNT} vehicle, {NEGATIVE_COUNT} no target vehicle)")
    print(f"Images: {images_dir}")
    print(f"Annotations: {annotation_path}")
    print(f"Share this image list with the team: {MANIFEST}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, URLError, RuntimeError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
