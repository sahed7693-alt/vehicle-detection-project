"""Extend the existing COCO evaluation from 150 to 400 images."""

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

import collect_coco2017 as collector


PROJECT = Path(__file__).resolve().parent
EXPERIMENT = PROJECT / "data" / "experiment_400"
SEED = 43
COCO_IMAGE_SOURCES = (
    collector.IMAGES_URL,
    "https://images.cocodataset.org/val2017",
    "https://s3.amazonaws.com/images.cocodataset.org/val2017",
)
RUNS = (
    ("0.25", "predictions_conf025.json"),
    ("0.50", "predictions_conf050.json"),
    ("0.001", "predictions_ap50.json"),
)


def select_images(annotations, baseline_ids):
    images = {item["id"]: item for item in annotations["images"]}
    vehicles = {
        item["image_id"]
        for item in annotations["annotations"]
        if item["category_id"] in collector.VEHICLES
    }
    positives = {
        item["image_id"]
        for item in annotations["annotations"]
        if item["category_id"] in collector.VEHICLES and not item.get("iscrowd", 0)
    }
    negatives = images.keys() - vehicles
    if len(baseline_ids) != 150 or not baseline_ids <= images.keys():
        raise ValueError("The baseline must contain 150 unique COCO validation image IDs.")
    if len(baseline_ids & positives) != 120 or len(baseline_ids & negatives) != 30:
        raise ValueError("The baseline image list does not have the expected 120/30 split.")
    rng = random.Random(SEED)
    extra = set(rng.sample(sorted(positives - baseline_ids), 200))
    extra.update(rng.sample(sorted(negatives - baseline_ids), 50))
    selected = baseline_ids | extra
    return [images[image_id] for image_id in sorted(selected)], selected, extra


def fetch_image(destination, sources):
    errors = []
    for source in sources:
        try:
            collector.download(f"{source}/{destination.name}", destination, collector.is_jpeg)
        except RuntimeError as error:
            errors.append(f"{source}: {error}")
            print(f"Source failed for {destination.name}: {source}", flush=True)
        else:
            return source
    raise RuntimeError(f"All image sources failed for {destination.name}: " + " | ".join(errors))


def prepare_experiment():
    baseline = [
        int(line) for line in (PROJECT / "image_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(baseline) != 150 or len(set(baseline)) != 150:
        raise ValueError("Expected exactly 150 unique IDs in the original image_ids.txt.")
    annotations = collector.load_annotations()
    images, selected, extra = select_images(annotations, set(baseline))

    subset = EXPERIMENT / "data" / "coco_subset"
    image_dir = subset / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest = EXPERIMENT / "image_ids.txt"
    manifest_text = "".join(f"{image_id}\n" for image_id in sorted(selected))
    if manifest.exists() and manifest.read_text(encoding="utf-8") != manifest_text:
        raise ValueError(f"Existing experiment has a different image list: {manifest}")

    baseline_dir = PROJECT / "data" / "coco_subset" / "images"
    sources = list(dict.fromkeys(COCO_IMAGE_SOURCES))
    print("Preparing 400 images (150 existing + 250 additional).", flush=True)
    for index, image in enumerate(images, start=1):
        name = image["file_name"]
        destination = image_dir / name
        if not collector.is_jpeg(destination):
            local = baseline_dir / name
            if collector.is_jpeg(local):
                shutil.copyfile(local, destination)
            else:
                working_source = fetch_image(destination, sources)
                if working_source != sources[0]:
                    sources.remove(working_source)
                    sources.insert(0, working_source)
        if index % 25 == 0:
            print(f"Verified {index}/400 images", flush=True)

    filtered = {
        **annotations,
        "images": images,
        "annotations": [
            item for item in annotations["annotations"] if item["image_id"] in selected
        ],
    }
    (subset / "instances_val2017_subset.json").write_text(
        json.dumps(filtered, separators=(",", ":")), encoding="utf-8"
    )
    (EXPERIMENT / "added_image_ids.txt").write_text(
        "".join(f"{image_id}\n" for image_id in sorted(extra)), encoding="utf-8"
    )
    manifest.write_text(manifest_text, encoding="utf-8")
    print(f"Ready: 400 images (320 with vehicles, 80 without). Image list: {manifest}", flush=True)


def run_evaluation():
    weights = EXPERIMENT / "weights"
    weights.mkdir(exist_ok=True)
    shutil.copyfile(PROJECT / "weights" / "yolo11n.pt", weights / "yolo11n.pt")
    for script in ("main.py", "evaluate.py"):
        shutil.copyfile(PROJECT / script, EXPERIMENT / script)

    runtime = EXPERIMENT / ".runtime"
    folders = {
        "TEMP": "temp",
        "TMP": "temp",
        "TMPDIR": "temp",
        "YOLO_CONFIG_DIR": "ultralytics",
        "MPLCONFIGDIR": "matplotlib",
        "TORCH_HOME": "torch",
    }
    env = os.environ.copy()
    for variable, name in folders.items():
        folder = runtime / name
        folder.mkdir(parents=True, exist_ok=True)
        env[variable] = str(folder)

    for confidence, filename in RUNS:
        subprocess.run(
            [sys.executable, "main.py", "--conf", confidence, "--output", f"results/{filename}"],
            cwd=EXPERIMENT, env=env, check=True,
        )
    subprocess.run(
        [sys.executable, "evaluate.py", "--ap-predictions", "results/predictions_ap50.json"],
        cwd=EXPERIMENT, env=env, check=True,
    )


def show_results():
    for label, folder, expected in (
        ("Baseline", PROJECT, 150),
        ("Extended", EXPERIMENT, 400),
    ):
        path = folder / "results" / "metrics_preliminary.json"
        if not path.is_file() and folder == PROJECT:
            path = folder / "results" / "metrics.json"
        if not path.is_file() and folder == PROJECT:
            print("Baseline metrics file unavailable. Compare with your saved 150-image report.")
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if metrics["image_count"] != expected:
            raise ValueError(f"Expected {expected} images in {path}.")
        print(f"{label}: {expected} images, vehicle AP50 {metrics['vehicle_ap50']:.2%}")
        for row in metrics["thresholds"]:
            print(
                f"  conf {row['confidence']:.2f}: precision {row['precision']:.2%}, "
                f"recall {row['recall']:.2%}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Collect images without running YOLO.")
    args = parser.parse_args()
    if not args.prepare_only:
        for name in ("main.py", "evaluate.py", "weights/yolo11n.pt"):
            if not (PROJECT / name).is_file():
                raise FileNotFoundError(f"Missing project file: {name}")
    prepare_experiment()
    if not args.prepare_only:
        run_evaluation()
        show_results()


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
