"""Run YOLO11n on the fixed COCO subset and export COCO-format detections."""

import argparse
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
SUBSET = PROJECT / "data" / "coco_subset"
WEIGHTS = PROJECT / "weights" / "yolo11n.pt"
YOLO_TO_COCO = {2: 3, 3: 4, 5: 6, 7: 8}
IMAGE_SIZE = 960
NMS_IOU = 0.7


def load_inputs():
    manifest = PROJECT / "image_ids.txt"
    image_ids = [int(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not image_ids or len(image_ids) != len(set(image_ids)):
        raise ValueError("image_ids.txt must contain a nonempty list of unique IDs.")

    annotations = json.loads(
        (SUBSET / "instances_val2017_subset.json").read_text(encoding="utf-8")
    )
    filenames = {image["id"]: image["file_name"] for image in annotations["images"]}
    if set(image_ids) != filenames.keys():
        raise ValueError("The annotation image IDs do not match image_ids.txt.")

    images = [(image_id, SUBSET / "images" / filenames[image_id]) for image_id in image_ids]
    missing = [path.name for _, path in images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, starting with {missing[0]}.")

    vehicles = set(YOLO_TO_COCO.values())
    vehicle_images = {
        obj["image_id"] for obj in annotations["annotations"]
        if obj["category_id"] in vehicles and not obj.get("iscrowd", 0)
    }
    return images, vehicle_images


def coco_detections(result, image_id):
    boxes = result.boxes
    for coords, confidence, class_id in zip(
        boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
    ):
        x1, y1, x2, y2 = coords
        yield {
            "image_id": image_id,
            "category_id": YOLO_TO_COCO[int(class_id)],
            "bbox": [x1, y1, x2 - x1, y2 - y1],
            "score": confidence,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conf", type=float, required=True, help="Detection confidence threshold.")
    parser.add_argument("--output", type=Path, required=True, help="Output COCO results JSON.")
    parser.add_argument("--examples", action="store_true", help="Save two annotated predictions.")
    args = parser.parse_args()
    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0 and 1.")
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {WEIGHTS}")

    images, vehicle_images = load_inputs()

    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    predictions = []
    example_count = 0

    print(f"Running {len(images)} images on CPU with conf={args.conf}, imgsz={IMAGE_SIZE}, NMS IoU={NMS_IOU}.")
    for index, (image_id, path) in enumerate(images, start=1):
        result = model.predict(
            source=str(path),
            imgsz=IMAGE_SIZE,
            conf=args.conf,
            iou=NMS_IOU,
            classes=list(YOLO_TO_COCO),
            device="cpu",
            verbose=False,
        )[0]
        predictions.extend(coco_detections(result, image_id))
        if args.examples and example_count < 2 and image_id in vehicle_images and len(result.boxes):
            folder = PROJECT / "results" / "figures"
            folder.mkdir(parents=True, exist_ok=True)
            example = folder / f"conf_{args.conf:g}_{path.name}"
            result.save(filename=str(example), conf=True)
            example_count += 1
            print(f"Saved example: {example}")

        if index % 10 == 0 or index == len(images):
            print(f"Processed {index}/{len(images)} images", flush=True)

    output = PROJECT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(predictions, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    print(f"Saved {len(predictions)} detections: {output}")
    if args.examples and example_count < 2:
        print(f"Saved {example_count} of 2 requested examples with detections.")


if __name__ == "__main__":
    main()
