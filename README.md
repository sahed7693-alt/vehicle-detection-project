# Vehicle Detection and Evaluation

This Computer Vision final project uses pretrained YOLO11n to detect cars, motorcycles, buses, and trucks. It compares two confidence thresholds and analyzes three detection errors. The four categories are scored as one vehicle class.

## Preliminary results

The independent `pycocotools COCOeval` evaluation used a fixed subset of 150 COCO 2017 validation images. The subset contains 509 vehicle annotations, including 502 eligible for scoring. Vehicle AP50 was **70.94%** at a matching IoU of 0.50, computed from a separate inference run at confidence 0.001. The course's acceptance of the image list and evaluator is pending.

| Confidence | True positives | False positives | Missed vehicles | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 308 | 80 | 194 | 79.38% | 61.35% |
| 0.50 | 203 | 7 | 299 | 96.67% | 40.44% |

Raising the confidence threshold removed 73 false positives and left 105 more vehicles unmatched. Both runs used the same checkpoint, images, image size of 640, and NMS IoU of 0.70.

## Setup

Use Python 3.13 in a virtual environment and run the commands from the repository root. The recorded run used CPU inference. If you already have an active project environment, reuse it. In PowerShell, configure the runtime folders on your project drive before installing or running:

```powershell
$runtime = Join-Path (Get-Location).Path 'data/.runtime'
$tempDir = Join-Path $runtime 'temp'
New-Item -ItemType Directory -Force -Path $tempDir | Out-Null
$env:TEMP = $tempDir
$env:TMP = $tempDir
$env:TMPDIR = $tempDir
$env:YOLO_CONFIG_DIR = Join-Path $runtime 'ultralytics'
$env:MPLCONFIGDIR = Join-Path $runtime 'matplotlib'
$env:TORCH_HOME = Join-Path $runtime 'torch'

python -m pip install --no-cache-dir --no-user -r requirements.txt
python collect_coco2017.py
```

The collector prepares the fixed subset under `data/coco_subset/` using the IDs in `image_ids.txt`. Download `yolo11n.pt` from the [Ultralytics assets release](https://github.com/ultralytics/assets/releases/tag/v8.3.0) and place it in `weights/yolo11n.pt`.

## Run inference and evaluation

```powershell
python main.py --conf 0.25 --output results/predictions_conf025.json --examples
python main.py --conf 0.50 --output results/predictions_conf050.json
python main.py --conf 0.001 --output results/predictions_ap50.json
python evaluate.py --ap-predictions results/predictions_ap50.json
```

The evaluator writes `results/metrics_preliminary.json` and `results/error_candidates.json`. The threshold comparison and AP50 precision-recall charts go in `results/figures/`. The error analysis covers COCO images **17029** (false positive), **18837** (missed vehicle), and **19109** (missed vehicle).

## Team roles

| Member | Assigned responsibility |
| --- | --- |
| Sabbir (proposed lead) | Error analysis, report, README, and submission integration |
| Shaon | Evaluation, vehicle AP50, and dataset counts |
| Sahed | Data setup, YOLO11n inference, and detection examples |
| Foysal | Confidence-threshold comparison, table, and chart |

## Sources

- [COCO 2017](https://cocodataset.org/) for images and annotations
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) for the pretrained detector
- [COCO API](https://github.com/cocodataset/cocoapi) for bounding-box evaluation
