# vehicle-detection-project
Computer Vision final project: YOLO11n vehicle detection, threshold comparison, and error analysis.
# Vehicle Detection and Evaluation

Computer Vision final project. Our team will use pretrained YOLO11n to detect vehicles in the instructor-assigned COCO 2017 validation images and measure how the confidence threshold affects detection results.

## Project tasks

1. Run `yolo11n.pt` on all assigned images and save at least two examples with bounding boxes, labels, and confidence scores.
2. Use the course evaluator to report vehicle AP50, the number of images processed, and the number of annotated vehicles. Cars, motorcycles, buses, and trucks are scored as one vehicle class.
3. Compare confidence thresholds `0.25` and `0.50`. Keep the image size at `640` and use the same checkpoint, images, and other settings. Report TP, FP, FN, precision, and recall in a table and chart.
4. Analyze three detection errors using annotated examples and image IDs. Include both false positives and missed vehicles if both occur.

## Proposed team roles

| Member | Responsibility |
| --- | --- |
| Sabbir | Team coordination, error analysis, and final report |
| Shaon | Evaluation, vehicle AP50, and dataset counts |
| Sahed | YOLO11n inference and detection examples |
| Foysal | Threshold experiments, comparison table, and chart |

## Setup status

Repository initialized. The instructor's starter code, evaluator, checkpoint, assigned image list, and annotations still need to be confirmed. We will add tested installation and run commands here after the first successful run.

## Planned deliverables

- Runnable Python scripts and `requirements.txt`
- `results/metrics.json` with AP50 and both threshold results
- `results/figures/` with detection examples, the comparison chart, and three error cases
- `report.pdf`, a 4–6-page project report
