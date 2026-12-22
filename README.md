# Vehicle Detection and Evaluation Using YOLO11n

## 1. Project Overview

This Computer Vision final project uses pretrained YOLO11n
to detect four vehicle categories:

- Cars
- Motorcycles
- Buses
- Trucks

The project evaluates vehicle detection performance using
a fixed subset of 400 COCO 2017 validation images.

The four vehicle categories are evaluated as one unified
vehicle class using the pycocotools COCOeval evaluator.

The project investigates the effects of confidence thresholds
and input image resolution on detection performance. It also
includes precision-recall analysis, error analysis, and
performance optimization without model retraining.

## 2. Project Objectives

- Implement vehicle detection using pretrained YOLO11n.
- Prepare a fixed dataset for reproducible evaluation.
- Evaluate detection performance using standard metrics.
- Compare confidence thresholds of 0.25 and 0.50.
- Investigate the effect of input image resolution.
- Improve vehicle detection performance without retraining.
- Analyze false positives and missed vehicle detections.
- Visualize experimental results using charts and images.

## 3. Dataset

The final experiment uses a fixed subset of the COCO 2017
validation dataset.

| Dataset property | Value |
| --- | ---: |
| Total images | 400 |
| Images containing target vehicles | 320 |
| Negative images | 80 |
| Total vehicle annotations | 1,236 |
| Eligible vehicle annotations | 1,226 |
| Vehicle categories | 4 |
| Evaluation classes | 1 |

The dataset includes different vehicle sizes, backgrounds,
traffic conditions, and object arrangements.

The fixed image list ensures that all resolution experiments
are evaluated using the same images and ground-truth
annotations.

## 4. Experimental Configuration

| Parameter | Configuration |
| --- | --- |
| Detection model | YOLO11n |
| Model weights | yolo11n.pt |
| Framework | Ultralytics |
| Programming language | Python 3.13 |
| Inference device | CPU |
| Baseline image size | 640 pixels |
| Optimized image size | 960 pixels |
| Confidence thresholds | 0.25 and 0.50 |
| AP50 inference confidence | 0.001 |
| NMS IoU threshold | 0.70 |
| Evaluation IoU threshold | 0.50 |
| Evaluation framework | pycocotools COCOeval |
| AP50 maximum detections per image | 100 |
| Threshold evaluation maximum detections | 300 |
| Model retraining | Not performed |

## 5. Project Workflow

```mermaid
flowchart TD
    A[COCO 2017 Dataset] --> B[Fixed 400-Image Subset]
    B --> C[Image Preprocessing]
    C --> D[Pretrained YOLO11n]
    D --> E[Vehicle Detection]
    E --> F[Confidence Filtering and NMS]
    F --> G[Prediction JSON Files]
    G --> H[COCO Evaluation]
    H --> I[Performance Metrics]
    I --> J[Resolution Optimization]
    J --> K[Final 960-Pixel Configuration]
    K --> L[Visualization and Error Analysis]
```

## 6. Image Resolution Optimization

Four input image resolutions were evaluated using the same
400-image dataset, pretrained model weights, and evaluation
methodology.

| Input resolution | Vehicle AP50 |
| ---: | ---: |
| 640 pixels | 67.88% |
| 960 pixels | **73.01%** |
| 1024 pixels | 72.31% |
| 1280 pixels | 70.79% |

The 960-pixel configuration achieved the highest AP50 among
the tested resolutions and was selected as the final
configuration.

Increasing the resolution beyond 960 pixels did not produce
further AP50 improvements in this experiment.

![Image Resolution Comparison](data/experiment_400/results/figures/image_size_ap50_comparison.png)

## 7. Final Evaluation Results

The optimized 960-pixel configuration achieved a vehicle
AP50 of **73.01%** at a matching IoU threshold of 0.50.

AP50 was calculated using predictions generated at a
confidence threshold of 0.001.

### Confidence Threshold Comparison

| Confidence | True positives | False positives | Missed vehicles | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.25 | 795 | 236 | 431 | 77.11% | 64.85% |
| 0.50 | 543 | 42 | 683 | 92.82% | 44.29% |

Increasing the confidence threshold from 0.25 to 0.50:

- Reduced false positives by 194.
- Increased precision from 77.11% to 92.82%.
- Reduced recall from 64.85% to 44.29%.
- Increased missed vehicles by 252.

The results demonstrate the trade-off between precision
and recall when selecting a confidence threshold.

![Confidence Threshold Comparison](data/experiment_400/results/figures/confidence_threshold_comparison.png)

### Precision-Recall Curve

![Precision Recall Curve](data/experiment_400/results/figures/ap50_precision_recall.png)

## 8. Baseline vs. Optimized Performance

The baseline and optimized configurations were evaluated
using the same 400-image dataset.

Precision, recall, F1-score, and detection counts in the
following table use a confidence threshold of 0.25.
AP50 uses the separate low-confidence prediction run.

| Metric | Baseline (640 px) | Optimized (960 px) |
| --- | ---: | ---: |
| AP50 | 67.88% | **73.01%** |
| Precision | 79.11% | 77.11% |
| Recall | 58.08% | **64.85%** |
| F1-score | 66.98% | **70.45%** |
| True positives | 712 | **795** |
| False positives | 188 | 236 |
| Missed vehicles | 514 | **431** |

### Optimization Achievements

- AP50 improvement: 5.12 percentage points.
- Relative AP50 improvement: approximately 7.55%.
- Recall improvement: 6.77 percentage points.
- Additional correctly detected vehicles: 83.
- Reduction in missed vehicles: 83.
- No model retraining or modification of pretrained weights.

The optimized configuration improves overall AP50 and recall,
although precision at confidence 0.25 decreases slightly
and the number of false positives increases.

![Baseline vs Optimized Performance](data/experiment_400/results/figures/baseline_vs_optimized.png)

## 9. Error Analysis

Detection errors are analyzed using the ground-truth
annotations and predicted bounding boxes.

The two main error categories are:

- False positive: a predicted vehicle that does not
  successfully match an eligible ground-truth vehicle.
- False negative: an eligible ground-truth vehicle that
  remains unmatched.

The notebook automatically selects error examples from
the updated evaluation results.

### Error Example 1: COCO Image 214192

![Error Case 214192](data/experiment_400/results/figures/error_case_214192.png)

### Error Example 2: COCO Image 6040

![Error Case 6040](data/experiment_400/results/figures/error_case_6040.png)

### Error Example 3: COCO Image 7088

![Error Case 7088](data/experiment_400/results/figures/error_case_7088.png)

These examples support the investigation of incorrect
detections and missed vehicles.

## 10. Evaluation Metrics

### Intersection over Union (IoU)

IoU measures the overlap between a predicted bounding box
and a ground-truth bounding box.

IoU = Intersection Area / Union Area

### Precision

Precision = TP / (TP + FP)

Precision measures the proportion of evaluated detections
that are correct.

### Recall

Recall = TP / (TP + FN)

Recall measures the proportion of eligible ground-truth
vehicles that are successfully detected.

### F1-score

F1 = 2 × Precision × Recall / (Precision + Recall)

The F1-score provides a combined measure of precision
and recall.

### Average Precision at IoU 0.50 (AP50)

AP50 summarizes precision-recall performance at an IoU
threshold of 0.50 using the COCO evaluation procedure.

## 11. Environment Setup

Use Python 3.13 in a virtual environment.

The recorded experiments used CPU inference.

If an existing compatible Python environment is available,
reuse it instead of installing duplicate dependencies.

Configure runtime folders on the project drive before
installing dependencies or running inference.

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
```

The final 400-image experiment is located in:

```text
data/experiment_400/
```

The experiment requires:

- The fixed 400-image list in image_ids.txt.
- COCO subset images and annotations in data/coco_subset/.
- The pretrained model in weights/yolo11n.pt.
- The inference and evaluation scripts.

The pretrained model is available from the
[Ultralytics assets release](https://github.com/ultralytics/assets/releases/tag/v8.3.0).

## 12. Run Inference and Evaluation

From the repository root, navigate to the final experiment
directory:

```powershell
cd data/experiment_400
```

Generate predictions using the optimized configuration:

```powershell
python main.py --conf 0.25 --output results/predictions_conf025.json --examples

python main.py --conf 0.50 --output results/predictions_conf050.json

python main.py --conf 0.001 --output results/predictions_ap50.json
```

Run the evaluation:

```powershell
python evaluate.py --ap-predictions results/predictions_ap50.json
```

The evaluator generates:

- results/metrics_preliminary.json
- results/error_candidates.json

Existing prediction files can be reused for evaluation
without repeating model inference.

## 13. Jupyter Notebook

The project includes:

```text
vehicle-detection-project.ipynb
```

The notebook provides:

- Experiment configuration.
- Dataset and prediction loading.
- COCO-based evaluation.
- Confidence threshold comparison.
- Precision-recall visualization.
- Automatic error case selection.
- Image resolution comparison.
- Baseline and optimized performance comparison.

The notebook is configured to reuse existing prediction
files by default.

```python
IMAGE_SIZE = 960
REGENERATE_PREDICTIONS = False
```

Update the PROJECT path in the notebook to match the local
location of the experiment_400 directory before execution.

## 14. Experimental Outputs

The final experiment produces the following figures:

```text
results/figures/
    ap50_precision_recall.png
    confidence_threshold_comparison.png
    error_case_214192.png
    error_case_6040.png
    error_case_7088.png
    image_size_ap50_comparison.png
    baseline_vs_optimized.png
```

The original 640-pixel evaluation results are preserved in:

```text
results/baseline_640/
```

Resolution experiment predictions are stored in:

```text
results/image_size_experiments/
```

These outputs support reproducibility and comparison between
the original and optimized configurations.

## 15. Limitations

- The experiment uses a subset of COCO 2017 rather than
  the complete validation dataset.
- Resolution selection and final evaluation use the same
  400-image dataset.
- The optimized configuration has not been evaluated on
  an independent held-out dataset.
- Higher image resolutions can increase computational cost.
- Increasing resolution does not guarantee improvement
  for every detection metric.
- The four vehicle categories are evaluated as one unified
  vehicle class.
- Course acceptance of the dataset and evaluator has not
  been independently confirmed.

## 16. Future Improvements

Potential future improvements include:

- Evaluation on a larger independent dataset.
- Category-specific vehicle detection evaluation.
- Investigation of inference speed and computational cost.
- Evaluation under different lighting and weather conditions.
- Fine-tuning the model using vehicle-specific training data.
- Extension to video-based vehicle detection and tracking.

## 17. Team Roles

| Member | Assigned responsibility |
| --- | --- |
| Sabbir (proposed lead) | Error analysis, report, README, and submission integration |
| Shaon | Evaluation, vehicle AP50, and dataset counts |
| Sahed | Data setup, YOLO11n inference, and detection examples |
| Foysal | Confidence-threshold comparison, table, and chart |

## 18. Conclusion

This project implemented and evaluated a pretrained YOLO11n
vehicle detection system using a fixed subset of 400 COCO
2017 validation images.

The experiment investigated confidence thresholds and input
image resolutions to understand their effects on detection
performance.

Among the four tested resolutions, 960 pixels achieved
the highest vehicle AP50 of 73.01%, compared with the
640-pixel baseline of 67.88%.

This represents an improvement of approximately 5.12
percentage points without model retraining.

The optimized configuration also improved recall and
F1-score at confidence 0.25, while introducing additional
false positives.

The results demonstrate the importance of systematic
evaluation and inference configuration optimization in
computer vision applications.

## 19. References

- [COCO Dataset](https://cocodataset.org/)
- [Ultralytics YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11/)
- [COCO API](https://github.com/cocodataset/cocoapi)
- [Ultralytics Prediction Documentation](https://docs.ultralytics.com/modes/predict/)
- [Matplotlib Documentation](https://matplotlib.org/)