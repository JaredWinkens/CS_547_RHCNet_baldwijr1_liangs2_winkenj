# Experiment Results

This report records the latest test runs copied from the terminal on
**December 6, 2026**. Each run evaluated the configured test split using the
`latest.pth` checkpoint and COCO bounding-box metrics.

The aggregate AP/AR and per-class AP values below are reproduced from the
terminal output saved under each experiment's `work_dirs/.../test_output/`
directory. The example ground-truth and prediction images are paired by test
image filename. Ground-truth boxes are drawn from the test annotations;
prediction images are the model visualizations saved by the test script
(visualization score threshold: 0.3).

## Summary

| Experiment | Test images | Ground-truth boxes | AP (IoU 0.50:0.95) | AP50 | AP75 | AR (maxDets=100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DUO | 1,111 | 10,517 | 70.0% | 86.6% | 76.7% | 78.5% |
| UWOD | 506 | 3,218 | 51.0% | 89.4% | 53.7% | 61.6% |
| UWV2 | 44 | 326 | 61.5% | 94.3% | 71.5% | 68.7% |

AP is average precision across IoU thresholds 0.50:0.95. AP50 and AP75 are
precision at IoU 0.50 and 0.75. AR is average recall. Values are percentages;
rounding follows the three-decimal values printed by the evaluator. Per-class
scores are AP over IoU thresholds 0.50:0.95. The test output did not report
per-class AP50/AP75 or per-class recall.

## Experiment 1: DUO

- **Config:** `configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py`
- **Checkpoint:** `work_dirs/rhcnet_duo/latest.pth`
- **Test split:** 1,111 images, 10,517 labeled objects
- **Terminal output:** `work_dirs/rhcnet_duo/test_output/eval_20261206_results.txt`
- **Metric JSON:** `work_dirs/rhcnet_duo/test_output/eval_20261206_144157.json`

### Overall COCO bbox metrics

| Metric | IoU | Area | maxDets | Score |
| --- | --- | --- | ---: | ---: |
| AP | 0.50:0.95 | all | 100 | 70.0% |
| AP50 | 0.50 | all | 1,000 | 86.6% |
| AP75 | 0.75 | all | 1,000 | 76.7% |
| AP-small | 0.50:0.95 | small | 1,000 | 52.7% |
| AP-medium | 0.50:0.95 | medium | 1,000 | 71.6% |
| AP-large | 0.50:0.95 | large | 1,000 | 68.9% |
| AR | 0.50:0.95 | all | 100 | 78.5% |
| AR | 0.50:0.95 | all | 300 | 78.5% |
| AR | 0.50:0.95 | all | 1,000 | 78.5% |
| AR-small | 0.50:0.95 | small | 1,000 | 71.4% |
| AR-medium | 0.50:0.95 | medium | 1,000 | 80.4% |
| AR-large | 0.50:0.95 | large | 1,000 | 76.2% |

### Per-class AP and test-set counts

| Class | Ground-truth objects | AP (IoU 0.50:0.95) |
| --- | ---: | ---: |
| Holothurian | 1,079 | 70.7% |
| Echinus | 7,201 | 76.1% |
| Scallop | 217 | 54.9% |
| Starfish | 2,020 | 78.3% |

### Ground truth vs. predictions

The following three ground-truth images are followed by predictions for those
same test images, in the same order.

**Ground truth**

![DUO 1006 ground truth](./results/experiment_samples/duo/ground_truth/1006_gt.jpg)

![DUO 1009 ground truth](./results/experiment_samples/duo/ground_truth/1009_gt.jpg)

![DUO 1042 ground truth](./results/experiment_samples/duo/ground_truth/1042_gt.jpg)

**Predictions**

![DUO 1006 prediction](./results/experiment_samples/duo/prediction/1006_pred.jpg)

![DUO 1009 prediction](./results/experiment_samples/duo/prediction/1009_pred.jpg)

![DUO 1042 prediction](./results/experiment_samples/duo/prediction/1042_pred.jpg)

## Experiment 2a: UWOD

- **Config:** `configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwod.py`
- **Checkpoint:** `work_dirs/rhcnet_uwod/latest.pth`
- **Test split:** 506 images, 3,218 labeled objects
- **Terminal output:** `work_dirs/rhcnet_uwod/test_output/eval_20261206_results.txt`
- **Metric JSON:** `work_dirs/rhcnet_uwod/test_output/eval_20261206_150307.json`

### Overall COCO bbox metrics

| Metric | IoU | Area | maxDets | Score |
| --- | --- | --- | ---: | ---: |
| AP | 0.50:0.95 | all | 100 | 51.0% |
| AP50 | 0.50 | all | 1,000 | 89.4% |
| AP75 | 0.75 | all | 1,000 | 53.7% |
| AP-small | 0.50:0.95 | small | 1,000 | 35.7% |
| AP-medium | 0.50:0.95 | medium | 1,000 | 51.0% |
| AP-large | 0.50:0.95 | large | 1,000 | 60.9% |
| AR | 0.50:0.95 | all | 100 | 61.6% |
| AR | 0.50:0.95 | all | 300 | 61.6% |
| AR | 0.50:0.95 | all | 1,000 | 61.6% |
| AR-small | 0.50:0.95 | small | 1,000 | 51.3% |
| AR-medium | 0.50:0.95 | medium | 1,000 | 61.7% |
| AR-large | 0.50:0.95 | large | 1,000 | 68.6% |

### Per-class AP and test-set counts

| Class | Ground-truth objects | AP (IoU 0.50:0.95) |
| --- | ---: | ---: |
| 0B (Sea Cucumber) | 739 | 43.3% |
| 1B (Sea Urchin) | 2,216 | 53.8% |
| 2B (Scallop) | 263 | 55.9% |

### Ground truth vs. predictions

The following three ground-truth images are followed by predictions for those
same test images, in the same order.

**Ground truth**

![UWOD 002327 ground truth](./results/experiment_samples/uwod/ground_truth/002327_gt.jpg)

![UWOD 002328 ground truth](./results/experiment_samples/uwod/ground_truth/002328_gt.jpg)

![UWOD 002498 ground truth](./results/experiment_samples/uwod/ground_truth/002498_gt.jpg)

**Predictions**

![UWOD 002327 prediction](./results/experiment_samples/uwod/prediction/002327_pred.jpg)

![UWOD 002328 prediction](./results/experiment_samples/uwod/prediction/002328_pred.jpg)

![UWOD 002498 prediction](./results/experiment_samples/uwod/prediction/002498_pred.jpg)

## Experiment 2b: UWV2

- **Config:** `configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwv2.py`
- **Checkpoint:** `work_dirs/rhcnet_uwv2/latest.pth`
- **Test split:** 44 images, 326 labeled objects
- **Terminal output:** `work_dirs/rhcnet_uwv2/test_output/eval_20261206_results.txt`
- **Metric JSON:** `work_dirs/rhcnet_uwv2/test_output/eval_20261206_150849.json`

### Overall COCO bbox metrics

| Metric | IoU | Area | maxDets | Score |
| --- | --- | --- | ---: | ---: |
| AP | 0.50:0.95 | all | 100 | 61.5% |
| AP50 | 0.50 | all | 1,000 | 94.3% |
| AP75 | 0.75 | all | 1,000 | 71.5% |
| AP-small | 0.50:0.95 | small | 1,000 | N/A* |
| AP-medium | 0.50:0.95 | medium | 1,000 | 50.0% |
| AP-large | 0.50:0.95 | large | 1,000 | 61.6% |
| AR | 0.50:0.95 | all | 100 | 68.7% |
| AR | 0.50:0.95 | all | 300 | 68.7% |
| AR | 0.50:0.95 | all | 1,000 | 68.7% |
| AR-small | 0.50:0.95 | small | 1,000 | N/A* |
| AR-medium | 0.50:0.95 | medium | 1,000 | 50.0% |
| AR-large | 0.50:0.95 | large | 1,000 | 68.8% |

\* The evaluator printed `-1.000` for small-object AP and AR, meaning no
small-object score was defined for this test split; it is not a zero score.

### Per-class AP and test-set counts

| Class | Ground-truth objects | AP (IoU 0.50:0.95) |
| --- | ---: | ---: |
| SeaCucumber | 166 | 54.7% |
| Shell | 160 | 68.3% |

### Ground truth vs. predictions

The following three ground-truth images are followed by predictions for those
same test images, in the same order.

**Ground truth**

![UWV2 example 1 ground truth](./results/experiment_samples/uwv2/ground_truth/GLDS1029_133105980_1910_jpg.rf.5129b4c1b37f8e6c03c8524ac8edf4e2_gt.jpg)

![UWV2 example 2 ground truth](./results/experiment_samples/uwv2/ground_truth/GLDS1029_084439213_1550_jpg.rf.c4e07cf0bb02a309d583cfbf7a94873c_gt.jpg)

![UWV2 example 3 ground truth](./results/experiment_samples/uwv2/ground_truth/GLDS1029_084439213_5560_jpg.rf.1efe40540005c15f16e0201f149d0006_gt.jpg)

**Predictions**

![UWV2 example 1 prediction](./results/experiment_samples/uwv2/prediction/GLDS1029_133105980_1910_jpg.rf.5129b4c1b37f8e6c03c8524ac8edf4e2_pred.jpg)

![UWV2 example 2 prediction](./results/experiment_samples/uwv2/prediction/GLDS1029_084439213_1550_jpg.rf.c4e07cf0bb02a309d583cfbf7a94873c_pred.jpg)

![UWV2 example 3 prediction](./results/experiment_samples/uwv2/prediction/GLDS1029_084439213_5560_jpg.rf.1efe40540005c15f16e0201f149d0006_pred.jpg)
