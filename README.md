# RHCNet: Residual-Guided Hierarchical Calibration Network for Robust Underwater Object Detection

This repository contains the code (in PyTorch) 

## Introduction

Underwater images commonly suffer from foreground-background ambiguity, loss of structural details, and severely reduced contrast, which collectively make underwater object detection (UOD) an inherently challenging task. To handle this issue, we present a residual-guided hierarchical calibration network (RHCNet) designed to achieve more efficient and robust UOD, which comprises a residual-guided feature enhancement module (RGFE) and a hierarchical feature calibration pyramid module (HFCP). Concretely, RHCNet extends the standard ResNet-50 backbone by embedding the RGFE, which effectively strengthens the representation of edge and texture features in blurry regions by jointly leveraging convolutional operations and attention mechanisms to achieve more discriminative feature extraction for UOD. Subsequently, the HFCP integrates a bottom-up semantic enhancement path and a top-down fine-grained feature compensation path, while a K-means clustering–guided feature calibration module is jointly employed to ensure multi-level cross-scale semantic consistency and accurate alignment of salient region features. Extensive experiments on the DUO and UTDAC benchmark datasets demonstrated that our RHCNet attains the highest AP scores of 70.5% and 50.8%, respectively. Besides, our RHCNet also maintains excellent detection accuracy and strong generalization capability on the COCO dataset for terrestrial scenarios.

![pipeline](./model.png)

## Dependencies

- Python == 3.7.11
- PyTorch == 1.10.1
- mmdetection == 2.22.0
- mmcv == 1.4.0
- numpy == 1.21.2

## Installation

The basic installation follows with [mmdetection](https://github.com/mousecpn/mmdetection/blob/master/docs/get_started.md). It is recommended to use manual installation. 

## Datasets

**DUO**: https://github.com/chongweiliu/DUO

**UTDAC2020**: https://drive.google.com/file/d/1avyB-ht3VxNERHpAwNTuBRFOxiXDMczI/view?usp=sharing

### Train and test on DUO

**Prepare the data**

Run the preparation script from the repository root:

```
python tools/prepare_duo.py
```

It uses an existing DUO extraction/archive when available; otherwise it
downloads the archive from [Figshare](https://figshare.com/articles/dataset/DUO_zip/25370527)
and verifies its checksum. It prepares the COCO files and image folders under
`data/DUO`. If the source has no validation split, 10% of the training images
are reserved for validation using a fixed seed; the official test split stays
separate. The archive is about 3.4 GB, in addition to the extracted images.
The Figshare record lists the dataset under CC BY 4.0; refer to it for
attribution and redistribution terms.

**Train**

The config uses the prepared validation split, saves checkpoints/logs under
`work_dirs/rhcnet_duo`, and defaults to single-GPU training:
*Note: If possible, avoid running other applications in the background that directly use or allocate an excessive amount of memory to ensure that the training is able to run. If there isn't enough memory available, you may recieve a Broken Pipe Error

```
python tools/train.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py
```

**Test**

The config defaults to `latest.pth`, bbox evaluation, and saving visualized
detections. Bbox metrics print to the terminal and are saved as timestamped
JSON under `work_dirs/rhcnet_duo/test_output`; annotated images are saved under
`work_dirs/rhcnet_duo/test_output/bbox_images`.

```
python tools/test.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py
```

### Train and test on UWOD

**Prepare the data**

```
python tools/prepare_uwod.py
```

The script places the COCO dataset under
`data/UWOD`.

**Train**

The config presets the dataset paths, its three classes, and a dedicated
checkpoint directory. Run from the repository root:

```
python tools/train.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwod.py
```

**Test**

The config defaults to `latest.pth`, bbox evaluation, and saving visualized
detections. No extra flags are needed:

```
python tools/test.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwod.py
```

Checkpoints are saved under `work_dirs/rhcnet_uwod`.
Metrics are printed and saved as timestamped JSON under
`work_dirs/rhcnet_uwod/test_output`; visualizations are
saved under `work_dirs/rhcnet_uwod/test_output/bbox_images`.

### Train and test on UWV2

**Prepare the data**

```
python tools/prepare_uwv2.py
```

The script downloads the COCO dataset to `data/UWV2`. Its export has train and
test splits; preparation reserves 10% of train for validation using a fixed
seed, while keeping test separate.

**Train**

The config presets UWV2's two classes, dataset paths, and output directory:

```
python tools/train.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwv2.py
```

**Test**

The config defaults to `latest.pth`, bbox evaluation, and saving visualized
detections:

```
python tools/test.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwv2.py
```

Checkpoints are saved under `work_dirs/rhcnet_uwv2`. Metrics are printed and
saved as timestamped JSON under `work_dirs/rhcnet_uwv2/test_output`;
visualizations are saved under `work_dirs/rhcnet_uwv2/test_output/bbox_images`.

---

Other underwater datasets: https://github.com/mousecpn/Collection-of-Underwater-Object-Detection-Dataset

## Results

![pipeline](./result.png)



## Acknowledgement

Thanks MMDetection team for the wonderful open source project!



