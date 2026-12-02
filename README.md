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

### Prepare DUO automatically

From the repository root, run:

```
python tools/prepare_duo.py
```

The script uses an existing DUO extraction/archive when available; otherwise it
downloads the DUO archive from [Figshare](https://figshare.com/articles/dataset/DUO_zip/25370527)
and verifies its checksum. It prepares the COCO files and image folders under
`data/DUO`, as expected by the RHCNet DUO config. If the source has no validation
split, 10% of the training images are reserved for validation using a fixed seed;
the official test split is kept separate. The downloaded archive is about 3.4 GB,
in addition to space needed for the extracted images. The Figshare record lists
the dataset under CC BY 4.0; refer to it for attribution and redistribution terms.

Other underwater datasets: https://github.com/mousecpn/Collection-of-Underwater-Object-Detection-Dataset

After downloading all datasets, create udmdet document.

```
$ cd data
$ mkdir udmdet
```

It is recommended to symlink the dataset root to `$data`.

```
udmdet
├── data
│   ├── DUO
│   │   ├── annotaions
│   │   ├── train2017
│   │   ├── test2017
```


## Train

Prepare the dataset once, then train on one GPU. Training uses the configured
validation split and writes checkpoints and logs under `work_dirs/rhcnet_duo`.

```
python tools/prepare_duo.py
python tools/train.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py --work-dir work_dirs/rhcnet_duo --gpus 1
```

## Test

Evaluate the final checkpoint on the DUO test split. `--eval bbox` prints the
numeric COCO bbox metrics and saves them as a timestamped JSON file in
`test_output`. `--show-dir` saves annotated images under
`test_output/bbox_images`. On the labeled DUO test split, this repository's
visualizer marks matched detections green, unmatched detections red, and missed
ground-truth boxes blue; it chooses a per-image visualization threshold, so
`--show-score-thr` is not used for this path.

```
python tools/test.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py work_dirs/rhcnet_duo/latest.pth --eval bbox --work-dir work_dirs/rhcnet_duo/test_output --show-dir work_dirs/rhcnet_duo/test_output/bbox_images
```




## Results

![pipeline](./result.png)



## Acknowledgement

Thanks MMDetection team for the wonderful open source project!



