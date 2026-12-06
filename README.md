# RHCNet: Residual-Guided Hierarchical Calibration Network for Robust Underwater Object Detection

## This is a fork created for a CS 547 class project at SUNY Polytechnic Institute

**Team Members**:
* Joshua Baldwin
* Simon Liang
* Jared Winkens

For our project we trained and tested the author's approach on one of the original datasets (DUO) and two new datasets (UWOD and UWV2). No modifications were made to the model architecture however some existing setup, training, and testing scripts were modifed/added to help facilitate running each experiment.

## Introduction

Underwater images commonly suffer from foreground-background ambiguity, loss of structural details, and severely reduced contrast, which collectively make underwater object detection (UOD) an inherently challenging task. To handle this issue, we present a residual-guided hierarchical calibration network (RHCNet) designed to achieve more efficient and robust UOD, which comprises a residual-guided feature enhancement module (RGFE) and a hierarchical feature calibration pyramid module (HFCP). Concretely, RHCNet extends the standard ResNet-50 backbone by embedding the RGFE, which effectively strengthens the representation of edge and texture features in blurry regions by jointly leveraging convolutional operations and attention mechanisms to achieve more discriminative feature extraction for UOD. Subsequently, the HFCP integrates a bottom-up semantic enhancement path and a top-down fine-grained feature compensation path, while a K-means clustering–guided feature calibration module is jointly employed to ensure multi-level cross-scale semantic consistency and accurate alignment of salient region features. Extensive experiments on the DUO and UTDAC benchmark datasets demonstrated that our RHCNet attains the highest AP scores of 70.5% and 50.8%, respectively. Besides, our RHCNet also maintains excellent detection accuracy and strong generalization capability on the COCO dataset for terrestrial scenarios.

![pipeline](./model.png)

## Datasets Used

**DUO (Original)**: https://github.com/chongweiliu/DUO

**UWOD (New)**: https://github.com/LehiChiang/Underwater-object-detection-dataset

**UWV2 (New)**: https://universe.roboflow.com/yolo-adfzk/underwater-qoqz8/dataset/2

## Setup

1. In an existing conda environment, run the following command to set up a new conda environment with the appropriate Python version:
```
$ conda create --name uw_vision python=3.7.11
```
2. After the envioronment is created, run:
```
$ conda activate uw_vision
```
3. Run the following commands sequentially to install dependencies:
```
$ pip install numpy=1.21.2
$ pip install -U openmim
$ mim install mmengine  
$ mim install mmdet==2.22.0
$ pip install mmcv==1.4.0
$ pip install mmcv-full==1.4.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html  
$ pip install -U scikit-learn 
$ pip install yapf==0.40.1
$ conda install pytorch=1.10.1 torchvision==0.11.2 torchaudio==0.10.1 -c pytorch 
```

## Experiments

Detailed experiment metrics and paired ground-truth/prediction examples are
collected in [RESULTS.md](./RESULTS.md).

### Experiment 1: Replicate Original Results (DUO Dataset)

**Prepare the data**

Run the following script from the repository root:

```
python tools/prepare_duo.py
```

The script places the dataset under `data/DUO`.

**Get model weights**

* **Option 1 (Recommended)**: Download Pre-trained Weights
    
    Download the PTH file from here [Pre-trained Model Weights for the DUO Dataset](https://sunypoly-my.sharepoint.com/:u:/r/personal/winkenj_sunypoly_edu/Documents/FALL%202026/CS%20547/RHCNet/Experiments/DUO/latest.pth?d=w1bf9233d9b5a463599befd49a32d9d95&csf=1&web=1&e=69chz3) and place it under `work_dirs/rhcnet_duo`.

* **Option 2**: Train Model from Scratch
    
    Run the following script from the repository root:

    ```
    python tools/train.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py
    ```
    
    *Note: If possible, avoid running other applications in the background that directly use or allocate an excessive amount of memory to ensure that the training is able to run. If there isn't enough memory available, you may recieve a Broken Pipe Error*

**Test**

Run the following script from the repository root:

```
python tools/test.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py
```
The config defaults to `work_dirs/rhcnet_duo/latest.pth`, bbox evaluation, and saving visualized
detections. Bbox metrics print to the terminal and are saved as timestamped
JSON under `work_dirs/rhcnet_duo/test_output`; annotated images are saved under
`work_dirs/rhcnet_duo/test_output/bbox_images`.

---

### Experiment 2a: Test Approach on New Dataset (UWOD)

**Prepare the data**

Run the following script from the repository root:

```
python tools/prepare_uwod.py
```

The script places the dataset under `data/UWOD`.

**Get model weights**

* **Option 1 (Recommended)**: Download Pre-trained Weights
    
    Download the PTH file from here [Pre-trained Model Weights for the UWOD Dataset](https://sunypoly-my.sharepoint.com/:u:/r/personal/winkenj_sunypoly_edu/Documents/FALL%202026/CS%20547/RHCNet/Experiments/UWOD/latest.pth?d=wd9ad7bdd9ed5447cac6f68ccfc0e2fdd&csf=1&web=1&e=B7YHTP) and place it under `work_dirs/rhcnet_uwod`.

* **Option 2**: Train Model from Scratch
    
    Run the following script from the repository root:
    ```
    python tools/train.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwod.py
    ```

**Test**

Run the following script from the repository root:

```
python tools/test.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwod.py
```
The config defaults to `work_dirs/rhcnet_uwod/latest.pth`, bbox evaluation, and saving visualized
detections. Bbox metrics print to the terminal and are saved as timestamped
JSON under `work_dirs/rhcnet_uwod/test_output`; annotated images are saved under
`work_dirs/rhcnet_uwod/test_output/bbox_images`.

---

### Experiment 2b: Test Approach on New Dataset (UWV2)

**Prepare the data**

Run the following script from the repository root:

```
python tools/prepare_uwv2.py
```

The script places the dataset under `data/UWV2`.

**Get model weights**

* **Option 1 (Recommended)**: Download Pre-trained Weights
    
    Download the PTH file from here [Pre-trained Model Weights for the UWV2 Dataset](https://sunypoly-my.sharepoint.com/:u:/r/personal/winkenj_sunypoly_edu/Documents/FALL%202026/CS%20547/RHCNet/Experiments/UWV2/latest.pth?d=w294317b5027344c28a61526f427d016b&csf=1&web=1&e=ocFBJP) and place it under `work_dirs/rhcnet_uwv2`.

* **Option 2**: Train Model from Scratch
    
    Run the following script from the repository root:

    ```
    python tools/train.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwv2.py
    ```

**Test**

Run the following script from the repository root:

```
python tools/test.py configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_uwv2.py
```

The config defaults to `work_dirs/rhcnet_uwv2/latest.pth`, bbox evaluation, and saving visualized
detections. Bbox metrics print to the terminal and are saved as timestamped
JSON under `work_dirs/rhcnet_uwv2/test_output`; annotated images are saved under
`work_dirs/rhcnet_uwv2/test_output/bbox_images`.

---