
###########################################
# !! THIS CODE WAS MODIFIED FROM CHATGPT !!
#    ASIDE FROM VARIABLES BEING SWAPPED, 
#    IT WAS NOT WRITTEN DIRECTLY BY ME.
#    The code it gave me originally is commented out at the bottom of the script.
#    - Josh
#
# Additional notes:
# - Keep api key, workspace, and project values the same. I
#   created a fork of the dataset to download from directly
#
# - Run from the repository root as:
#    python tools/prepare_uwv2.py
#
# - For proper install of Roboflow in Python 3.8, run:
#   python -m pip install pillow-avif-plugin==1.4.6
#   pip install roboflow
#
###########################################

import json
import os
import random
import shutil
from pathlib import Path, PurePosixPath


DATASET_DIR = Path(__file__).resolve().parents[1] / 'data' / 'UWV2'
CLASSES = ('SeaCucumber', 'Shell')
VAL_FRACTION = 0.1
SPLIT_SEED = 42


def _read_json(path):
    with path.open('r', encoding='utf-8') as json_file:
        return json.load(json_file)


def _write_json(path, data):
    temporary_path = path.with_name(path.name + '.tmp')
    try:
        with temporary_path.open('w', encoding='utf-8') as json_file:
            json.dump(data, json_file, ensure_ascii=False)
        os.replace(str(temporary_path), str(path))
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _validate_categories(data, path):
    names = tuple(category['name'] for category in data.get('categories', []))
    if names != CLASSES:
        raise ValueError(
            '{} must have categories in this order: {}'.format(
                path, ', '.join(CLASSES)))


def _image_path(directory, filename):
    relative_path = PurePosixPath(filename.replace('\\', '/'))
    if (relative_path.is_absolute() or '..' in relative_path.parts or
            len(relative_path.parts) != 1):
        raise ValueError(
            'Expected a simple image filename, got {}'.format(filename))
    return directory / relative_path.name


def _validate_split(data, annotation_path, image_dir):
    _validate_categories(data, annotation_path)
    images = data.get('images', [])
    if not images:
        raise ValueError('{} contains no images'.format(annotation_path))
    image_ids = {image['id'] for image in images}
    for image in images:
        if not _image_path(image_dir, image['file_name']).is_file():
            raise FileNotFoundError(
                'Missing image listed in {}: {}'.format(
                    annotation_path, image['file_name']))
    if any(annotation['image_id'] not in image_ids
           for annotation in data.get('annotations', [])):
        raise ValueError(
            '{} contains annotations for images outside its split'.format(
                annotation_path))
    return image_ids


def ensure_validation_split(dataset_dir=DATASET_DIR):
    """Create train/val COCO files, preserving the original train annotations."""
    dataset_dir = Path(dataset_dir)
    train_dir = dataset_dir / 'train'
    val_dir = dataset_dir / 'val'
    train_annotation = train_dir / '_annotations.coco.json'
    val_annotation = val_dir / '_annotations.coco.json'
    original_annotation = train_dir / '_annotations.coco.original.json'

    if not train_annotation.is_file():
        raise FileNotFoundError(
            'UWV2 train annotations not found: {}'.format(train_annotation))

    if original_annotation.is_file():
        source_data = _read_json(original_annotation)
    else:
        source_data = _read_json(train_annotation)
        if val_annotation.is_file():
            train_ids = _validate_split(
                _read_json(train_annotation), train_annotation, train_dir)
            val_data = _read_json(val_annotation)
            val_ids = _validate_split(val_data, val_annotation, val_dir)
            if train_ids.isdisjoint(val_ids):
                return
        _validate_categories(source_data, train_annotation)
        shutil.copy2(str(train_annotation), str(original_annotation))

    images = source_data.get('images', [])
    if len(images) < 2:
        raise ValueError('UWV2 train split must have at least two images')

    shuffled_images = list(images)
    random.Random(SPLIT_SEED).shuffle(shuffled_images)
    val_count = max(1, int(round(len(images) * VAL_FRACTION)))
    val_ids = {image['id'] for image in shuffled_images[:val_count]}
    train_images = [image for image in images if image['id'] not in val_ids]
    val_images = [image for image in images if image['id'] in val_ids]
    train_ids = {image['id'] for image in train_images}

    source_ids = {image['id'] for image in images}
    if len(source_ids) != len(images):
        raise ValueError('UWV2 train annotations contain duplicate image IDs')
    if any(annotation['image_id'] not in source_ids
           for annotation in source_data.get('annotations', [])):
        raise ValueError('UWV2 train annotations contain an unknown image ID')

    train_data = dict(source_data)
    train_data['images'] = train_images
    train_data['annotations'] = [
        annotation for annotation in source_data.get('annotations', [])
        if annotation['image_id'] in train_ids]

    val_data = dict(source_data)
    val_data['images'] = val_images
    val_data['annotations'] = [
        annotation for annotation in source_data.get('annotations', [])
        if annotation['image_id'] in val_ids]

    val_dir.mkdir(parents=True, exist_ok=True)
    for image in val_images:
        source_path = _image_path(train_dir, image['file_name'])
        destination_path = _image_path(val_dir, image['file_name'])
        if not source_path.is_file():
            raise FileNotFoundError(
                'Missing UWV2 training image: {}'.format(source_path))
        if not destination_path.exists():
            shutil.copy2(str(source_path), str(destination_path))

    _write_json(val_annotation, val_data)
    _write_json(train_annotation, train_data)
    _validate_split(train_data, train_annotation, train_dir)
    _validate_split(val_data, val_annotation, val_dir)
    print(
        'UWV2 validation split ready: {} train images, {} validation images '
        '(seed {}).'.format(len(train_images), len(val_images), SPLIT_SEED))

def main():
    from roboflow import Roboflow
    rf = Roboflow(api_key="YCvYhwSRIeKxzcAYOQKJ") #<< roboflow api
                                                  #   key from my account
    project = rf.workspace("joshbaldwin737-gmail-com").project("underwater-qoqz8-gpecv")

    version = project.version(1)

    # Downloads to data folder
    dataset = version.download(
        "coco-mmdetection", # << format used in original test run
        location="./data/UWV2/"
    )

    ensure_validation_split()

if __name__ == '__main__':
    main()


'''
ChatGPT output:
from roboflow import Roboflow

# Connect to Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")

# Select your project
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")

# Select dataset version
version = project.version(1)

# Download directly to your desired directory
dataset = version.download(
    "yolov8",
    location="/home/user/datasets/my_dataset"
)

print("Dataset downloaded!")


It also provided this command shown above:
python -m pip install pillow-avif-plugin==1.4.6
'''
