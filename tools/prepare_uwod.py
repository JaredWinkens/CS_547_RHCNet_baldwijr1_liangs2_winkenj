"""Download UODD and place it where the RHCNet config expects it.

Source: https://github.com/LehiChiang/Underwater-object-detection-dataset
The dataset already ships COCO annotations, so nothing is converted.

Result:
    data/Underwater-object-detection-dataset/
        annotations/coco/instances_{train,val,test}.json
        imgs/{train,val,test}/*.jpg

Usage:
    python tools/prepare_uwod.py
"""

import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
NAME = 'UWOD'
REPOSITORY = 'Underwater-object-detection-dataset'
UODD_DIR = DATA_DIR / NAME
COMMIT = 'e54288dcfdf98bc271e22ee0c8f34171a755b2b5'
URL = 'https://github.com/LehiChiang/{}/archive/{}.zip'.format(
    REPOSITORY, COMMIT)
SPLITS = ('train', 'val', 'test')
KEEP = ('annotations/coco/', 'imgs/')


def is_prepared():
    """True when every image listed in the annotations is on disk."""
    for split in SPLITS:
        annotation_path = (
            UODD_DIR / 'annotations' / 'coco' /
            'instances_{}.json'.format(split))
        if not annotation_path.is_file():
            return False
        with annotation_path.open('r', encoding='utf-8') as annotation_file:
            images = json.load(annotation_file)['images']
        if any(not (UODD_DIR / 'imgs' / split / image['file_name']).is_file()
               for image in images):
            return False
    return True


def find_or_download_archive():
    for archive_path in sorted(DATA_DIR.glob(NAME + '*.zip')):
        print('Using archive: {}'.format(archive_path))
        return archive_path

    archive_path = DATA_DIR / '{}-{}.zip'.format(NAME, COMMIT[:7])
    temporary_path = archive_path.with_name(archive_path.name + '.part')
    print('Downloading UODD (about 0.1 GB)...')
    request = urllib.request.Request(
        URL, headers={'User-Agent': 'RHCNet-UODD-preparation'})
    with urllib.request.urlopen(request, timeout=60) as response:
        with temporary_path.open('wb') as archive_file:
            shutil.copyfileobj(response, archive_file)
    os.replace(str(temporary_path), str(archive_path))
    return archive_path


def extract(archive_path):
    with zipfile.ZipFile(str(archive_path), 'r') as archive:
        for member in archive.namelist():
            relative = member.partition('/')[2]
            if (member.endswith('/') or '..' in relative.split('/') or
                    not relative.startswith(KEEP)):
                continue
            destination = UODD_DIR / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member, 'r') as source_file:
                with destination.open('wb') as dest_file:
                    shutil.copyfileobj(source_file, dest_file)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if is_prepared():
        print('UODD is already prepared at {}'.format(UODD_DIR))
        return

    extract(find_or_download_archive())

    if not is_prepared():
        raise RuntimeError('UODD files are missing after extraction')
    print('UODD is ready for the RHCNet configs at {}'.format(UODD_DIR))


if __name__ == '__main__':
    main()
