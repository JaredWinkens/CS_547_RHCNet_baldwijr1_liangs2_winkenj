#!/usr/bin/env python
"""Download DUO when needed and prepare the COCO layout used by RHCNet."""

import hashlib
import json
import os
import random
import shutil
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / 'data'
DUO_DIR = DATA_DIR / 'DUO'
FIGSHARE_API = 'https://api.figshare.com/v2/articles/25370527'
FIGSHARE_ARCHIVE = DATA_DIR / 'DUO_figshare_25370527.zip'
CLASSES = ('holothurian', 'echinus', 'scallop', 'starfish')
VAL_FRACTION = 0.1
SPLIT_SEED = 42


def _safe_relative_path(filename):
    path = PurePosixPath(filename.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(
            'Unsafe image path in COCO annotations: {}'.format(filename))
    return path


def _category_names(annotation_data):
    return tuple(category.get('name') for category in
                 annotation_data.get('categories', []))


def _validate_categories(annotation_data, annotation_path):
    names = _category_names(annotation_data)
    if set(names) != set(CLASSES) or len(names) != len(CLASSES):
        raise ValueError(
            '{} must contain these DUO categories: {}'.format(
                annotation_path, ', '.join(CLASSES)))


def _annotation_candidates(root, split):
    return (
        root / 'annotations' / 'instances_{}.json'.format(split),
        root / 'annotations' / 'instances_{}2017.json'.format(split),
    )


class DatasetSource:
    def __init__(self, root, archive=None, members=None):
        self.root = root
        self.archive = archive
        self.members = members

    def annotation_path(self, split):
        for path in _annotation_candidates(self.root, split):
            if self.archive:
                candidate = path.as_posix()
                if candidate in self.members:
                    return candidate
            elif path.is_file():
                return path
        if split == 'val':
            return None
        raise FileNotFoundError(
            'Could not find DUO {} annotations under {}'.format(
                split, self.root))

    def read_annotations(self, split):
        path = self.annotation_path(split)
        if path is None:
            return None
        if self.archive:
            data = json.loads(self.archive.read(path).decode('utf-8'))
        else:
            with path.open('r', encoding='utf-8') as annotation_file:
                data = json.load(annotation_file)
        _validate_categories(data, path)
        return data

    def resolve_image(self, split, filename):
        relative_path = _safe_relative_path(filename)
        image_name = relative_path.name
        if not image_name:
            raise ValueError(
                'Invalid image filename in COCO annotations: {}'.format(
                    filename))

        candidates = []
        for split_name in (split, split + '2017'):
            candidates.extend((
                self.root / 'images' / split_name / relative_path,
                self.root / 'images' / split_name / image_name,
                self.root / split_name / relative_path,
                self.root / split_name / image_name,
            ))
        candidates.extend((
            self.root / 'images' / relative_path,
            self.root / relative_path,
        ))

        for path in candidates:
            if self.archive:
                member = path.as_posix()
                if member in self.members:
                    return member, image_name
            elif path.is_file():
                return path, image_name

        raise FileNotFoundError(
            'Could not find image {} in DUO {} split'.format(filename, split))

    def copy_image(self, source, destination):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if self.archive:
                info = self.archive.getinfo(source)
                if (destination.stat().st_size == info.file_size and
                        _file_crc32(destination) == info.CRC):
                    return
            elif os.path.samefile(source, destination):
                return
            elif source.stat().st_size == destination.stat().st_size:
                with source.open('rb') as source_file:
                    with destination.open('rb') as dest_file:
                        if source_file.read() == dest_file.read():
                            return
            raise FileExistsError(
                'Refusing to overwrite a different image: {}'.format(
                    destination))

        temporary_path = destination.with_name(destination.name + '.part')
        try:
            if self.archive:
                with self.archive.open(source, 'r') as source_file:
                    with temporary_path.open('wb') as dest_file:
                        shutil.copyfileobj(source_file, dest_file)
            else:
                try:
                    os.link(source, temporary_path)
                except OSError:
                    shutil.copy2(source, temporary_path)
            os.replace(str(temporary_path), str(destination))
        finally:
            if temporary_path.exists():
                temporary_path.unlink()


def _file_crc32(path):
    checksum = 0
    with path.open('rb') as file_obj:
        while True:
            chunk = file_obj.read(1024 * 1024)
            if not chunk:
                break
            checksum = zlib.crc32(chunk, checksum)
    return checksum & 0xffffffff


def _source_from_directory(data_dir):
    for annotation_path in data_dir.rglob('instances_train.json'):
        root = annotation_path.parent.parent
        if ((root / 'images' / 'train').is_dir() and
                (root / 'images' / 'test').is_dir()):
            source = DatasetSource(root)
            source.read_annotations('train')
            source.read_annotations('test')
            return source
    return None


def _source_from_archive(archive_path):
    archive = zipfile.ZipFile(str(archive_path), 'r')
    members = set(archive.namelist())
    for member in members:
        path = PurePosixPath(member)
        if path.name not in (
                'instances_train.json', 'instances_train2017.json'):
            continue
        if len(path.parts) < 3 or path.parent.name != 'annotations':
            continue
        root = PurePosixPath(*path.parts[:-2])
        train_dir = root / 'images' / 'train'
        test_dir = root / 'images' / 'test'
        if not any(
                name.startswith(train_dir.as_posix() + '/')
                for name in members):
            continue
        if not any(
                name.startswith(test_dir.as_posix() + '/')
                for name in members):
            continue
        source = DatasetSource(root, archive=archive, members=members)
        source.read_annotations('train')
        source.read_annotations('test')
        return source
    archive.close()
    return None


def _download_figshare_archive(destination):
    request = urllib.request.Request(
        FIGSHARE_API, headers={'User-Agent': 'RHCNet-DUO-preparation'})
    with urllib.request.urlopen(request, timeout=60) as response:
        metadata = json.loads(response.read().decode('utf-8'))

    archive_info = next(
        (item for item in metadata.get('files', [])
         if item.get('name') == 'DUO.zip'),
        None)
    if archive_info is None:
        raise RuntimeError('The Figshare DUO record did not list DUO.zip')

    download_url = archive_info.get('download_url')
    if (urllib.parse.urlparse(download_url).hostname !=
            'ndownloader.figshare.com'):
        raise RuntimeError('Unexpected download host in Figshare metadata')

    temporary_path = destination.with_name(destination.name + '.part')
    checksum = hashlib.md5()
    downloaded = 0
    print('Downloading DUO archive (about {:.1f} GB)...'.format(
        archive_info['size'] / (1024.0 ** 3)))
    request = urllib.request.Request(
        download_url, headers={'User-Agent': 'RHCNet-DUO-preparation'})
    with urllib.request.urlopen(request, timeout=60) as response:
        with temporary_path.open('wb') as archive_file:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                archive_file.write(chunk)
                checksum.update(chunk)
                downloaded += len(chunk)
                if downloaded // (100 * 1024 * 1024) != (
                        downloaded - len(chunk)) // (100 * 1024 * 1024):
                    print('Downloaded {:.1f} GB'.format(
                        downloaded / (1024.0 ** 3)))

    if downloaded != archive_info['size']:
        temporary_path.unlink()
        raise RuntimeError(
            'Download size mismatch: expected {}, received {}'.format(
                archive_info['size'], downloaded))
    if checksum.hexdigest().lower() != archive_info['supplied_md5'].lower():
        temporary_path.unlink()
        raise RuntimeError('Downloaded DUO archive failed its MD5 check')

    os.replace(str(temporary_path), str(destination))
    print('Verified archive checksum.')


def _load_archive_source(data_dir):
    for archive_path in (data_dir / 'DUO.zip', FIGSHARE_ARCHIVE):
        if not archive_path.is_file():
            continue
        try:
            source = _source_from_archive(archive_path)
        except zipfile.BadZipFile as error:
            print('Ignoring unreadable archive {}: {}'.format(
                archive_path, error))
            continue
        if source is not None:
            print('Using DUO archive: {}'.format(archive_path))
            return source

    _download_figshare_archive(FIGSHARE_ARCHIVE)
    source = _source_from_archive(FIGSHARE_ARCHIVE)
    if source is None:
        raise RuntimeError(
            'Downloaded archive does not contain a supported DUO layout')
    return source


def _split_training_data(train_data):
    images = train_data.get('images', [])
    if len(images) < 2:
        raise ValueError('DUO training split must contain at least two images')

    shuffled_images = list(images)
    random.Random(SPLIT_SEED).shuffle(shuffled_images)
    val_count = max(1, int(round(len(images) * VAL_FRACTION)))
    val_ids = {image['id'] for image in shuffled_images[:val_count]}

    train_images = [image for image in images if image['id'] not in val_ids]
    val_images = [image for image in images if image['id'] in val_ids]
    train_ids = {image['id'] for image in train_images}

    train_output = dict(train_data)
    train_output['images'] = train_images
    train_output['annotations'] = [
        annotation for annotation in train_data.get('annotations', [])
        if annotation['image_id'] in train_ids]

    val_output = dict(train_data)
    val_output['images'] = val_images
    val_output['annotations'] = [
        annotation for annotation in train_data.get('annotations', [])
        if annotation['image_id'] in val_ids]
    return train_output, val_output


def _prepare_split(source, split, annotation_data, source_split=None):
    source_split = source_split or split
    images = []
    image_sources = []
    seen_names = set()
    image_ids = set()

    for image in annotation_data.get('images', []):
        image_id = image['id']
        if image_id in image_ids:
            raise ValueError(
                '{} annotations contain duplicate image IDs'.format(split))
        image_ids.add(image_id)
        image_source, image_name = source.resolve_image(
            source_split, image['file_name'])
        if image_name in seen_names:
            raise ValueError(
                '{} split contains duplicate image filename {}'.format(
                    split, image_name))
        seen_names.add(image_name)
        updated_image = dict(image)
        updated_image['file_name'] = image_name
        images.append(updated_image)
        image_sources.append((image_source, image_name))

    if not images:
        raise ValueError('{} split has no images'.format(split))

    output_ids = {image['id'] for image in images}
    annotations = annotation_data.get('annotations', [])
    if any(annotation['image_id'] not in output_ids
           for annotation in annotations):
        raise ValueError(
            '{} split has annotations for unknown image IDs'.format(split))

    output_data = dict(annotation_data)
    output_data['images'] = images
    output_data['annotations'] = annotations

    image_dir = DUO_DIR / '{}2017'.format(split)
    for index, (image_source, image_name) in enumerate(image_sources, start=1):
        source.copy_image(image_source, image_dir / image_name)
        if index % 500 == 0:
            print('Prepared {} images from {} split'.format(index, split))

    annotation_dir = DUO_DIR / 'annotations'
    annotation_dir.mkdir(parents=True, exist_ok=True)
    annotation_path = annotation_dir / 'instances_{}2017.json'.format(split)
    temporary_path = annotation_path.with_name(annotation_path.name + '.part')
    with temporary_path.open('w', encoding='utf-8') as annotation_file:
        json.dump(output_data, annotation_file, ensure_ascii=False)
    os.replace(str(temporary_path), str(annotation_path))
    print('Prepared {} split: {} images, {} annotations'.format(
        split, len(images), len(annotations)))


def _is_prepared():
    for split in ('train', 'val', 'test'):
        annotation_path = (
            DUO_DIR / 'annotations' / 'instances_{}2017.json'.format(split))
        if not annotation_path.is_file():
            return False
        with annotation_path.open('r', encoding='utf-8') as annotation_file:
            annotation_data = json.load(annotation_file)
        _validate_categories(annotation_data, annotation_path)
        images = annotation_data.get('images', [])
        if not images:
            return False
        image_dir = DUO_DIR / '{}2017'.format(split)
        if any(not (image_dir / _safe_relative_path(
                image['file_name'])).is_file() for image in images):
            return False
    return True


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if _is_prepared():
        print('DUO is already prepared at {}'.format(DUO_DIR))
        return

    source = _source_from_directory(DUO_DIR)
    if source is None:
        source = _load_archive_source(DATA_DIR)

    train_data = source.read_annotations('train')
    test_data = source.read_annotations('test')
    val_data = source.read_annotations('val')

    if val_data is None:
        train_data, val_data = _split_training_data(train_data)
        print('No validation split found; reserved {:.0f}% of training data '
              'for validation (seed {}).'.format(
                  VAL_FRACTION * 100, SPLIT_SEED))

    _prepare_split(source, 'train', train_data)
    val_source_split = (
        'train' if source.annotation_path('val') is None else 'val')
    _prepare_split(source, 'val', val_data, source_split=val_source_split)
    _prepare_split(source, 'test', test_data)

    if not _is_prepared():
        raise RuntimeError('DUO preparation finished, but validation failed')
    print('DUO is ready for the RHCNet configs at {}'.format(DUO_DIR))


if __name__ == '__main__':
    main()
