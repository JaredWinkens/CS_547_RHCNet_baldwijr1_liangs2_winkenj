import json
import zipfile

from tools import prepare_duo


def _write_split(archive, split, image_ids):
    images = []
    annotations = []
    for image_id in image_ids:
        filename = '{}.jpg'.format(image_id)
        images.append({'id': image_id, 'file_name': filename})
        annotations.append({
            'id': image_id,
            'image_id': image_id,
            'category_id': 1,
        })
        archive.writestr(
            'DUO/DUO/images/{}/{}'.format(split, filename),
            'fake image {}'.format(image_id).encode('ascii'))

    annotation_data = {
        'images': images,
        'annotations': annotations,
        'categories': [
            {'id': index + 1, 'name': name}
            for index, name in enumerate(prepare_duo.CLASSES)
        ],
    }
    archive.writestr(
        'DUO/DUO/annotations/instances_{}.json'.format(split),
        json.dumps(annotation_data))


def test_prepare_duo_archive_splits_train_and_keeps_test(
        tmp_path, monkeypatch):
    archive_path = tmp_path / 'DUO.zip'
    with zipfile.ZipFile(str(archive_path), 'w') as archive:
        _write_split(archive, 'train', range(10))
        _write_split(archive, 'test', [100])

    source = prepare_duo._source_from_archive(archive_path)
    assert source is not None
    train_data = source.read_annotations('train')
    test_data = source.read_annotations('test')
    assert source.read_annotations('val') is None

    train_data, val_data = prepare_duo._split_training_data(train_data)
    output_dir = tmp_path / 'prepared'
    monkeypatch.setattr(prepare_duo, 'DUO_DIR', output_dir)
    prepare_duo._prepare_split(source, 'train', train_data)
    prepare_duo._prepare_split(
        source, 'val', val_data, source_split='train')
    prepare_duo._prepare_split(source, 'test', test_data)
    source.archive.close()

    with (output_dir / 'annotations' / 'instances_train2017.json').open() as f:
        train_output = json.load(f)
    with (output_dir / 'annotations' / 'instances_val2017.json').open() as f:
        val_output = json.load(f)
    with (output_dir / 'annotations' / 'instances_test2017.json').open() as f:
        test_output = json.load(f)

    train_ids = {image['id'] for image in train_output['images']}
    val_ids = {image['id'] for image in val_output['images']}
    assert len(train_ids) == 9
    assert len(val_ids) == 1
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(10))
    assert [image['id'] for image in test_output['images']] == [100]
    assert prepare_duo._is_prepared()
