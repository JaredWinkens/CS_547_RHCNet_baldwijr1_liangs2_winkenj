import json

from tools.prepare_uwv2 import ensure_validation_split


def _write_train_data(dataset_dir, image_count=20):
    train_dir = dataset_dir / 'train'
    train_dir.mkdir(parents=True)
    images = []
    annotations = []
    for image_id in range(image_count):
        filename = '{}.jpg'.format(image_id)
        images.append({
            'id': image_id,
            'file_name': filename,
            'width': 64,
            'height': 64,
        })
        annotations.append({
            'id': image_id,
            'image_id': image_id,
            'category_id': 1,
        })
        (train_dir / filename).write_bytes(
            'uwv2 image {}'.format(image_id).encode('ascii'))

    data = {
        'images': images,
        'annotations': annotations,
        'categories': [
            {'id': 1, 'name': 'SeaCucumber'},
            {'id': 2, 'name': 'Shell'},
        ],
    }
    with (train_dir / '_annotations.coco.json').open('w') as json_file:
        json.dump(data, json_file)


def test_ensure_validation_split_is_disjoint_and_repeatable(tmp_path):
    _write_train_data(tmp_path)

    ensure_validation_split(tmp_path)

    train_dir = tmp_path / 'train'
    val_dir = tmp_path / 'val'
    with (train_dir / '_annotations.coco.json').open() as json_file:
        train_data = json.load(json_file)
    with (val_dir / '_annotations.coco.json').open() as json_file:
        val_data = json.load(json_file)

    train_ids = {image['id'] for image in train_data['images']}
    val_ids = {image['id'] for image in val_data['images']}
    assert len(train_ids) == 18
    assert len(val_ids) == 2
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(20))
    assert (train_dir / '_annotations.coco.original.json').is_file()
    assert all((val_dir / image['file_name']).is_file()
               for image in val_data['images'])

    ensure_validation_split(tmp_path)

    with (train_dir / '_annotations.coco.json').open() as json_file:
        repeated_train_data = json.load(json_file)
    with (val_dir / '_annotations.coco.json').open() as json_file:
        repeated_val_data = json.load(json_file)
    assert repeated_train_data == train_data
    assert repeated_val_data == val_data
