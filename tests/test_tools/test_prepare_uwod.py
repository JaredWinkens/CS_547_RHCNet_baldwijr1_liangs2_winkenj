import io
import json
import zipfile

from tools import prepare_uwod


def test_find_or_download_archive_uses_source_repository(tmp_path, monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append((request, timeout))
        return io.BytesIO(b'fake archive')

    monkeypatch.setattr(prepare_uwod, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(prepare_uwod.urllib.request, 'urlopen', fake_urlopen)

    archive_path = prepare_uwod.find_or_download_archive()

    assert requests[0][0].full_url == (
        'https://github.com/LehiChiang/Underwater-object-detection-dataset/'
        'archive/{}.zip'.format(prepare_uwod.COMMIT))
    assert requests[0][1] == 60
    assert archive_path.read_bytes() == b'fake archive'
    assert not archive_path.with_name(archive_path.name + '.part').exists()


def _write_uwod_archive(archive_path):
    with zipfile.ZipFile(str(archive_path), 'w') as archive:
        for split in prepare_uwod.SPLITS:
            filename = '{}.jpg'.format(split)
            annotation_data = {
                'images': [{'id': split, 'file_name': filename}],
                'annotations': [],
                'categories': [],
            }
            archive.writestr(
                'UWOD-source/annotations/coco/instances_{}.json'.format(
                    split),
                json.dumps(annotation_data))
            archive.writestr(
                'UWOD-source/imgs/{}/{}'.format(split, filename),
                'test image')
        archive.writestr('UWOD-source/README.md', 'ignored')


def test_main_extracts_archive_and_skips_prepared_dataset(
        tmp_path, monkeypatch):
    data_dir = tmp_path / 'data'
    dataset_dir = data_dir / 'UWOD'
    archive_path = tmp_path / 'UWOD.zip'
    _write_uwod_archive(archive_path)

    monkeypatch.setattr(prepare_uwod, 'DATA_DIR', data_dir)
    monkeypatch.setattr(prepare_uwod, 'UODD_DIR', dataset_dir)
    monkeypatch.setattr(
        prepare_uwod, 'find_or_download_archive', lambda: archive_path)

    prepare_uwod.main()

    assert prepare_uwod.is_prepared()
    for split in prepare_uwod.SPLITS:
        annotation_path = (
            dataset_dir / 'annotations' / 'coco' /
            'instances_{}.json'.format(split))
        with annotation_path.open('r', encoding='utf-8') as annotation_file:
            annotation_data = json.load(annotation_file)
        image_path = (
            dataset_dir / 'imgs' / split /
            annotation_data['images'][0]['file_name'])
        assert image_path.is_file()
    assert not (dataset_dir / 'README.md').exists()

    def fail_if_called(_):
        raise AssertionError('Prepared dataset should not be extracted again')

    monkeypatch.setattr(prepare_uwod, 'extract', fail_if_called)
    prepare_uwod.main()


def test_is_prepared_rejects_missing_image(tmp_path, monkeypatch):
    dataset_dir = tmp_path / 'UWOD'
    annotations_dir = dataset_dir / 'annotations' / 'coco'
    annotations_dir.mkdir(parents=True)
    monkeypatch.setattr(prepare_uwod, 'UODD_DIR', dataset_dir)

    for split in prepare_uwod.SPLITS:
        annotation_data = {
            'images': [{'id': split, 'file_name': '{}.jpg'.format(split)}],
            'annotations': [],
            'categories': [],
        }
        with (annotations_dir / 'instances_{}.json'.format(split)).open(
                'w', encoding='utf-8') as annotation_file:
            json.dump(annotation_data, annotation_file)
    image_dir = dataset_dir / 'imgs' / 'train'
    image_dir.mkdir(parents=True)
    (image_dir / 'train.jpg').write_bytes(b'test image')

    assert not prepare_uwod.is_prepared()
