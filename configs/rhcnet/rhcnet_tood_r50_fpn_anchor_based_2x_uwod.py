_base_ = './rhcnet_tood_r50_fpn_anchor_based_2x_duo.py'

data_root = 'data/UWOD/'
classes = ('0B', '1B', '2B')

data = dict(
    train=dict(
        ann_file=data_root + 'annotations/coco/instances_train.json',
        img_prefix=data_root + 'imgs/train/',
        classes=classes),
    val=dict(
        ann_file=data_root + 'annotations/coco/instances_val.json',
        img_prefix=data_root + 'imgs/val/',
        classes=classes),
    test=dict(
        ann_file=data_root + 'annotations/coco/instances_test.json',
        img_prefix=data_root + 'imgs/test/',
        classes=classes))

model = dict(bbox_head=dict(num_classes=len(classes)))

work_dir = 'work_dirs/rhcnet_uwod'
test_checkpoint = work_dir + '/latest.pth'
test_eval = ['bbox']
test_work_dir = work_dir + '/test_output'
test_show_dir = test_work_dir + '/bbox_images'
test_show_score_thr = 0.3
