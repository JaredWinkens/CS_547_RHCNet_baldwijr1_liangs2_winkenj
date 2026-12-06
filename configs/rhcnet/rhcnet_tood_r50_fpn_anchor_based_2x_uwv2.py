_base_ = './rhcnet_tood_r50_fpn_anchor_based_2x_duo.py'

data_root = 'data/UWV2/'
classes = ('SeaCucumber', 'Shell')

data = dict(
    train=dict(
        ann_file=data_root + 'train/_annotations.coco.json',
        img_prefix=data_root + 'train/',
        classes=classes),
    val=dict(
        ann_file=data_root + 'val/_annotations.coco.json',
        img_prefix=data_root + 'val/',
        classes=classes),
    test=dict(
        ann_file=data_root + 'test/_annotations.coco.json',
        img_prefix=data_root + 'test/',
        classes=classes))

model = dict(bbox_head=dict(num_classes=len(classes)))

work_dir = 'work_dirs/rhcnet_uwv2'
test_checkpoint = work_dir + '/latest.pth'
test_eval = ['bbox']
test_work_dir = work_dir + '/test_output'
test_show_dir = test_work_dir + '/bbox_images'
test_show_score_thr = 0.3
