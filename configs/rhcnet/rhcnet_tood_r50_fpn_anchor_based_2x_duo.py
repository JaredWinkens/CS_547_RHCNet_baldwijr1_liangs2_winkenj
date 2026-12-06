_base_ = './rhcnet_tood_r50_fpn_2x_duo.py'
model = dict(bbox_head=dict(anchor_type='anchor_based'))

work_dir = 'work_dirs/rhcnet_duo'
test_checkpoint = work_dir + '/latest.pth'
test_eval = ['bbox']
test_work_dir = work_dir + '/test_output'
test_show_dir = test_work_dir + '/bbox_images'
test_show_score_thr = 0.3
