import argparse

from mmcv import Config

from tools.test import _apply_config_defaults


def _args(**overrides):
    defaults = dict(
        checkpoint=None,
        eval=None,
        work_dir=None,
        show_dir=None,
        show_score_thr=None)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_configured_test_defaults_are_used():
    args = _args()
    cfg = Config(dict(
        test_checkpoint='work_dirs/model/latest.pth',
        test_eval=['bbox'],
        test_work_dir='work_dirs/model/eval',
        test_show_dir='work_dirs/model/eval/images',
        test_show_score_thr=0.25))

    _apply_config_defaults(args, cfg)

    assert args.checkpoint == 'work_dirs/model/latest.pth'
    assert args.eval == ['bbox']
    assert args.work_dir == 'work_dirs/model/eval'
    assert args.show_dir == 'work_dirs/model/eval/images'
    assert args.show_score_thr == 0.25


def test_duo_config_supports_config_only_test_command():
    cfg = Config.fromfile(
        'configs/rhcnet/rhcnet_tood_r50_fpn_anchor_based_2x_duo.py')
    args = _args()

    _apply_config_defaults(args, cfg)

    assert cfg.work_dir == 'work_dirs/rhcnet_duo'
    assert args.checkpoint == 'work_dirs/rhcnet_duo/latest.pth'
    assert args.eval == ['bbox']
    assert args.work_dir == 'work_dirs/rhcnet_duo/test_output'
    assert args.show_dir == 'work_dirs/rhcnet_duo/test_output/bbox_images'
    assert args.show_score_thr == 0.3


def test_explicit_test_options_override_config_defaults():
    args = _args(
        checkpoint='custom.pth',
        eval=['proposal'],
        work_dir='custom-output',
        show_dir='custom-images',
        show_score_thr=0.6)
    cfg = Config(dict(
        test_checkpoint='work_dirs/model/latest.pth',
        test_eval=['bbox'],
        test_work_dir='work_dirs/model/eval',
        test_show_dir='work_dirs/model/eval/images',
        test_show_score_thr=0.25))

    _apply_config_defaults(args, cfg)

    assert args.checkpoint == 'custom.pth'
    assert args.eval == ['proposal']
    assert args.work_dir == 'custom-output'
    assert args.show_dir == 'custom-images'
    assert args.show_score_thr == 0.6


def test_missing_checkpoint_has_actionable_error():
    args = _args()

    try:
        _apply_config_defaults(args, Config({}))
    except ValueError as error:
        assert 'test_checkpoint' in str(error)
    else:
        raise AssertionError('Expected a missing-checkpoint error')


def test_existing_score_threshold_default_is_preserved():
    args = _args(checkpoint='model.pth')

    _apply_config_defaults(args, Config({}))

    assert args.show_score_thr == 0.3
