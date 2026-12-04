"""Checks of the pieces whose silent failure would change scores. No GPU needed.

    python -m worldnav.test_worldnav        # or: pytest worldnav/test_worldnav.py
"""

import os

import numpy as np
import torch

from worldnav import data, decide, features, metric


def straight(step, poses=31, pad=65):
    """[1, 1, pad, 3] straight path of `poses` poses with a fixed step, padded with its last pose."""
    x = step * torch.arange(pad).clamp(max=poses - 1).float()
    return torch.stack([x, torch.zeros(pad), torch.zeros(pad)], -1)[None, None], torch.tensor([[poses]])


def test_clip_rule_ends_where_tartandrive_clips_end():
    for step, expected in ((0.6, 17),      # fast: the last pose within 10 m of travel (16 x 0.6 = 9.6 m)
                           (0.3, 20),      # slow: 20 poses, once 5 m is covered
                           (0.2, 26)):     # very slow: the first pose past 5 m
        poses, count = decide.clip_rule(*straight(step))
        assert count.item() == expected, (step, count.item())
        assert torch.allclose(poses[0, 0, expected:, 0], poses[0, 0, expected - 1, 0].expand(65 - expected)), 'padding must repeat the last pose'


def test_clip_rule_extends_a_path_that_stopped_early():
    poses, count = decide.clip_rule(*straight(0.6, poses=8))       # 4.2 m sampled; the rule continues at the last step
    assert count.item() == 17 and abs(poses[0, 0, 16, 0].item() - 9.6) < 1e-4


def test_mirrored_instruction_swaps_sides_only_as_directions():
    assert features.mirror_text('Turn left at the brightly lit door.') == 'Turn right at the brightly lit door.'
    assert features.mirror_text('Stop right next to the Left wall.') == 'Stop right next to the Right wall.'
    assert features.mirror_text(features.mirror_text('Go right, then left, then RIGHT.')) == 'Go right, then left, then RIGHT.'


def path(length, n=16):
    xy = np.stack([np.linspace(0, length, n), np.zeros(n)], 1)
    return xy, np.zeros(n)


def test_metric_rewards_the_true_path_and_punishes_overshoot_more():
    truth = path(4.0)
    score = lambda p: metric.episode(*p, *truth)[0]
    assert abs(score(truth) - 1.0) < 1e-9
    assert score(path(3.2)) > score(path(5.0)), '20% short must beat 25% long'
    assert score(path(3.2)) < 1.0


def test_harder_fold_protocols_keep_drives_and_days_apart():
    if not (data.META / f"{data.SPLITS['val_unseen']}.pt").exists():
        return                                    # data not downloaded
    split, saved = data.load('val_unseen'), os.environ.get('WORLDNAV_FOLDS')
    recording = np.array(split.recording)
    try:
        for mode, key in (('recording', recording), ('day', np.array([r.split('_')[0] for r in recording]))):
            os.environ['WORLDNAV_FOLDS'] = mode
            fold = data.folds(split, 5)
            assert not np.isin(key[fold == 0], key[fold != 0]).any(), mode
    finally:
        os.environ.pop('WORLDNAV_FOLDS', None) if saved is None else os.environ.__setitem__('WORLDNAV_FOLDS', saved)
    assert np.isin(recording[data.folds(split, 5) == 0], recording[data.folds(split, 5) != 0]).mean() > 0.5       # the dev protocol shares drives


def test_world_model_action_units_and_stopping():
    from PIL import Image

    from worldnav import imagine
    path = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.1, 3 * np.pi]])
    assert imagine.action_of(path, 1, 'recon') == [1.0, 0.0, 0.0]                  # one waypoint spacing forward
    x, y, yaw = imagine.action_of(path, 9, 'recon')                                # a stopped path stays at its end
    assert (x, round(y, 6)) == (2.0, 0.4) and abs(abs(yaw) - np.pi) < 1e-9         # yaw wrapped into [-pi, pi]
    assert imagine.action_of(None, 5, 'tartan') == [0.0, 0.0, 0.0]                 # no motion
    assert imagine.prepare(Image.new('RGB', (640, 360), (255, 0, 0))).shape == (3, 224, 224)


def test_world_model_selectors_submit_the_candidate_they_rank_first():
    from worldnav import imagine
    row = {'score': np.array([0.5, 0.9, 0.1, 0.3]), 'lpips': np.array([0.4, 0.6, 0.2, 0.5]), 'match': np.array([0.1, 0.0, 0.2, 0.7])}
    random, head, instruction, goal, best = imagine.chosen_scores(row)
    assert (round(random, 9), head, best) == (0.45, 0.5, 0.9)      # candidate 0 is the head's decision
    assert goal == 0.1 and instruction == 0.3                      # lowest LPIPS -> candidate 2, highest match -> candidate 3


def test_kenyon_code_is_sparse_fixed_wiring_and_off_by_default():
    from worldnav.model import KenyonCode, TemporalHead
    code, x = KenyonCode(384, dendrites=4), torch.randn(2, 40, 384, generator=torch.Generator().manual_seed(0))
    assert (code.wiring.sum(1) == 7).all() and not code.wiring.requires_grad         # each cell reads 7 inputs, never trained
    drive = x @ code.wiring.T
    assert abs(float((drive > drive.topk(code.winners, -1).values[..., -1:]).float().mean()) - 0.05) < 0.002   # 5% of the cells win
    assert code(x).shape == x.shape
    head = TemporalHead([(16, 1024), (1, 1024)], [torch.linspace(0, 1, 14), torch.linspace(-1, 1, 14), torch.linspace(-1, 1, 14)])
    assert head.kenyon is None and not any('kenyon' in name for name in head.state_dict())   # the submitted architecture is untouched


def test_cka_is_one_for_the_same_geometry_and_zero_for_unrelated_ones():
    from worldnav import rosetta
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(400, 32, generator=g), torch.randn(400, 16, generator=g)
    turn = torch.linalg.qr(torch.randn(32, 32, generator=g))[0]
    assert abs(rosetta.cka(x, 3 * x @ turn) - 1) < 1e-9 and abs(rosetta.cka(x, y)) < 0.05      # rotation and scale do not matter


def test_platonic_sentences_follow_the_path_and_the_map_fits_its_pairs():
    from worldnav import platonic
    path = np.zeros((10, 3))
    path[:, 2] = np.linspace(0, 3.6, 10)                                     # a steady left turn, 0.4 rad per tick
    assert list(platonic.labels_of(path)) == [1] * 5 + [4] * 4 + [6]         # keeps turning left, stops within a second, stopped
    rng = np.random.default_rng(0)
    z = rng.normal(size=(50, 8))
    e = z @ rng.normal(size=(8, 3))
    assert np.allclose(platonic.ridge(z, z, e, 1e-9), e, atol=1e-4)


if __name__ == '__main__':
    for name, check in list(globals().items()):
        if name.startswith('test_'):
            check()
            print('ok', name)
