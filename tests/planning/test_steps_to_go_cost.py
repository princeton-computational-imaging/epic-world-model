"""No-GPU tests for the learned steps-to-go planning cost.

Verifies (1) the StepsToGoHead forward/steps shapes + [0,1] range, (2) the
StepsToGoCost aggregation modes produce a (B, S) cost, and (3) the key
behavioral property on a HELD-OUT demo: the cost DECREASES monotonically as the
current frame advances toward the demo's goal (the within-scene temporal-
distance signal), using the trained head + a one-demo fixture saved by
train_head.py.

The trained head + fixture are read from ``$STEPS_TO_GO_HEAD_DIR``; if they
are absent (fresh checkout / head not yet trained) the fixture-dependent test
is skipped so the suite still runs. The synthetic tests always run.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from stable_worldmodel.planning.objective import (
    StepsToGoCost,
    StepsToGoHead,
    load_steps_to_go_head,
)

HEAD_DIR = Path(os.environ.get('STEPS_TO_GO_HEAD_DIR', 'nk_steps_to_go_head'))


def _cost_from_head(head, aggregation='mean_last_half', H_skip=0):
    """Build a StepsToGoCost around an already-loaded head (no disk I/O)."""
    cost = StepsToGoCost.__new__(StepsToGoCost)
    torch.nn.Module.__init__(cost)
    cost.head = head
    cost.aggregation = aggregation
    cost.H_skip = H_skip
    cost.pred_key = 'predicted_emb'
    cost.goal_key = 'goal_emb'
    return cost


@torch.no_grad()
def test_head_shapes_and_range():
    head = StepsToGoHead(dim=16, hidden=(32, 16), denom=500.0).eval()
    zt = torch.randn(2, 3, 4, 16)
    zg = torch.randn(2, 3, 4, 16)
    out = head(zt, zg)
    assert out.shape == (2, 3, 4)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    steps = head.steps(zt, zg)
    assert steps.shape == (2, 3, 4)
    assert float(steps.max()) <= 500.0 + 1e-4


def test_cost_aggregation_shapes():
    head = StepsToGoHead(dim=8, hidden=(16, 8), denom=500.0)
    info = {
        'predicted_emb': torch.randn(2, 5, 6, 8),
        'goal_emb': torch.randn(2, 6, 8),
    }
    for agg in ('mean_last_half', 'final', 'min', 'mean'):
        c = _cost_from_head(head, aggregation=agg)(info)
        assert c.shape == (2, 5)
        assert torch.isfinite(c).all()


@pytest.mark.skipif(
    not (HEAD_DIR / 'weights.pt').exists()
    or not (HEAD_DIR / 'unit_test_demo.npz').exists(),
    reason='trained steps-to-go head / fixture not present',
)
def test_monotone_along_heldout_demo():
    """On a held-out demo, cost falls as the frame advances toward the goal.

    Feeds the demo's real projector-space latents as if the world model had
    perfectly predicted them (predicted_emb = frame_t; goal_emb = final frame)
    and checks the per-frame cost is strongly rank-correlated with true
    steps-to-go (a decreasing trend toward the goal). This is the within-scene
    temporal-distance signal the head is trained on; it is a lower-bar sanity
    check than the cross-scene long-range generalization reported in
    config.json (rho ~0.34).
    """
    head = load_steps_to_go_head(str(HEAD_DIR))
    fix = np.load(HEAD_DIR / 'unit_test_demo.npz')
    feats = torch.from_numpy(fix['feats'].astype(np.float32))  # (T, D)
    T = feats.shape[0]
    goal = feats[-1]  # final frame == goal

    # cost of each frame_t vs the goal, 'final' aggregation (single step).
    cost = _cost_from_head(head, aggregation='final')
    # shape (B=1, S=T, Tpred=1, D): each candidate is one frame.
    info = {
        'predicted_emb': feats[None, :, None, :],  # (1, T, 1, D)
        'goal_emb': torch.stack([feats[0], goal])[
            None
        ],  # (1, 2, D); [-1]=goal
    }
    c = cost(info)[0].numpy()  # (T,)
    true_steps = np.arange(T)[::-1].astype(float)  # steps-to-go = (T-1) - t

    # cost should INCREASE with steps-to-go (decrease toward the goal).
    rho = spearmanr(c, true_steps)[0]
    assert rho > 0.5, (
        f'cost not monotone toward goal on held-out demo: rho={rho}'
    )
    # and the last frame (at the goal) is the cheapest.
    assert float(c[-1]) < float(c[: T // 2].mean()), (
        'goal frame is not the cheapest'
    )


if __name__ == '__main__':
    test_head_shapes_and_range()
    test_cost_aggregation_shapes()
    if (HEAD_DIR / 'weights.pt').exists():
        test_monotone_along_heldout_demo()
        print('ALL STEPS-TO-GO COST TESTS PASSED (incl. fixture)')
    else:
        print('SYNTHETIC STEPS-TO-GO TESTS PASSED (fixture absent, skipped)')
