"""Unit tests for the PPO action-mask fix and the max-progress reward (run: python -m pytest tests -q)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkagent.model import TeacherNet  # noqa: E402
from mkagent.features import OBS_DIM  # noqa: E402
from mkagent.vec_env import RewardCfg, progress_step  # noqa: E402


def _batch(b=64, seed=0):
    torch.manual_seed(seed)
    net = TeacherNet()
    obs = torch.randn(b, OBS_DIM)
    logits, _ = net.logits(obs)
    act = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in logits], -1)
    return net, obs, act


def test_head_logps_match_old_logp_when_nothing_forced():
    net, obs, act = _batch()
    logits, _ = net.logits(obs)
    old, _ = net.dist_stats(logits, act)
    new = (net.head_logps(logits, act) * torch.ones(len(obs), 8)).sum(-1)
    assert torch.allclose(old, new, atol=1e-5)


def test_forced_head_gets_zero_policy_and_entropy_gradient():
    net, obs, act = _batch()
    logits, _ = net.logits(obs)
    logits = [l.detach().requires_grad_(True) for l in logits]
    free = torch.ones(len(obs), 8)
    free[:, 4] = 0.0                                   # drift forced by the env (macro)
    free[:, 6] = 0.0                                   # rescue forced (auto-rescue)
    adv = torch.randn(len(obs))
    logp = (net.head_logps(logits, act) * free).sum(-1)
    ent = (net.head_entropies(logits) * free).sum(-1)
    loss = -(logp * adv).mean() - 0.01 * ent.mean()
    loss.backward()
    assert logits[4].grad.abs().max() == 0 and logits[6].grad.abs().max() == 0
    for k in (0, 1, 2, 3, 5, 7):                       # free heads still learn
        assert logits[k].grad.abs().max() > 0


def test_partially_forced_rows():
    net, obs, act = _batch()
    logits, _ = net.logits(obs)
    logits = [l.detach().requires_grad_(True) for l in logits]
    free = torch.ones(len(obs), 8)
    free[:32, 4] = 0.0                                 # only the first half of the batch was in a drift macro
    (net.head_logps(logits, act) * free).sum().backward()
    assert logits[4].grad[:32].abs().max() == 0
    assert logits[4].grad[32:].abs().max() > 0


def test_progress_max_never_pays_twice():
    rc = RewardCfg(progress_mode="max", progress=1.0)
    maxd, total = None, 0.0
    # drive 0->10, rescue teleports back to 4, drive again 4->10 (already paid), then 10->13 (new)
    for b, a in [(0, 3), (3, 6), (6, 10), (10, 4), (4, 7), (7, 10), (10, 13)]:
        r, maxd = progress_step(rc, maxd, b, a)
        total += r
    assert abs(total - 13.0) < 1e-6                    # 10 m + 3 m, nothing twice
    assert maxd == 13


def _run(rc, seq):
    maxd, total, rs = None, 0.0, []
    for b, a in zip(seq[:-1], seq[1:]):
        r, maxd = progress_step(rc, maxd, b, a)
        rs.append(r); total += r
    return total, rs, maxd


def test_progress_max_sequences():
    rc = RewardCfg(progress_mode="max", progress=1.0)
    assert _run(rc, [0, 3, 6, 9, 9, 9])[0] == 9            # standing still pays nothing
    assert _run(rc, [0, 4, 8, 5, 8, 10])[0] == 10           # backwards and re-driving: paid once
    tot, rs, m = _run(rc, [40, 500, 500, 500, 500])         # glitch jump then still: nothing, ever
    assert tot == 0 and m == 40
    tot, rs, m = _run(rc, [40, 500, 41, 44])                # back to normal: progress resumes at once
    assert rs[-1] == 3 and m == 44
    tot, rs, _ = _run(rc, [-880, 0, 2, 4])                  # GO-line reset is not paid
    assert rs[0] == 0 and tot == 4
    r, m = progress_step(rc, 50.0, 50.0, 40.0)              # going backwards pays 0, not negative
    assert r == 0.0 and m == 50.0


def test_go_reset_and_glitch_no_double_payment():
    rc = RewardCfg(progress_mode="max", progress=1.0)
    assert _run(rc, [-880, 0, 2, 4, 1, 4])[0] == 4          # backwards after the start-line reset
    assert _run(rc, [-880, 0, 2, 4, 1, 4, 6])[0] == 6
    assert _run(rc, [0, 3, 40, 40, 4, 2, 4, 6])[0] == 6     # glitch, back, retrace: 3 + (6-3), nothing twice
    tot, _, m = _run(rc, [0, 4, 8, 12, 16, 20, 15, 20, 24])  # rescue backwards then retrace
    assert tot == 24 and m == 24


def test_progress_delta_mode_unchanged():
    rc = RewardCfg(progress=1.0)
    r, _ = progress_step(rc, None, 10.0, 12.5)
    assert abs(r - 2.5) < 1e-6
    r, _ = progress_step(rc, None, 12.5, 5.0)
    assert r == rc.progress_clip[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
