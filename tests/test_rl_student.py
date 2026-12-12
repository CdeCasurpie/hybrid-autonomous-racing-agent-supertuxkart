"""Tests for the visual-RL pieces: per-head masking and GAE (python tests/test_rl_student.py)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mkagent.rl_student import gae, log_prob_ent  # noqa: E402


def test_mask_zero_grad_on_forced_heads():
    torch.manual_seed(0)
    logits = [torch.randn(16, n, requires_grad=True) for n in (9, 3, 2, 2, 2, 2, 2, 2)]
    act = torch.stack([torch.randint(0, l.shape[1], (16,)) for l in logits], -1)
    free = torch.ones(16, 8); free[:, 6] = 0                 # auto-rescue forced
    lp, ent = log_prob_ent(logits, act, free)
    (lp.sum() + ent.sum()).backward()
    assert logits[6].grad.abs().max() == 0 and logits[0].grad.abs().max() > 0


def test_mask_none_equals_all_free():
    torch.manual_seed(1)
    logits = [torch.randn(8, n) for n in (9, 3, 2, 2, 2, 2, 2, 2)]
    act = torch.stack([torch.randint(0, l.shape[1], (8,)) for l in logits], -1)
    a, _ = log_prob_ent(logits, act)
    b, _ = log_prob_ent(logits, act, torch.ones(8, 8))
    assert torch.allclose(a, b)


def test_gae_matches_discounted_return_when_lambda_1():
    T, g = 5, 0.9
    r = torch.tensor([[1.], [0.], [2.], [0.], [1.]]); v = torch.zeros(T, 1); d = torch.zeros(T, 1)
    adv, ret = gae(r, v, d, torch.tensor([3.0]), g, 1.0)
    expect = sum(r[k, 0] * g ** k for k in range(T)) + 3.0 * g ** T
    assert abs(float(ret[0, 0]) - float(expect)) < 1e-5


def test_gae_no_bootstrap_across_done():
    r = torch.tensor([[1.], [1.], [1.]]); v = torch.tensor([[0.5], [0.5], [0.5]])
    d = torch.tensor([[0.], [1.], [0.]])                     # episode ends after step 1
    adv, ret = gae(r, v, d, torch.tensor([10.0]), 0.99, 0.95)
    assert abs(float(ret[1, 0]) - 1.0) < 1e-6                 # terminal: return = reward only
    assert float(ret[2, 0]) > 5                              # new episode bootstraps from last_v


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
