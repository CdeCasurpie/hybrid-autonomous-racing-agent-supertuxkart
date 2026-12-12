"""Recurrent PPO math primitives; engine collection is deliberately separate."""
import torch
from torch import nn


class ProgressReward:
    """Episode-local high-water mark; reset from the actual GO position."""
    def __init__(self, start):
        self.high = self.valid = float(start)

    def step(self, before, after, *, dt=1/30, offroad=False, rescue=False, finished=False,
             final_dnf=False, position=0, karts=8, max_delta=3.5, impact=False,
             rescue_cost_event=None, speed_drop=False):
        ds = float(after) - float(before)
        # Track relative motion, excluding teleports (including forward resets).
        if not rescue and abs(ds) <= max_delta:
            self.valid += ds
        new = max(self.valid - self.high, 0.)
        self.high = max(self.high, self.valid)
        performance = .003 * new - .02 * dt
        event = rescue if rescue_cost_event is None else rescue_cost_event
        cost = .3 * dt * offroad + float(event) + .25 * impact + .15 * speed_drop
        if finished:
            performance += 2 + (10 * (karts - position) / (karts - 1) if karts > 1 else 0)
        if final_dnf:
            performance -= 5
        return performance, cost


def race_potential(me, rivals, length, karts):
    """Bounded position and signed gap. No separate payment per pass."""
    if karts < 2:
        return 0.
    rank = (karts-int(me["position"]))/(karts-1)
    gaps = [(float(me["overall_distance"])-float(k["overall_distance"]))/max(length,1.)
            for k in rivals]
    gap = sum(max(-1.,min(1.,x)) for x in gaps)/max(len(gaps),1)
    return 3.*rank+2.*gap


def competitive_shaping(old, new, done, gamma=.9995):
    """Potential-based shaping telescopes; its terminal potential is zero."""
    return gamma * (0. if done else new) - old


class AsymmetricCritic(nn.Module):
    def __init__(self, privileged_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(privileged_dim + 256, 512), nn.SiLU(),
                                 nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 128),
                                 nn.SiLU(), nn.Linear(128, 2))

    def forward(self, privileged, actor_hidden):
        return self.net(torch.cat([privileged, actor_hidden.detach()], -1))


def gae(reward, value, next_value, terminated, boundary, gamma=.9995, lam=.98):
    """[T,B,2]. For truncation, next_value must use the final observation, not reset RGB."""
    advantage = torch.empty_like(value)
    acc = torch.zeros_like(value[0])
    for t in range(len(value)-1, -1, -1):
        delta = reward[t] + gamma * next_value[t] * (~terminated[t])[..., None] - value[t]
        acc = delta + gamma * lam * acc * (~boundary[t])[..., None]
        advantage[t] = acc
    return advantage, advantage + value


def statistics(logits, actions, forced):
    logp, entropy = [], []
    for i, head in enumerate(logits):
        cat = torch.distributions.Categorical(logits=head.float())
        logp.append(cat.log_prob(actions[..., i]))
        entropy.append(cat.entropy())
    free = ~forced
    return (torch.stack(logp,-1) * free).sum(-1), (torch.stack(entropy,-1) * free).sum(-1)


def policy_loss(logits, actions, forced, previous_logp, advantage, risk_weight, clip=.10):
    logp, entropy = statistics(logits, actions, forced)
    adv = advantage[..., 0] - risk_weight * advantage[..., 1]
    ratio = (logp - previous_logp).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(1-clip,1+clip) * adv).mean() - .005*entropy.mean()
