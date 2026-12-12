"""Initial invariants; run with the protected v1c checkpoint."""
import argparse

import torch

from .model import StudentV4


def check(checkpoint, device):
    m = StudentV4(spatial=True).to(device).eval()
    m.champion.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    x = torch.randint(256, (2, 3, 144, 256, 3), dtype=torch.uint8, device=device)
    prev = torch.zeros(2, 8, device=device)
    hud = torch.zeros(2, 96, 128, 3, dtype=torch.uint8, device=device)
    with torch.no_grad():
        ref, _, aux = m.champion(x, prev)
        g, s, b, guard_aux = m.encode(x, prev)
        assert torch.equal(aux, guard_aux)
        logits, _, state = m.step((g, s, b), prev, hud, m.initial(2, device))
        for actual, expected in zip(logits, ref):
            assert torch.equal(actual, expected)
        rng = lambda: torch.Generator(device=device).manual_seed(104)
        def sample(logits, gen):
            return torch.cat([x.softmax(-1).multinomial(1, generator=gen) for x in logits], -1)
        assert torch.equal(sample(logits, rng()), sample(ref, rng()))
        fresh = m.initial(2, device)
        _, _, reset = m.step((g, s, b), prev, hud, state, reset=torch.ones(2, dtype=torch.bool, device=device))
        _, _, expected = m.step((g, s, b), prev, hud, fresh)
        assert all(torch.equal(a, b) for a, b in zip(reset, expected))
    print("exact logits, sampled controls, guard inputs and recurrent reset; parameters:",
          sum(p.numel() for p in m.parameters()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    check(a.checkpoint, a.device)
