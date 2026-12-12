"""Temporal V4 PPO. Actor inputs: encoded RGB, executed action history, GRU."""
import argparse
import copy
import importlib.util
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from ..features import ACTION_NVEC, OBS_DIM, index_to_prev
from .model import State, StudentV4
from .ppo_core import AsymmetricCritic, gae, policy_loss, statistics
from .rollout import worker

TRACKS = ("abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing",
          "fortmagma", "gran_paradiso_island", "hacienda", "lighthouse", "olivermath", "zengarden")


class Pool:
    def __init__(self, specs):
        self.jobs, self.pipes = [], []
        ctx = mp.get_context("spawn")
        for spec in specs:
            p, c = ctx.Pipe()
            job = ctx.Process(target=worker, args=(c, spec), daemon=True)
            job.start()
            c.close()
            self.jobs.append(job)
            self.pipes.append(p)

    def recv(self, i, key):
        p = self.pipes[i]
        if not p.poll(90):
            raise TimeoutError(f"worker {i} timed out")
        tag, payload = p.recv()
        if tag != key:
            raise RuntimeError(f"worker {i}: {tag} {payload}")
        return payload

    def close(self):
        for p in self.pipes:
            p.close()
        for j in self.jobs:
            j.join(1)
            if j.is_alive():
                j.terminate()
                j.join()


def load(a, device):
    model = StudentV4().to(device)
    state = torch.load(a.init, map_location="cpu", weights_only=True) if a.init else None
    if state:
        model.load_state_dict(state["model"])
    spec = importlib.util.spec_from_file_location("ppo_guard_reference", a.champion / "agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The vendor submission prepends its private package; spawned workers must
    # import this experimental checkout instead of that partial package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    ref = module.Agent({"checkpoint": str(a.champion / "weights/student.pt"), "device": str(device)})
    model.champion.load_state_dict(ref.net.state_dict())
    assert ref.temperature == 1 and ref.use_look_back and not ref.drift_hold and not ref.nitro_hold
    return model, ref, state


def guard(ref, frame, speed, on):
    """Guard B decisions depend only on visual aux + image, not sampled controls."""
    ref.calls += 1
    rescue = ref._stuck(frame)
    if ref.speed_guard and ref.calls >= ref.warmup_steps:
        ref.slow = ref.slow + 1 if abs(speed) < ref.slow_speed else 0
        if ref.slow >= ref.slow_steps and ref.cooldown == 0:
            rescue, ref.slow, ref.cooldown = True, 0, 90
        ref.offroad = ref.offroad + 1 if ref.offroad_guard and on < ref.offroad_tau else 0
        if ref.offroad >= ref.offroad_steps and ref.cooldown == 0 and not rescue:
            rescue, ref.offroad, ref.cooldown = True, 0, 90
    return rescue


def run(a):
    if a.no_drift and not a.eval:
        raise ValueError("--no-drift is an evaluation-only intervention")
    if (a.drift_specialist or a.maneuver) and (not a.eval or a.init or a.no_drift):
        raise ValueError("Specialist evaluation requires an unchanged champion and no other drift intervention")
    if a.drift_specialist and a.maneuver:
        raise ValueError("Select only one specialist")
    torch.manual_seed(a.seed)
    if a.eval_cpu and not (a.eval or a.adv_audit):
        raise ValueError("--eval-cpu only applies to evaluation and read-only audits")
    if a.adv_audit and (a.eval or not a.init):
        raise ValueError("--adv-audit needs a saved PPO checkpoint and fresh training-style rollouts")
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.eval_cpu else "cpu")
    model, ref, saved = load(a, dev)
    auxiliary = []
    for path in sorted(a.human_aux.glob("*.npz")) if a.human_aux else ():
        with np.load(path) as data:
            if int(data["seed"]) in (1706428686,980912481):
                continue
            tick = data["tick"]
            starts = np.flatnonzero(tick[47:]-tick[:-47]==94)
            if len(starts):
                labels = {k:data[k] for k in ("x","spatial","base","prev","dynamics")}
                if "geometry" in data:
                    labels["geometry"] = data["geometry"]
                auxiliary.append((labels,starts))
    if a.human_aux and (not auxiliary or a.eval):
        raise ValueError("Human auxiliary mode needs training sequences")
    aux_rng = np.random.default_rng(a.seed)
    specialist = None
    drift_hidden = None
    if a.drift_specialist:
        from .drift_specialist import DriftSpecialist
        specialist = DriftSpecialist().to(dev).eval()
        specialist.load_state_dict(torch.load(a.drift_specialist,map_location="cpu",weights_only=True)["model"])
    maneuver = mh = gate_on = None
    if a.maneuver:
        from .maneuver import HEADS, ManeuverSpecialist
        maneuver = ManeuverSpecialist().to(dev).eval()
        maneuver.load_state_dict(torch.load(a.maneuver,map_location="cpu",weights_only=True)["model"])
    critic = AsymmetricCritic(OBS_DIM).to(dev)
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": 3e-5},
                             {"params": critic.parameters(), "lr": 1e-4}])
    start_update = 0
    if saved and "critic" in saved:
        critic.load_state_dict(saved["critic"])
        opt.load_state_dict(saved["optimizer"])
        start_update = saved["update"]
        if "torch_rng" in saved:
            torch.set_rng_state(saved["torch_rng"])
            if dev.type == "cuda" and "cuda_rng" in saved:
                torch.cuda.set_rng_state(saved["cuda_rng"])
    fixed = json.loads(a.eval.read_text()) if a.eval else []
    batch = len(fixed) if fixed else a.workers
    pool = Pool([dict(seed=a.seed+i+start_update*batch, tracks=TRACKS, laps=a.laps, max_s=a.max_s,
                      fixed=fixed[i] if fixed else None, brake_audit=a.brake_audit,
                      competitive=a.competitive) for i in range(batch)])
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    refs = [copy.copy(ref) for _ in range(batch)]
    for g in refs:
        g.reset()
    gen = [torch.Generator(device=dev).manual_seed((fixed[i][1] if fixed else a.seed+i)) for i in range(batch)]
    drift_gen = torch.Generator(device=dev).manual_seed(a.seed+341)
    prev = np.zeros((batch,8), np.float32)
    history = [[] for _ in range(batch)]
    state = model.initial(batch, dev)
    first = [pool.recv(i, "reset") for i in range(batch)]
    reports, complete = [], set()
    stamp = last = time.monotonic()
    def ten(x):
        return torch.as_tensor(np.asarray(x), device=dev)

    try:
        for update in range(start_update+1, a.updates+1):
            data = []
            critic_inputs = []
            for _ in range(a.rollout if not fixed else int(a.max_s*30)+2):
                frames, priv = zip(*first)
                for i, frame in enumerate(frames):
                    history[i] = ([frame] + history[i])[:3]
                stacked = [h + [h[-1]]*(3-len(h)) for h in history]
                prev_t = ten(prev)
                hidden = state.h
                with torch.no_grad():
                    x,s,b,aux = model.encode(ten(stacked), prev_t)
                    logits,_, state = model.step((x,s,b), prev_t, None,state)
                    v = critic(ten(priv), state.h)
                    forced = torch.zeros(batch,8,dtype=torch.bool,device=dev)
                    aux_np = aux[:,[52,58]].cpu().numpy()
                    forced[:,6] = ten([guard(g,f,z[0]*30,z[1]) for g,f,z in zip(refs,frames,aux_np)])
                    if a.test_force and update == start_update + 1 and not data:
                        forced[0,6] = True  # one synthetic override in a real simulator smoke
                    sampled = torch.stack([torch.cat([h[i].softmax(-1).multinomial(1,generator=gen[i])
                                                     for h in logits]) for i in range(batch)])
                    lp,_ = statistics(logits, sampled, forced)
                    executed = sampled.masked_fill(forced,1).cpu().numpy()
                    if a.no_drift:
                        executed[:,4] = 0  # preserve RNG draws; carry actual control as history
                    if specialist is not None:
                        logit,drift_hidden = specialist(x[:,None],prev_t[:,None],drift_hidden)
                        prob = logit[:,0].sigmoid()
                        if a.drift_mode=="sample":
                            drift = torch.rand(prob.shape,device=dev,generator=drift_gen)<prob
                        elif a.drift_mode=="argmax":
                            drift = prob>=.5
                        else:
                            drift = prob>=torch.where(prev_t[:,4]>.5,.35,.65)
                        executed[:,4] = drift.cpu().numpy()
                    if maneuver is not None:
                        joint, g, mh = maneuver(x[:,None],prev_t[:,None],mh)
                        if gate_on is None:
                            gate_on = torch.zeros(batch,dtype=torch.bool,device=dev)
                        gate_on = g[:,0].sigmoid()>=torch.where(gate_on,.45,.65)
                        for k,o in zip(HEADS,joint):
                            replacement = o[:,0].argmax(-1)
                            executed[:,k] = np.where(gate_on.cpu().numpy(),replacement.cpu().numpy(),executed[:,k])
                for pipe, action in zip(pool.pipes, executed):
                    pipe.send(action)
                after = [pool.recv(i,"step") for i in range(batch)]
                obs, rew, done, log = zip(*after)
                if not fixed:
                    data.append((x,s,b,prev_t,hidden,sampled,forced,lp,v,ten(rew).float(),ten(done)))
                    critic_inputs.append(ten(priv))
                prev = np.stack([index_to_prev(a) for a in executed])
                first = list(obs)
                for i, report in enumerate(log):
                    if report is not None and (not fixed or i not in complete):
                        reports.append(report)
                        complete.add(i)
                        with (a.out / "races.jsonl").open("a") as f:
                            f.write(json.dumps(report)+"\n")
                    if done[i]:
                        first[i] = pool.recv(i,"reset")
                        refs[i].reset()
                        prev[i] = 0
                        history[i] = []
                if any(done):
                    keep = ~ten(done)
                    state = State(state.h*keep[:,None],state.bank,state.count,state.tick*keep)
                    if drift_hidden is not None:
                        drift_hidden = drift_hidden*keep[None,:,None]
                    if mh is not None:
                        mh = mh*keep[None,:,None]
                        gate_on = gate_on & keep
                if fixed and len(complete)==batch:
                    print(json.dumps(reports),flush=True)
                    return
            if fixed:
                raise RuntimeError("Not all fixed races returned a result")
            x,s,b,p,h,act,force,old,v,reward,done = map(torch.stack,zip(*data))
            frames, priv = zip(*first)
            stacked = [([f]+g)[:3] for f,g in zip(frames,history)]
            stacked = [g+[g[-1]]*(3-len(g)) for g in stacked]
            with torch.no_grad():
                gx,gs,gb,_ = model.encode(ten(stacked),ten(prev))
                _,_,tail = model.step((gx,gs,gb),ten(prev),None,state)
                bootstrap = critic(ten(priv),tail.h)
                advantages, target = gae(reward,v,torch.cat([v[1:],bootstrap[None]]),done,done)
                raw_advantages = advantages
                advantages = (advantages - advantages.mean((0,1))) / advantages.std((0,1)).clamp_min(1e-4)
            # Reconstruct each 32-decision segment from its rollout boundary state.
            # Pass privileged observations only to the critic; they were stored separately.
            def replay(i,j):
                hs = h[i]
                ls, ctx = [], []
                for t in range(i,j):
                    if t>i:
                        hs = hs * (~done[t-1])[:,None]
                    st = model.initial(batch,dev)._replace(h=hs)
                    l,_, nxt = model.step((x[t],s[t],b[t]),p[t],None,st)
                    hs = nxt.h
                    ls.append(torch.cat(l,-1))
                    ctx.append(hs)
                return torch.stack(ls).split(tuple(ACTION_NVEC),-1), torch.stack(ctx)
            max_err = 0.
            for i in range(0,a.rollout,32):
                j = min(i+32,a.rollout)
                with torch.no_grad():
                    logits, _ = replay(i,j)
                    replay_lp,_ = statistics(logits,act[i:j],force[i:j])
                    err = (replay_lp-old[i:j]).abs().max().item()
                    max_err = max(max_err,err)
                    if err > 3e-4:
                        raise RuntimeError(f"Pre-update log ratio error: {err}")
            if a.adv_audit:
                brake = act[...,2].bool()
                pc, cost = advantages.unbind(-1)
                combined = pc-a.risk_weight*cost
                detail = {}
                for label,m in (("brake",brake),("no_brake",~brake)):
                    detail[label] = dict(n=int(m.sum()),
                        mean_performance=float(pc[m].mean()) if m.any() else None,
                        mean_cost=float(cost[m].mean()) if m.any() else None,
                        ratio_positive_flipped=float(((pc>0)&(combined<0))[m].float().mean()) if m.any() else None)
                (a.out/"advantage_audit.json").write_text(json.dumps(dict(
                    update=start_update, raw_channel_std=raw_advantages.std((0,1)).tolist(),
                    critic_explained_variance=(1-(target-v).var((0,1))/target.var((0,1)).clamp_min(1e-8)).tolist(),
                    risk_weight=a.risk_weight, details=detail, ratio_log_error=max_err),indent=2))
                return
            priv_data = torch.stack(critic_inputs)
            for _ in range(3):
                for i in torch.randperm((a.rollout+31)//32).tolist():
                    i *= 32
                    j = min(i+32,a.rollout)
                    logits, ctx = replay(i,j)
                    obj = policy_loss(logits,act[i:j],force[i:j],old[i:j],advantages[i:j],a.risk_weight)
                    obj += .5*nn.functional.smooth_l1_loss(critic(priv_data[i:j],ctx),target[i:j])
                    if auxiliary:
                        demo, starts = auxiliary[aux_rng.integers(len(auxiliary))]
                        start = int(aux_rng.choice(starts))
                        window = {k:ten(arr[start:start+48]).float() for k,arr in demo.items()}
                        st = model.initial(1,dev)
                        terms = []
                        for t in range(48):
                            with torch.set_grad_enabled(t>=32):
                                _,heads,st = model.step(tuple(window[k][t:t+1] for k in ("x","spatial","base")),
                                                        window["prev"][t:t+1],None,st)
                                if t>=32:
                                    y=window["dynamics"][t:t+1]
                                    valid=y.isfinite()
                                    e=nn.functional.smooth_l1_loss(heads["dynamics"],y.nan_to_num(),reduction="none")
                                    term=(e*valid).sum()/valid.sum().clamp_min(1)
                                    if "geometry" in window:
                                        g=window["geometry"][t:t+1]
                                        keep=g.isfinite()
                                        err=nn.functional.smooth_l1_loss(heads["geometry"],g.nan_to_num(),reduction="none")
                                        term=term+.5*(err*keep).sum()/keep.sum().clamp_min(1)
                                    terms.append(term)
                        obj += .1*torch.stack(terms).mean()
                    opt.zero_grad()
                    obj.backward()
                    grad = torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(critic.parameters()),.5,
                                                          error_if_nonfinite=True)
                    opt.step()
            now = time.monotonic()
            wall = now-stamp
            print(json.dumps(dict(update=update, loss=obj.item(), grad=grad.item(), ratio_log_error=max_err, forced=int(force.sum()),
                                  terminations=int(done.sum()), reward_channels=reward.sum((0,1)).tolist(),
                                  steps_s=(update-start_update)*batch*a.rollout/wall,
                                  vram_mib=torch.cuda.max_memory_allocated()/2**20 if dev.type=="cuda" else None)),flush=True)
            expired = a.hours and wall >= a.hours*3600
            if update==start_update+1 or now-last>=1800 or expired or update==a.updates:
                dest = a.out / f"update_{update:06d}.pt"
                tmp = dest.with_suffix(".tmp")
                ck = dict(model=model.state_dict(),critic=critic.state_dict(),optimizer=opt.state_dict(),
                          update=update,torch_rng=torch.get_rng_state())
                if dev.type=="cuda":
                    ck["cuda_rng"] = torch.cuda.get_rng_state()
                torch.save(ck,tmp)
                tmp.replace(dest)
                last = now
            if expired:
                break
    finally:
        pool.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--init",type=Path)
    parser.add_argument("--champion",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--eval",type=Path)
    parser.add_argument("--hours",type=float,default=0)
    parser.add_argument("--updates",type=int,default=1000000)
    parser.add_argument("--seed",type=int,default=3107)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--rollout",type=int,default=512)
    parser.add_argument("--laps",type=int,default=3)
    parser.add_argument("--max-s",type=int,default=250)
    parser.add_argument("--risk-weight",type=float,default=.6)
    parser.add_argument("--test-force",action="store_true")
    parser.add_argument("--no-drift",action="store_true")
    parser.add_argument("--drift-specialist",type=Path)
    parser.add_argument("--drift-mode",choices=["sample","argmax","hysteresis"],default="sample")
    parser.add_argument("--maneuver",type=Path)
    parser.add_argument("--brake-audit",action="store_true")
    parser.add_argument("--human-aux",type=Path,help="optional dynamics supervision; never imitates actions")
    parser.add_argument("--competitive",action="store_true",help="relative race shaping and 20/20/60 curriculum")
    parser.add_argument("--eval-cpu",action="store_true",help="use CPU inference while retaining native rendering")
    parser.add_argument("--adv-audit",action="store_true",help="replay one rollout and exit without any optimization")
    run(parser.parse_args())
