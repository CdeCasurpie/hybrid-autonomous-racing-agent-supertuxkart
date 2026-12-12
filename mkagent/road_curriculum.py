"""Continue B after paired validation; train and promote only on measured gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import json
import os
from pathlib import Path
import select
import statistics
import subprocess
import sys

from .eval_road_student import SEEN, execute


# Do not train on either the validation or final-reserved tracks.
EXPANDED = ("minigolf", "olivermath", "northern-village", "dirt-mixed-2",
            "rt2-sunset-speedway", "beyond-the-lighthouse")
TECHNICAL = ("cornfield_crossing", "boomyeet-circuit", "mesa-canyon")


def log(out, **event):
    line = json.dumps(event)
    print(line, flush=True)
    with (out/"progress.jsonl").open("a") as f:
        print(line, file=f)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pidfd_open(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # Some Python builds omit the wrapper although Linux/glibc support it.
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.pidfd_open(ctypes.c_int(pid), ctypes.c_uint(0))
    if fd < 0:
        code = ctypes.get_errno()
        if code == errno.ESRCH:
            raise ProcessLookupError(code, os.strerror(code))
        raise OSError(code, os.strerror(code))
    return fd


def group(rows, domain, bots):
    return [r for r in rows if r["domain"] == domain and r["bots"] == bots]


def mean(rows, key):
    return statistics.mean(r[key] for r in rows)


def diagnose(b, ref):
    solo_known = mean(group(b, "seen", 0), "clean_m_s")
    solo_novel = mean(group(b, "novel", 0), "clean_m_s")
    ref_known = mean(group(ref, "seen", 0), "clean_m_s")
    ref_novel = mean(group(ref, "novel", 0), "clean_m_s")
    transfer = (solo_novel/max(.1, solo_known))/(ref_novel/max(.1, ref_known))
    traffic_ratio = mean([r for r in b if r["bots"]], "clean_m_s") / max(
        .1, mean([r for r in b if not r["bots"]], "clean_m_s"))
    ref_traffic = mean([r for r in ref if r["bots"]], "clean_m_s") / max(
        .1, mean([r for r in ref if not r["bots"]], "clean_m_s"))
    traffic = traffic_ratio/max(.1, ref_traffic)
    if transfer < .93 and transfer <= traffic:
        choice = "generalization"
    elif traffic < .93:
        choice = "traffic"
    elif mean(b, "offroad_s") > .8:
        choice = "road"
    else:
        choice = "pace"
    return choice, dict(transfer=transfer, traffic_retention=traffic)


def acceptable(base, candidate):
    """Compare only complete matched grids, separately for seen and novel."""
    if len(candidate) != len(base) or any(r["status"] != "ok" for r in candidate):
        return False
    for domain in ("seen", "novel"):
        for bots in (0, 1):
            a, b = group(base, domain, bots), group(candidate, domain, bots)
            if (not a or len(a) != len(b) or
                    sum(r["finished"] for r in b) < sum(r["finished"] for r in a) or
                    mean(b, "offroad_s") > mean(a, "offroad_s")+.15 or
                    mean(b, "clean_m_s") < .95*mean(a, "clean_m_s")):
                return False
    return True


def evaluate(out, name, template, checkpoint, workers):
    jobs = [{**r, "checkpoint": str(checkpoint)} for r in template]
    scores = []
    with (out/f"{name}.jsonl").open("x") as f, ThreadPoolExecutor(workers) as pool:
        for row in pool.map(execute, jobs):
            scores.append(row)
            print(json.dumps(row), file=f, flush=True)
    return scores


def train(out, name, source, updates, tracks, mix, overrides, workers):
    # A fresh optimizer is reserved for an explicit ablation; retain PPO state.
    args = [sys.executable, "-B", "-u", "-m", "mkagent.train_road_student",
            "--kind", "b", "--resume", str(source), "--out", str(out/name),
            "--updates", str(updates), "--hours", "3", "--workers", str(workers),
            "--seed", str(481+updates), "--road-aux", "2", "--tracks", *tracks,
            "--kart-mix", *map(str, mix), "--difficulty", *(["3"] if max(mix) > 2 else ["1", "2"]),
            "--max-seconds", "90", "--save-every", "300", "--reward", json.dumps(overrides)]
    with (out/f"{name}.log").open("x") as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-pid", type=int)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    log(a.out, phase="waiting_for_evaluation")
    if a.after_pid:
        try:
            fd = pidfd_open(a.after_pid)
        except ProcessLookupError:
            pass
        else:
            try:
                select.select([fd], [], [])
            finally:
                os.close(fd)
    if not (a.eval/"summary.json").is_file():
        log(a.out, phase="blocked", reason="evaluation ended without summary")
        return
    report = json.loads((a.eval/"summary.json").read_text())
    rows = read_rows(a.eval/"paired.jsonl")
    base = [r for r in rows if r["policy"] == "b"]
    ref = [r for r in rows if r["policy"] == "2170"]
    if len(base) != 24 or len(ref) != 24 or any(r["status"] != "ok" for r in base+ref):
        log(a.out, phase="blocked", reason="incomplete matched validation")
        return
    choice, diag = diagnose(base, ref)
    log(a.out, phase="b2_started", choice=choice, sampling=report["b_sampling"], **diag)
    old_reward = dict(progress=1.5, road_exit=2., road_outside=.35, road_center=.06,
                      road_heading=.23, road_outside_limit=180, road_timeout_penalty=12., finish=5.)
    reward = old_reward.copy()
    expanded = list(EXPANDED)
    tracks, mix = list(SEEN), [1, 1, 1, 1, 1, 2]
    if choice == "generalization":
        # Repeated names implement a balanced seen/new sampling mix.
        tracks = list(SEEN)*2+expanded
    elif choice == "traffic":
        mix = [1, 1, 2, 2, 3, 4]
    elif choice == "road":
        reward.update(road_exit=2.8, road_outside=.48)
    else:
        reward.update(progress=1.7)
    train(a.out, "b2", a.b, 9086, tracks, mix, reward, a.workers)
    paths = sorted((a.out/"b2").glob("update_*.pt"))+[(a.out/"b2"/"last.pt")]
    best = None
    baseline_pace = mean(base, "clean_m_s")
    for path in paths:
        candidate = evaluate(a.out, "b2-"+path.stem, base, path, a.workers)
        if not acceptable(base, candidate):
            log(a.out, phase="b2_candidate_rejected", checkpoint=str(path))
            continue
        score = mean(candidate, "clean_m_s")
        log(a.out, phase="b2_candidate", checkpoint=str(path), clean_m_s=score,
            delta=score-baseline_pace)
        if score >= baseline_pace*1.02 and (best is None or score > best[0]):
            best = score, path, candidate
    if best is None:
        log(a.out, phase="b2_gate_closed", reason="no candidate met pace, road and finish gates")
        return
    _, path, candidate = best
    log(a.out, phase="b2_promoted_for_training_only", checkpoint=str(path))
    if sum(r["finished"] for r in candidate if r["domain"] == "novel") < 9:
        log(a.out, phase="b3_gate_closed", reason="fewer than 9/12 novel finishes")
        return
    log(a.out, phase="b3_started")
    train(a.out, "b3", path, 9986, list(SEEN)*2+expanded+list(TECHNICAL),
          [1, 1, 2, 2, 3, 4], reward, a.workers)
    result = evaluate(a.out, "b3-validation", base, a.out/"b3"/"last.pt", a.workers)
    log(a.out, phase="b3_evaluated", accepted=acceptable(candidate, result),
        note="No seven-D3 or delivery promotion without reserved-track final evaluation.")


if __name__ == "__main__":
    main()
