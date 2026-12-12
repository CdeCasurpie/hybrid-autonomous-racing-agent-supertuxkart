"""Reference: one difficulty-3 bot alone (num_karts=1), same track/seed/laps; prints finish and lap times."""
import json, sys
from ..bench_difficulty import settings_with_difficulty
from ..vec_env import make_backend


def main(track, seed, laps=3, difficulty=3, karts=1):
    from stk_agent.config import Participant
    b = make_backend(render=False)
    s = settings_with_difficulty(b.settings, difficulty, track=track, seed=seed, laps=laps, num_karts=karts, max_seconds=600)
    r = b.reset(s, [Participant("obs", 0, kind="bot", observe=True)])
    from ..v4.pace import Pace
    pace = Pace(r["track"]["length"],laps)
    previous = None
    laps_t, lap, tick, first = [], 0, 0, None
    while True:
        snap = b.step({}, render=False); tick += 1
        k = snap["state"]["karts"][0]
        if first is None and snap["state"]["phase"] in ("GO_PHASE", "MUSIC_PHASE", "RACE_PHASE"):
            first = tick / 60.0
        distance = float(k["overall_distance"])
        if first is not None and previous is not None:
            finish=bool(k["has_finished_race"])
            t=float(k["finish_time"]) if finish else tick/60-first+1/60
            pace.update(previous,distance,t,1/60,float(k["speed"]),finish=finish)
        previous = distance
        if int(k.get("finished_laps", 0)) > lap:
            lap = int(k["finished_laps"]); laps_t.append(float(k["finish_time"]) if k["has_finished_race"] else tick / 60.0)
        if k["has_finished_race"] or not snap["running"]:
            break
    b.close()
    d = [round(b_ - a_, 2) for a_, b_ in zip([first] + laps_t[:-1], laps_t)]
    print(json.dumps(dict(track=track, seed=seed,
                          bot_solo_time=float(k["finish_time"]) if k["has_finished_race"] else None,
                          lap_times=d,pace=pace.summary())))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
