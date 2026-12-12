"""Offline split timing for the ego kart and native rivals."""
from collections import Counter
from math import isfinite


class LapSplits:
    """First crossings only. A rescue jump cannot earn intermediate splits."""
    def __init__(self, length, laps, count=12):
        self.length = float(length)
        if not isfinite(self.length) or self.length <= 0 or laps <= 0 or count <= 0:
            raise ValueError("invalid lap/sector dimensions")
        self.thresholds = [self.length*i/count for i in range(laps*count+1)]
        self.slots = len(self.thresholds)-1
        self.rows = {}
        self.ego = [dict(frames=0, speed_total=0., offroad_frames=0, rescues=0,
                         drift_frames=0, brake_frames=0, owners=Counter(), reasons=Counter())
                    for _ in range(self.slots)]

    def observe(self, time_s, karts):
        for kart in karts:
            ident = int(kart["id"])
            state = self.rows.setdefault(ident, {
                "last": None, "next": 0, "splits": [None]*len(self.thresholds)})
            # Native lap completion is authoritative at the finish line.
            # Avoid treating an initial negative lap-index wrap as a shortcut.
            progress = float(kart["overall_distance"])
            if not isfinite(progress):
                continue
            if kart["has_finished_race"]:
                progress = max(progress, self.thresholds[-1])
            previous = state["last"]
            state["last"] = (time_s, progress)
            if previous is None or time_s <= previous[0]:
                continue
            old_time, old_progress = previous
            delta = progress-old_progress
            if delta <= 0:
                continue
            while state["next"] < len(self.thresholds):
                i = state["next"]
                boundary = self.thresholds[i]
                if boundary > progress:
                    break
                state["next"] += 1
                if boundary < old_progress:
                    continue
                if i == 0:
                    # STK can switch the lap index at the initial line.
                    # This may jump from -lap length to small positive values.
                    split = time_s if delta > 10. else old_time+(time_s-old_time)*(boundary-old_progress)/delta
                elif delta <= 10.:
                    split = old_time+(time_s-old_time)*(boundary-old_progress)/delta
                elif i == len(self.thresholds)-1 and kart["has_finished_race"]:
                    split = time_s
                else:
                    continue
                state["splits"][i] = round(split, 3)

    def ego_action(self, kart, action, owner, reason):
        progress = float(kart["overall_distance"])
        if not isfinite(progress):
            return
        # Before crossing the initial line, charge the launch to sector one.
        sector = min(self.slots-1, max(0, int(progress/(self.thresholds[1]-self.thresholds[0]))))
        stats = self.ego[sector]
        stats["frames"] += 1
        stats["speed_total"] += float(kart["speed"])
        stats["offroad_frames"] += not kart["is_on_road"]
        stats["rescues"] += bool(action["rescue"])
        stats["drift_frames"] += bool(action["drift"])
        stats["brake_frames"] += bool(action["brake"])
        stats["owners"][owner] += 1
        if reason:
            stats["reasons"][reason] += 1

    def report(self, ego_id, final_karts):
        def splits(ident):
            return self.rows.get(ident, {}).get("splits", [None]*len(self.thresholds))

        rivals = [k for k in final_karts if int(k["id"]) != ego_id]
        rival = min(rivals, key=lambda k: int(k["position"]), default=None)
        rival_id = int(rival["id"]) if rival is not None else None
        a, b = splits(ego_id), splits(rival_id)
        rows = []
        for i, (lo, hi) in enumerate(zip(self.thresholds, self.thresholds[1:])):
            ego_t, rival_t = a[i+1], b[i+1]
            # Compare elapsed-from-green through sector 1, then segment
            # traversal time. Do not infer a missing crossing or a DNF.
            ego_from, rival_from = (a[i], b[i]) if i else (0., 0.)
            ego_sector = ego_t-ego_from if ego_t is not None and ego_from is not None else None
            rival_sector = (rival_t-rival_from
                            if rival_t is not None and rival_from is not None else None)
            gap = ego_t-rival_t if ego_t is not None and rival_t is not None else None
            loss = (ego_sector-rival_sector
                    if ego_sector is not None and rival_sector is not None else None)
            stats = self.ego[i].copy()
            speed_total = stats.pop("speed_total")
            stats["mean_speed_m_s"] = round(speed_total/stats["frames"], 3) if stats["frames"] else None
            rows.append(dict(sector=i+1, from_m=round(lo, 2), to_m=round(hi, 2),
                             ego_crossing_s=ego_t, rival_crossing_s=rival_t,
                             cumulative_gap_s=round(gap, 3) if gap is not None else None,
                             sector_loss_s=round(loss, 3) if loss is not None else None,
                             **stats))
        return dict(leading_rival_id=rival_id, start_line_ego_s=a[0],
                    start_line_rival_s=b[0], sectors=rows)
