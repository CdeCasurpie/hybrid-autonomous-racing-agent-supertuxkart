import json
from pathlib import Path

import numpy as np

from mkagent.minimap_map_observe import HUD_SHAPE
from mkagent.minimap_seen_lab import Matcher


def test_partial_observation_and_unknown(tmp_path: Path):
    rows = []
    for name, y in (("upper", 20), ("lower", 90)):
        mask = np.zeros(HUD_SHAPE, bool)
        mask[y:y+6, 15:95] = True
        np.savez(tmp_path/f"{name}.npz", mask=mask.astype(np.uint8), cycle=np.empty((0, 2)))
        rows.append(dict(track=name, file=f"{name}.npz"))
    (tmp_path/"index.json").write_text(json.dumps(dict(entries=rows)))
    road = np.zeros(HUD_SHAPE, bool)
    road[20:26, 15:70] = True
    blocked = np.zeros_like(road)
    blocked[20:26, 15:35] = True
    absent = np.zeros_like(road)
    matcher = Matcher(tmp_path)
    assert matcher.match(road, absent, blocked)["accepted"] == "upper"
    assert matcher.match(road, absent, road)["accepted"] is None
    assert Matcher(tmp_path, ["upper"]).match(road, absent, blocked)["accepted"] is None


def test_ambiguous_shape_does_not_select_direction(tmp_path: Path):
    mask = np.zeros(HUD_SHAPE, np.uint8)
    mask[20:30, 15:100] = 1
    np.savez(tmp_path/"shape.npz", mask=mask, cycle=np.empty((0, 2)))
    rows = [dict(track=name, file="shape.npz") for name in ("forward", "reverse")]
    (tmp_path/"index.json").write_text(json.dumps(dict(entries=rows)))
    clear = np.zeros(HUD_SHAPE, bool)
    result = Matcher(tmp_path).match(mask.astype(bool), clear, clear)
    assert result["margin"] == 0
    assert result["accepted"] is None
