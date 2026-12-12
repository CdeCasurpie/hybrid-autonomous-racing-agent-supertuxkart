import pytest

from mkagent.known_route.sectors import LapSplits


def kart(slot, position, metres, *, finished=False):
    return dict(id=slot, position=position, overall_distance=metres,
                has_finished_race=finished, speed=14., is_on_road=True)


def test_interpolated_sector_gaps_and_finish():
    splits = LapSplits(20., 1, count=2)
    for i in range(13):
        ego = kart(0, 2, i*2.-2.)
        rival = kart(1, 1, i*2.5-2.)
        splits.observe(i*.25, [ego, rival])
    report = splits.report(0, [ego, rival])
    assert report["leading_rival_id"] == 1
    assert report["sectors"][0]["sector_loss_s"] == pytest.approx(.3)
    assert report["sectors"][1]["cumulative_gap_s"] == pytest.approx(.55)


def test_initial_wrap_is_not_a_sector_split_and_rescue_jump_leaves_nulls():
    splits = LapSplits(100., 1, count=4)
    splits.observe(0., [kart(0, 1, -103.)])
    splits.observe(.1, [kart(0, 1, .5)])
    splits.observe(.2, [kart(0, 1, 60.)])
    splits.observe(.3, [kart(0, 1, 70.)])
    splits.observe(.4, [kart(0, 1, 78.)])
    result = splits.report(0, [kart(0, 1, 78.)])
    assert result["start_line_ego_s"] == .1
    crossings = [s["ego_crossing_s"] for s in result["sectors"]]
    assert crossings[:2] == [None, None] and crossings[3] is None
    assert crossings[2] == pytest.approx(.3625, abs=.00051)
