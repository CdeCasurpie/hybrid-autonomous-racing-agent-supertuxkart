from mkagent.known_route.khipu_eval import summarize


def test_rank_average_distinguishes_dnfs_from_infrastructure_errors():
    rows = [dict(track="hacienda", bots=4, status=s, position=p)
            for s, p in (("finished", 1), ("finished", 3), ("dnf", None), ("error", None))]
    result = summarize(rows)["hacienda"]
    assert result == dict(results=4, finishes=2, dnfs=1, errors=1, wins=1,
                          finished_positions=[1, 3], mean_position=3., mean_finished=2.)
