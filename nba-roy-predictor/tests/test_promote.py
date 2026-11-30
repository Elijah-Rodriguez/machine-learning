from roy.promote import decide

CHAMPION = {"ladder_quality": 0.665, "holdout_top1_hit": 0.8}


def test_promotes_when_ladder_quality_improves_and_guardrail_holds():
    promote, reasons = decide(CHAMPION, {"ladder_quality": 0.796, "holdout_top1_hit": 0.8})
    assert promote
    assert all(reason.startswith("PASS") for reason in reasons)


def test_rejects_small_improvement():
    promote, _ = decide(CHAMPION, {"ladder_quality": 0.670, "holdout_top1_hit": 0.8})
    assert not promote


def test_rejects_when_fewer_winners_picked():
    promote, reasons = decide(CHAMPION, {"ladder_quality": 0.9, "holdout_top1_hit": 0.6})
    assert not promote
    assert reasons[1].startswith("FAIL")
