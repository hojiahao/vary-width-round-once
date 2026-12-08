"""Check leave-one-out selection, signs, and aggregation before scientific timings are read."""
from statistics import median
from paired_analysis import FIXED, METHODS, ROUNDS, Run, paired


def test_fold():
    data = {}
    for rep in ROUNDS:
        # Both fixed competitors win three of the six training rounds for fold 7.
        # The median tie resolves to uniform even though group32 wins in round 7.
        for method in METHODS:
            choice = {"old":"uniform","new":"group32"}.get(method, method)
            u, g = (1,3) if rep<=3 else (3,1)
            ts = {"uniform":u,"group32":g,"group8":8,"old":u+0.25,"new":g+0.125}
            cost = ts[method]
            data[rep,method] = Run(10+cost,{"call":(cost,choice)})
    saves, calls, totals, _, _ = paired("mock","one",data)
    row = next(r for r in calls if r["selector"]=="new" and r["round"]==7)
    assert row["fixed_from_other_six_rounds"]=="uniform"
    assert row["selector_minus_reference_ms"] == -1.875
    assert row["same_fixed_minus_reference_ms"] == -2
    assert row["selector_minus_same_fixed_ms"] == 0.125
    assert len(totals)==14 and len(saves)==7
    contrast = next(r for r in saves if r["selector"]=="new" and r["baseline"]=="old")
    assert contrast["program_wins"] == 4 and contrast["program_saved_median_ms"]==2.125


if __name__ == "__main__":
    test_fold()
