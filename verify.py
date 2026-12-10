"""Run the independent verification cases from reports/lw4_verification.md."""

from collections import Counter
from dataclasses import replace
from math import isclose
from statistics import mean

import numpy as np

from des_model import Plan, Settings, recommend, simulate, summarise


BASE = Settings(capacity=(1, 1), warmup_min=0, window_min=12, stop_min=12)
STATE_CODES = {"T02", "T03", "T04", "T05", "T06", "T07"}


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def by_number(result):
    return {p.plan.number: p for p in result.passengers}


def v1():
    ordinary = Plan(1, 4, 0, (3, 3))
    spectator = Plan(2, 0, None, (2, 2), (5, 10), patience_min=2, journal_delay_min=2)
    result = simulate(BASE, [ordinary, spectator], capture=True)
    records = by_number(result)
    require((records[1].admit_min, records[1].exit_min) == (4, 7), "ordinary rider must hold [4,7]")
    p = records[2]
    require((p.queue_min, p.admit_min, p.exit_min, p.leave_min) == (5, 7, 9, None),
            "the spectator gets the channel at the exact patience deadline")
    require((2, "passed", 9, 11) in result.ledger, "journal must preserve the physical timestamp")
    require(next(s for s in result.snapshots if s.time_min == 9).busy == (0, 0),
            "late journal must not keep the gate occupied")
    timed_out = simulate(BASE, [ordinary, replace(spectator, patience_min=1)], capture=True)
    leave = by_number(timed_out)[2]
    require((leave.leave_min, leave.admit_min) == (6, None), "earlier timeout must remove the viewer")
    require(summarise(timed_out)["spectator_coverage_45"] == 0, "departure stays in the denominator")
    for time, number, step, state in result.trace:
        print(f"  t={time:>4.1f}  id={number}  {step}  {state}")
    print("V1 PASS   wait=2.000 min, passage=9.000, journal=11.000, timeout variant leaves at 6.000")


def v2():
    cfg = replace(BASE, stop_min=10, window_min=6)
    plans = [
        Plan(1, 0, 0, (20, 20)),
        Plan(2, 1, 0, (1, 1), patience_min=2),
        Plan(3, 2, 0, (1, 1)),
        Plan(4, 3, 1, (2, 2)),
        Plan(5, 4, None, (2, 2), (30, 32)),
    ]
    result = simulate(cfg, plans, capture=True)
    live = {}
    trace = iter(result.trace)
    event = next(trace, None)
    incoming = set()
    for sample in result.snapshots:
        while event is not None and event[0] <= sample.time_min:
            _, number, step, state = event
            if step == "T01":
                require(number not in incoming, "duplicate arrival")
                incoming.add(number)
            if step in STATE_CODES:
                live[number] = state
            event = next(trace, None)
        totals = Counter(live.values())
        require(len(live) == len(incoming), "population breaks at a snapshot")
        require(sum(sample.waiting) == totals["queued"], "queue counts disagree with trace")
        require(sum(sample.busy) == totals["in_gate"], "gate counts disagree with trace")
        require(all(0 <= n <= limit for n, limit in zip(sample.busy, cfg.capacity, strict=True)),
                "a station exceeded its capacity")
    counts = summarise(result)["population"]
    require(counts == dict.fromkeys(counts, 1), f"expected one in each state, got {counts}")
    print(f"V2 PASS   {len(plans)} = {sum(counts.values())}, one in each state at close")


def v3():
    plans = [Plan(n, 1, 0, (0, 0), patience_min=0) for n in (4, 2, 3, 1)]
    result = simulate(BASE, plans, capture=True)
    require(
        all(p.queue_min == p.admit_min == p.exit_min == 1 for p in result.passengers),
        "zero service must resolve all simultaneous requests at once",
    )
    require([n for _, n, step, _ in result.trace if step == "T05"] == [1, 2, 3, 4],
            "same-time FIFO must use identifier order")
    require(all(s.waiting == (0, 0) and s.busy == (0, 0) for s in result.snapshots),
            "zero duration leaves no observable queue or occupied channels")
    print("V3 PASS   four simultaneous arrivals, all waits 0, grant order 1,2,3,4")


def v4():
    cfg = replace(BASE, window_min=8, stop_min=8)
    plans = [Plan(i, t, None, (2, 2)) for i, t in enumerate((0, 1, 5), 1)]
    result = simulate(cfg, plans, capture=True)
    starts = [p.admit_min for p in result.passengers]
    ends = [p.exit_min for p in result.passengers]
    waits = [p.admit_min - p.queue_min for p in result.passengers]
    viewer_p90 = summarise(result)["spectator_p90_min"]
    require(starts == [0, 2, 5] and ends == [2, 4, 7], "V4 independent timeline differs")
    require(waits == [0, 1, 0] and viewer_p90 == 3, "V4 independent metrics differ")
    print(f"V4 PASS   starts={starts}, exits={ends}, waits={waits}, mean={mean(waits):.6f}, p90={viewer_p90}")
    return result


def little(result):
    require(all(p.exit_min is not None for p in result.passengers), "Little requires a drained run here")
    duration = result.settings.stop_min
    average_population = result.live_area_person_min / duration
    throughput = len(result.passengers) / duration
    mean_sojourn = mean(p.exit_min - p.plan.start_min for p in result.passengers)
    relative_error = abs(average_population - throughput * mean_sojourn) / average_population
    return average_population, throughput, mean_sojourn, relative_error


def v5(reference):
    small = little(reference)
    require(all(isclose(a, b, abs_tol=1e-12) for a, b in zip(small[:3], (7/8, 3/8, 7/3), strict=True)),
            f"V5 exact reference differs: {small}")
    rng = np.random.default_rng(306)
    arrivals = np.cumsum(rng.exponential(1/0.7, 600))
    end = float(arrivals[-1] + 25)
    cfg = replace(BASE, window_min=end, stop_min=end)
    long = simulate(cfg, [Plan(i, float(t), 0, (0.7, 0.7)) for i, t in enumerate(arrivals, 1)])
    measured = little(long)
    require(measured[3] < 0.02, f"V5 relative error exceeds 2%: {measured[3]}")
    print(f"V5 PASS   reference L={small[0]:.6f}, lambda={small[1]:.6f}, W={small[2]:.6f}")
    print(f"          600 arrivals L={measured[0]:.6f}, lambda={measured[1]:.6f}, W={measured[2]:.6f}, "
          f"relative_error={measured[3]:.3e}")


def boundary_cases():
    cfg = replace(BASE, capacity=(2, 1), window_min=60, stop_min=105)
    result = simulate(cfg, [Plan(1, 0, None, (45, 45)), Plan(2, 0, None, (46, 46))])
    m = summarise(result)
    require(m["spectator_coverage_45"] == 0.5 and m["spectator_p90_min"] == 45,
            "the physical deadline must include 45 and exclude 46")
    require(m["population"]["passed"] == 2, "deadline must not alter physical state")

    fixed = replace(BASE, strategy="B")
    result = simulate(fixed, [Plan(n, 1, None, (1, 1)) for n in range(1, 8)])
    require([p.plan.number for p in result.passengers if p.station == 1] == [2, 4, 7],
            "B must send the correct ranks even in an incomplete group")
    require(recommend(fixed, False, False, 2, (0, 0), (0, 0)) == 0,
            "a viewer can decline the recommendation")

    adaptive = replace(
        BASE, strategy="C", walk_means_min=((5, 10), (5, 10)), gate_means_min=(1, 1),
    )
    require(recommend(adaptive, False, True, 1, (6, 0), (1, 0)) == 1, "13 vs 11 min")
    require(recommend(adaptive, False, True, 1, (4, 0), (1, 0)) == 0, "11 vs 11 min tie")
    print("Additional PASS   deadline 45/46, B ranks 2/4/7, and C scores 13/11 and 11/11")


def main():
    print("Baku RaceFlow — deterministic verification")
    v1()
    v2()
    v3()
    v5(v4())
    boundary_cases()
    print("5/5 Lab 4 checks passed")


if __name__ == "__main__":
    main()
