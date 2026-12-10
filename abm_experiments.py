"""Calibrate one sensitivity and evaluate synchronized route choices."""

from collections import defaultdict
from dataclasses import replace
import csv
from statistics import mean, stdev
from math import sqrt

from scipy.stats import t

import abm_model
from des_model import Plan, load_inputs, make_plans, settings_for, simulate, summarise
from sd_experiments import OUTPUT


def measures(result):
    metrics = summarise(result)
    minutes = defaultdict(list)
    for p in result.passengers:
        if p.plan.spectator:
            minutes[int(p.plan.start_min)].append(p.station)
    shares = {minute: mean(group) for minute, group in minutes.items() if len(group) >= 20}
    jump = max((abs(share - shares[minute - 1]) for minute, share in shares.items()
                if minute - 1 in shares), default=0)
    return (metrics["spectator_p90_min"], metrics["ordinary"]["p90_wait_min"],
            metrics["spectator_coverage_45"]*100, jump*100)


def estimate(values):
    return mean(values), t.ppf(.975,len(values)-1)*stdev(values)/sqrt(len(values))


def line(label, rows):
    print(label, " | ".join(f"{m:.3f} ± {h:.3f}" for m,h in map(estimate,zip(*rows))))


def main():
    inputs=load_inputs()
    cfg=settings_for(inputs,strategy="C",capacity=(3,3))
    sample=[make_plans(cfg,inputs,seed) for seed in range(4101,4121)]
    des=[simulate(cfg,plans) for plans in sample]
    equivalent=abm_model.run(cfg,sample[0],capture=True)
    reference=simulate(cfg,sample[0],capture=True)
    assert reference.trace == equivalent.trace and reference.snapshots == equivalent.snapshots
    print(f"FIFO equivalence: {len(reference.trace)} identical transitions plus all station snapshots")
    area=reference.live_area_person_min
    individual=sum((p.exit_min if p.exit_min is not None else cfg.stop_min)-p.plan.start_min for p in reference.passengers)
    assert abs(area-individual)<1e-6
    n=len(reference.passengers)
    duration=cfg.stop_min+cfg.warmup_min
    print(f"DES/ABM balance {n} = {sum(p.exit_min is not None for p in reference.passengers)} exits + "
          f"{sum(p.exit_min is None for p in reference.passengers)} inside; "
          f"L={area/duration:.4f}; lambda={n/duration:.4f}; clipped W={individual/n:.4f}")
    check = replace(cfg, strategy="A", capacity=(1, 1), warmup_min=0, window_min=8, stop_min=8)
    control = [Plan(i, tm, None, (2, 2)) for i, tm in enumerate((0, 1, 5), 1)]
    drained = abm_model.run(check, control)
    assert drained.live_area_person_min == 7
    assert [p.exit_min for p in drained.passengers] == [2, 4, 7]
    print("Drained FIFO reference: L=0.875, lambda=0.375, W=2.333333, residual=0")
    base=[measures(r) for r in des]
    target=mean(r[0] for r in base)
    line("DES reference:",base)
    grid={}
    for alpha in (.6,.8,1,1.2,1.4,1.6):
        rows=[measures(abm_model.run(cfg,plans,refresh_min=3,sensitivity=alpha)) for plans in sample]
        grid[alpha]=rows
        line(f"alpha={alpha}:",rows)
    selected=min(grid,key=lambda a:abs(mean(row[0] for row in grid[a])-target))
    delayed=grid[selected]
    prompt=[measures(abm_model.run(cfg,plans,refresh_min=.5,sensitivity=selected)) for plans in sample]
    print(f"Single calibration target: viewer p90={target:.3f}; selected alpha={selected}")
    print("Columns: viewer p90 min | ordinary p90 min | coverage % | largest one-minute share jump pp")
    line("Fresh display:",prompt)
    line("Delayed minus DES:",[tuple(a-b for a,b in zip(x,y)) for x,y in zip(delayed,base)])
    line("Fresh minus delayed:",[tuple(a-b for a,b in zip(x,y)) for x,y in zip(prompt,delayed)])
    print("Manual update scenario: 2 displays × (120−20) extra updates × 0.25 staff-min = 50 staff-min")
    with (OUTPUT/"abm_runs.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(("config","seed","viewer_p90","ordinary_p90","coverage_pct","jump_pp"))
        for label,rows in [("des",base),*[(f"alpha={a}",r) for a,r in grid.items()],("refresh=.5",prompt)]:
            writer.writerows((label,4101+i,*row) for i,row in enumerate(rows))


if __name__ == "__main__":
    main()
