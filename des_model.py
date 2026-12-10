"""Run the Lab 4 Baku RaceFlow specification with a SimPy clock and gate resources."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from enum import IntEnum
from heapq import heappop, heappush
import json
from math import ceil, isfinite
from pathlib import Path

import numpy as np
import simpy


ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "experiments/lw6/calibration.json"
STATIONS = ("Sahil", "Icherisheher")


class Phase(IntEnum):
    COMPLETE = 2
    ARRIVE = 3
    DISPATCH = 4
    EXPIRE = 5
    RECOMMEND = 6
    ZERO_WALK_ARRIVE = 7
    ZERO_WALK_DISPATCH = 8
    ZERO_WALK_EXPIRE = 9
    JOURNAL = 10
    SNAPSHOT = 11
    STOP = 12


class At(simpy.Event):
    """An absolute-time timeout with the explicit precedence in Lab 4 § Route."""

    def __init__(self, env, time, phase):
        super().__init__(env)
        # SimPy's Timeout also sets these before scheduling. Keep the priority
        # here because the public timeout() factory always uses NORMAL.
        self._ok = True
        self._value = None
        env.schedule(self, priority=phase, delay=time - env.now)


@dataclass(frozen=True, slots=True)
class Gamma:
    shape: float
    scale_min: float

    @property
    def mean_min(self):
        return self.shape * self.scale_min


@dataclass(frozen=True, slots=True)
class Settings:
    strategy: str = "A"
    capacity: tuple[int, int] = (2, 2)
    walk_means_min: tuple[tuple[float, float], tuple[float, float]] = (
        (5.5, 13.0),
        (7.0, 16.5),
    )
    gate_means_min: tuple[float, float] = (0.05, 0.05)
    warmup_min: float = 30.0
    window_min: float = 60.0
    stop_min: float = 105.0
    spectator_deadline_min: float = 45.0
    ordinary_deadline_min: float = 30.0

    def __post_init__(self):
        if self.strategy not in ("A", "B", "C"):
            raise ValueError("strategy must be A, B or C")
        if len(self.capacity) != 2 or any(type(n) is not int or n < 1 for n in self.capacity):
            raise ValueError("expected two positive integer gate capacities")
        times = (
            self.warmup_min, self.window_min, self.stop_min,
            self.spectator_deadline_min, self.ordinary_deadline_min,
            *self.gate_means_min, *self.walk_means_min[0], *self.walk_means_min[1],
        )
        if not all(isfinite(n) and n >= 0 for n in times) or self.window_min <= 0:
            raise ValueError("invalid model times")
        if self.stop_min < self.window_min:
            raise ValueError("stop must follow the cohort window")


@dataclass(frozen=True, slots=True)
class Plan:
    number: int
    start_min: float
    ordinary_station: int | None
    service_min: tuple[float, float]
    walk_min: tuple[float, float] = (0.0, 0.0)
    reduced_speed: bool = False
    follow: bool = True
    patience_min: float | None = None
    journal_delay_min: float = 0.0

    @property
    def spectator(self):
        return self.ordinary_station is None


@dataclass(slots=True)
class Passenger:
    plan: Plan
    state: str = "before_entry"
    station: int | None = None
    queue_min: float | None = None
    admit_min: float | None = None
    exit_min: float | None = None
    leave_min: float | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    time_min: float
    waiting: tuple[int, int]
    busy: tuple[int, int]


@dataclass(frozen=True, slots=True)
class Result:
    settings: Settings
    passengers: tuple[Passenger, ...]
    snapshots: tuple[Snapshot, ...]
    live_area_person_min: float
    trace: tuple[tuple[float, int, str, str], ...]
    ledger: tuple[tuple[int, str, float, float], ...]


def recommend(settings, reduced_speed, follow, rank, waiting, busy):
    """Return a station index. B uses the 1-based rank over the spectator cohort."""
    walk = settings.walk_means_min[reduced_speed]
    nearest = 0 if walk[0] <= walk[1] else 1
    if not follow or settings.strategy == "A":
        return nearest
    if settings.strategy == "B":
        return 1 - nearest if rank % 5 in (2, 4) else nearest
    score = tuple(
        walk[i] + settings.gate_means_min[i] * (1 + (waiting[i] + busy[i]) / settings.capacity[i])
        for i in range(2)
    )
    if score[0] == score[1]:
        return nearest
    return 0 if score[0] < score[1] else 1


class Station:
    def __init__(self, model, capacity):
        self.model = model
        self.env = model.env
        self.gates = simpy.Resource(self.env, capacity=capacity)
        self.order = []
        self.waiting = {}
        self.dispatch_pending = False

    def join(self, person, zero_walk):
        now = self.env.now
        number = person.plan.number
        person.queue_min = now
        self.model.transition(person, "T04" if person.plan.spectator else "T03", "queued")
        self.model.log(person, "queued")
        decision = self.env.event()
        self.waiting[number] = (person, decision)
        heappush(self.order, (now, number))
        self.schedule_dispatch(Phase.ZERO_WALK_DISPATCH if zero_walk else Phase.DISPATCH)
        if person.plan.patience_min is not None:
            deadline = now + person.plan.patience_min
            phase = Phase.ZERO_WALK_EXPIRE if zero_walk and deadline == now else Phase.EXPIRE
            At(self.env, deadline, phase).callbacks.append(lambda _: self.expire(number))
        self.model.schedule_snapshot()
        return decision

    def schedule_dispatch(self, phase=Phase.DISPATCH):
        if not self.dispatch_pending:
            self.dispatch_pending = True
            At(self.env, self.env.now, phase).callbacks.append(self.dispatch)

    def dispatch(self, _):
        self.dispatch_pending = False
        while self.waiting and self.gates.count < self.gates.capacity:
            _, number = heappop(self.order)
            if number not in self.waiting:
                continue
            person, decision = self.waiting.pop(number)
            gate = self.gates.request()
            if not gate.triggered:
                raise RuntimeError("dispatch granted an occupied channel")
            person.admit_min = self.env.now
            self.model.transition(person, "T05", "in_gate")
            self.model.log(person, "admitted")
            decision.succeed(gate)
        self.model.schedule_snapshot()

    def expire(self, number):
        entry = self.waiting.pop(number, None)
        if entry is not None:
            person, decision = entry
            person.leave_min = self.env.now
            self.model.depart(person, "T06", "left")
            decision.succeed(None)
            self.model.schedule_snapshot()

    def complete(self, person, gate):
        person.exit_min = self.env.now
        self.gates.release(gate)
        self.model.depart(person, "T07", "passed")
        self.schedule_dispatch()
        self.model.schedule_snapshot()


class Model:
    def __init__(self, settings, capture, route_rule):
        self.settings = settings
        self.env = simpy.Environment(initial_time=-settings.warmup_min)
        self.capture = capture
        self.route_rule = route_rule
        self.stations = tuple(Station(self, count) for count in settings.capacity)
        self.passengers = []
        self.snapshots = []
        self.trace = []
        self.ledger = []
        self.live = 0
        self.last_live_min = self.env.now
        self.area = 0.0
        self.snapshot_pending = False

    def change_population(self, delta):
        now = self.env.now
        self.area += self.live * (now - self.last_live_min)
        self.live += delta
        self.last_live_min = now

    def transition(self, person, code, state):
        person.state = state
        self.mark(person, code, state)

    def mark(self, person, code, state):
        if self.capture:
            self.trace.append((self.env.now, person.plan.number, code, state))

    def log(self, person, event, delay=0.0):
        if self.capture:
            time = self.env.now
            message = (person.plan.number, event, time, time + delay)
            At(self.env, time + delay, Phase.JOURNAL).callbacks.append(lambda _: self.ledger.append(message))

    def depart(self, person, code, state):
        self.transition(person, code, state)
        self.change_population(-1)
        self.log(person, state, person.plan.journal_delay_min)

    def station_counts(self):
        return (
            tuple(len(station.waiting) for station in self.stations),
            tuple(station.gates.count for station in self.stations),
        )

    def schedule_snapshot(self):
        if 0 <= self.env.now < self.settings.window_min and not self.snapshot_pending:
            self.snapshot_pending = True
            At(self.env, self.env.now, Phase.SNAPSHOT).callbacks.append(self.snapshot)

    def snapshot(self, _):
        self.snapshot_pending = False
        self.snapshots.append(Snapshot(self.env.now, *self.station_counts()))

    def route(self, plan, rank):
        yield At(self.env, plan.start_min, Phase.RECOMMEND if plan.spectator else Phase.ARRIVE)
        person = Passenger(plan)
        self.passengers.append(person)
        self.change_population(1)
        self.transition(person, "T01", "entry")
        self.log(person, "entered")
        zero_walk = False
        if plan.spectator:
            if self.route_rule is None:
                person.station = recommend(
                    self.settings, plan.reduced_speed, plan.follow, rank, *self.station_counts(),
                )
            else:
                person.station = self.route_rule(self.settings, plan, rank, self.station_counts(), self.env.now)
            self.transition(person, "T02", "walking")
            walk = plan.walk_min[person.station]
            zero_walk = walk == 0
            yield At(self.env, self.env.now + walk, Phase.ZERO_WALK_ARRIVE if zero_walk else Phase.ARRIVE)
        else:
            person.station = plan.ordinary_station
        station = self.stations[person.station]
        gate = yield station.join(person, zero_walk)
        if gate is None:
            self.mark(person, "T09", "end")
            return
        yield At(self.env, self.env.now + plan.service_min[person.station], Phase.COMPLETE)
        station.complete(person, gate)
        self.mark(person, "T08", "end")


def simulate(settings, plans, *, capture=False, route_rule=None):
    model = Model(settings, capture, route_rule)
    known = set()
    rank = 0
    for plan in sorted(plans, key=lambda p: (p.start_min, p.number)):
        times = (plan.start_min, *plan.walk_min, *plan.service_min, plan.journal_delay_min)
        if not all(isfinite(t) for t in times) or any(t < 0 for t in times[1:]):
            raise ValueError("invalid time in passenger plan")
        if plan.number in known or not -settings.warmup_min <= plan.start_min <= settings.stop_min:
            raise ValueError("duplicate number or start outside the run")
        if plan.ordinary_station not in (None, 0, 1):
            raise ValueError("unknown station")
        if plan.spectator and not 0 <= plan.start_min < settings.window_min:
            raise ValueError("spectators start inside the cohort window")
        if plan.patience_min is not None and (not isfinite(plan.patience_min) or plan.patience_min < 0):
            raise ValueError("patience must be nonnegative or None")
        known.add(plan.number)
        rank += int(plan.spectator)
        model.env.process(model.route(plan, rank))
    model.snapshot_pending = True
    At(model.env, 0, Phase.SNAPSHOT).callbacks.append(model.snapshot)
    model.env.run(until=At(model.env, settings.stop_min, Phase.STOP))
    model.change_population(0)
    counts = Counter(person.state for person in model.passengers)
    if counts["entry"] or len(model.passengers) != len(known):
        raise RuntimeError("an arrival did not enter the specified lifecycle")
    if model.live != counts["walking"] + counts["queued"] + counts["in_gate"]:
        raise RuntimeError("population balance failed")
    waiting, busy = model.station_counts()
    if sum(waiting) != counts["queued"] or sum(busy) != counts["in_gate"]:
        raise RuntimeError("station balance failed")
    return Result(
        settings, tuple(model.passengers), tuple(model.snapshots), model.area,
        tuple(model.trace), tuple(model.ledger),
    )


def p90(values):
    ordered = sorted(values)
    return ordered[ceil(0.9 * len(ordered)) - 1] if ordered else None


def ordinary_metrics(group, deadline):
    waits = [p.admit_min - p.queue_min for p in group if p.admit_min is not None]
    on_time = sum(p.exit_min is not None and p.exit_min <= p.queue_min + deadline for p in group)
    return {
        "p90_wait_min": p90(waits),
        "coverage_30": on_time / len(group) if group else None,
        "cohort_size": len(group),
        "admitted": len(waits),
    }


def summarise(result):
    s = result.settings
    cohort = [p for p in result.passengers if 0 <= p.plan.start_min < s.window_min]
    viewers = [p for p in cohort if p.plan.spectator]
    ordinary = [p for p in cohort if not p.plan.spectator]
    viewer_times = [
        p.exit_min - p.plan.start_min for p in viewers
        if p.exit_min is not None and p.exit_min <= p.plan.start_min + s.spectator_deadline_min
    ]
    counts = Counter(p.state for p in result.passengers)
    stations = {}
    for index, name in enumerate(STATIONS):
        snapshots = result.snapshots
        area = sum(
            snap.busy[index] * (end - snap.time_min)
            for snap, end in zip(snapshots, [p.time_min for p in snapshots[1:]] + [s.window_min])
        )
        stations[name] = {
            "queue_max": max(p.waiting[index] for p in snapshots),
            "busy_gate_minutes": area,
            "utilisation": area / (s.window_min * s.capacity[index]),
            **ordinary_metrics(
                [p for p in ordinary if p.station == index], s.ordinary_deadline_min,
            ),
        }
    return {
        "spectator_p90_min": p90(viewer_times),
        "spectator_coverage_45": len(viewer_times) / len(viewers) if viewers else None,
        "spectators": len(viewers),
        "spectators_on_time": len(viewer_times),
        "spectators_left": sum(p.state == "left" for p in viewers),
        "ordinary": ordinary_metrics(ordinary, s.ordinary_deadline_min),
        "stations": stations,
        "population": {name: counts[name] for name in ("walking", "queued", "in_gate", "passed", "left")},
    }


def load_inputs(path=CALIBRATION):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def settings_for(inputs, **changes):
    gate = Gamma(**inputs["gate_gamma"])
    return replace(
        Settings(
            walk_means_min=tuple(tuple(row) for row in inputs["walk_means_min"]),
            gate_means_min=(gate.mean_min, gate.mean_min),
        ),
        **changes,
    )


def make_plans(settings, inputs, seed, *, empirical_service=False):
    """Draw potential outcomes on both routes before comparing strategies."""
    streams = np.random.SeedSequence(seed).spawn(8)
    arrival, mix, *independent = [np.random.default_rng(s) for s in streams]
    walk_streams = independent[:2]
    service_streams = independent[2:4]
    background_streams = independent[4:]
    size = inputs["spectator_count"]
    weights = inputs["spectator_weights"]
    width = settings.window_min / len(weights)
    bins = arrival.choice(len(weights), size=size, p=weights)
    starts = np.sort((bins + arrival.random(size)) * width)
    reduced = mix.random(size) < inputs["reduced_speed_share"]
    follow_prob = np.take(inputs["follow_share"], reduced.astype(int))
    follows = mix.random(size) < follow_prob
    shape = inputs["walk_shape"]
    means = np.asarray(settings.walk_means_min)[reduced.astype(int)]
    walk = tuple(
        rng.gamma(shape, means[:, i] / shape)
        for i, rng in enumerate(walk_streams)
    )
    gate = Gamma(**inputs["gate_gamma"])
    measured_min = np.asarray(inputs["gate_card_seconds"]) / 60 if empirical_service else None

    def draw_service(rng, count=None):
        if measured_min is not None:
            return rng.choice(measured_min, size=count)
        return rng.gamma(gate.shape, gate.scale_min, size=count)

    service = tuple(draw_service(rng, size) for rng in service_streams)
    plans = [
        Plan(
            i + 1, float(starts[i]), None, (float(service[0][i]), float(service[1][i])),
            (float(walk[0][i]), float(walk[1][i])), bool(reduced[i]), bool(follows[i]),
            inputs["patience_min"],
        )
        for i in range(size)
    ]
    for index, rng in enumerate(background_streams):
        times = []
        for interval in inputs["background"]:
            lo = max(interval["start_min"], -settings.warmup_min)
            hi = min(interval["end_min"], settings.stop_min)
            if hi > lo:
                count = rng.poisson((hi - lo) * interval["rate_per_min"][index])
                times.extend(rng.uniform(lo, hi, count))
        for start in sorted(times):
            duration = float(draw_service(service_streams[index]))
            plans.append(
                Plan(len(plans) + 1, float(start), index, (duration, duration), patience_min=inputs["patience_min"]),
            )
    return tuple(plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CALIBRATION)
    parser.add_argument("--strategy", choices=("A", "B", "C"), default="C")
    parser.add_argument("--gates", nargs=2, type=int, default=(2, 2), metavar=("SAHIL", "ICHERI"))
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--trace", type=Path, help="write transitions and deliveries to JSON")
    args = parser.parse_args()
    inputs = load_inputs(args.config)
    settings = settings_for(inputs, strategy=args.strategy, capacity=tuple(args.gates))
    result = simulate(settings, make_plans(settings, inputs, args.seed), capture=args.trace is not None)
    print(json.dumps(
        {"seed": args.seed, "settings": asdict(settings), "metrics": summarise(result)},
        ensure_ascii=False, indent=2, allow_nan=False,
    ))
    if args.trace:
        args.trace.write_text(
            json.dumps({"transitions": result.trace, "ledger": result.ledger}, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
