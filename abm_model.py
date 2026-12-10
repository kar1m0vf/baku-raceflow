"""Local station choices over the existing FIFO simulation."""

from math import floor

from des_model import recommend, simulate


class LocalDisplay:
    def __init__(self, refresh_min, sensitivity):
        if refresh_min <= 0 or sensitivity < 0:
            raise ValueError("invalid display refresh or sensitivity")
        self.refresh_min = refresh_min
        self.sensitivity = sensitivity
        self.interval = None
        self.reading = None

    def __call__(self, settings, plan, rank, counts, time):
        interval = floor(time / self.refresh_min)
        if interval != self.interval:
            self.interval, self.reading = interval, counts
        waiting, busy = self.reading
        walk = settings.walk_means_min[plan.reduced_speed]
        nearest = 0 if walk[0] <= walk[1] else 1
        if not plan.follow:
            return nearest
        score = [
            walk[i] + settings.gate_means_min[i] *
            (1 + self.sensitivity * (waiting[i] + busy[i]) / settings.capacity[i])
            for i in range(2)
        ]
        return min(range(2), key=lambda i: (score[i], i != nearest))


def reference_rule(settings, plan, rank, counts, time):
    return recommend(settings, plan.reduced_speed, plan.follow, rank, *counts)


def run(settings, plans, *, refresh_min=None, sensitivity=1, capture=False):
    rule = reference_rule if refresh_min is None else LocalDisplay(refresh_min, sensitivity)
    return simulate(settings, plans, capture=capture, route_rule=rule)
