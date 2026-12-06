(function () {
  "use strict";

  const stations = {
    sahil: { name: "Сахил", walk: 5.5, service: 0.43 },
    icheri: { name: "Ичери-шехер", walk: 13, service: 0.46 }
  };
  const stationKeys = Object.keys(stations);
  const costs = { nearest: 0, split: 80, adaptive: 240 };
  const duration = 105;

  function percentile(values, quantile) {
    if (!values.length) return null;
    const ordered = [...values].sort((a, b) => a - b);
    return ordered[Math.ceil(ordered.length * quantile) - 1];
  }

  function addEvent(events, event) {
    let left = 0;
    let right = events.length;
    while (left < right) {
      const middle = (left + right) >>> 1;
      if (events[middle].at <= event.at) left = middle + 1;
      else right = middle;
    }
    events.splice(left, 0, event);
  }

  function simulate(policy, spectatorCount) {
    const passengers = [];
    const events = [];
    const free = { sahil: 0, icheri: 0 };

    for (let n = 0; n < spectatorCount; n += 1) {
      const rank = (n + 0.5) / spectatorCount;
      const release = rank < 0.70 ? 3 + rank * 28 : 22.6 + (rank - 0.70) * 120;
      events.push({ at: release, kind: "departure", index: n });
    }
    stationKeys.forEach((station, index) => {
      for (let n = 0; n < 76; n += 1) {
        const at = n * 0.96 + index * 0.28;
        events.push({ at, kind: "arrival", passenger: { station, arrival: at, spectator: false } });
      }
    });
    events.sort((a, b) => a.at - b.at);

    while (events.length) {
      const event = events.shift();
      if (event.kind === "departure") {
        let destination = "sahil";
        if (policy === "split" && event.index % 5 < 2) destination = "icheri";
        if (policy === "adaptive") {
          const estimate = (station) => Math.max(
            event.at + stations[station].walk,
            free[station]
          ) + stations[station].service;
          destination = estimate("sahil") <= estimate("icheri") ? "sahil" : "icheri";
        }
        const arrival = event.at + stations[destination].walk;
        addEvent(events, {
          at: arrival,
          kind: "arrival",
          passenger: { station: destination, release: event.at, arrival, spectator: true }
        });
      } else {
        const item = event.passenger;
        const start = Math.max(item.arrival, free[item.station]);
        const finish = start + stations[item.station].service;
        free[item.station] = finish;
        passengers.push({ ...item, start, finish });
      }
    }

    const eligible = passengers.filter((p) => p.spectator && p.finish - p.release <= 45);
    const ordinary = passengers.filter((p) => !p.spectator && p.arrival < 60);
    return {
      passengers,
      metrics: {
        spectatorP90: percentile(eligible.map((p) => p.finish - p.release), 0.9),
        ordinaryP90: percentile(ordinary.map((p) => p.start - p.arrival), 0.9),
        coverage: eligible.length / spectatorCount,
        cost: costs[policy]
      }
    };
  }

  globalThis.raceFlowModel = { simulate, stations, stationKeys, duration };
})();
