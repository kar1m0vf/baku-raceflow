(function () {
  "use strict";

  const { simulate, stations, stationKeys, duration } = globalThis.raceFlowModel;
  const geometry = globalThis.raceFlowRoutes;
  const get = (id) => document.getElementById(id);
  const canvas = get("traffic");
  const ctx = canvas.getContext("2d");
  const timeline = get("timeline");
  const demand = get("demand");
  const play = get("play");
  const markers = Array.from(document.querySelectorAll("[data-station]"));
  const colors = { sahil: "#a4edc9", icheri: "#ffd587" };
  const number = new Intl.NumberFormat("ru", { maximumFractionDigits: 1 });
  const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });

  let scenario;
  let selected = "sahil";
  let position = 0;
  let frame = null;
  let previous = null;
  let lastDetails = "";

  function lineGeometry(route) {
    let distance = 0;
    return route.map(([x, y], index) => {
      const current = { x: x * canvas.width, y: y * canvas.height };
      if (index) {
        const [px, py] = route[index - 1];
        distance += Math.hypot(current.x - px * canvas.width, current.y - py * canvas.height);
      }
      return { ...current, distance };
    });
  }

  const lines = Object.fromEntries(stationKeys.map((key) => [key, lineGeometry(geometry[key])]));

  function routePoint(key, ratio) {
    const line = lines[key];
    const target = line.at(-1).distance * ratio;
    const index = line.findIndex((point) => point.distance >= target);
    if (index < 1) return line[0];
    const a = line[index - 1];
    const b = line[index];
    const progress = (target - a.distance) / (b.distance - a.distance || 1);
    return { x: a.x + progress * (b.x - a.x), y: a.y + progress * (b.y - a.y) };
  }

  function drawRoute(key, active) {
    const line = lines[key];
    ctx.beginPath();
    line.forEach(({ x, y }, index) => index ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.lineWidth = active ? 7 : 5;
    ctx.setLineDash(active ? [] : [9, 10]);
    ctx.strokeStyle = active ? colors[key] : "#ffd587a4";
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function dot(x, y, radius, fill, outline) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    if (outline) {
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = outline;
      ctx.stroke();
    }
  }

  function setPin(target, [x, y]) {
    target.style.left = (x * 100) + "%";
    target.style.top = (y * 100) + "%";
  }

  function timecode(minutes) {
    const seconds = Math.round(minutes * 60);
    return String(Math.floor(seconds / 60)).padStart(2, "0") + ":" + String(seconds % 60).padStart(2, "0");
  }

  function minutes(value) {
    return value === null ? "—" : number.format(value) + " мин";
  }

  function paint() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const active = scenario.passengers.some((p) => p.spectator && p.station === "icheri");
    drawRoute("icheri", active);
    drawRoute("sahil", true);

    const counts = {
      sahil: { walk: 0, queue: 0, finished: 0 },
      icheri: { walk: 0, queue: 0, finished: 0 }
    };
    scenario.passengers.forEach((passenger) => {
      const { station, release, arrival, start, finish, spectator } = passenger;
      const count = counts[station];
      if (spectator && position >= release && position < arrival) {
        const point = routePoint(station, (position - release) / (arrival - release));
        dot(point.x, point.y, 5.4, "#f4fff8", colors[station]);
        count.walk += 1;
      } else if (position >= arrival && position < start) {
        count.queue += 1;
      } else if (position >= finish) {
        count.finished += 1;
      }
    });

    stationKeys.forEach((key) => {
      const point = lines[key].at(-1);
      const queue = counts[key].queue;
      if (queue) dot(point.x, point.y, 10 + Math.min(Math.sqrt(queue) * 3, 27), colors[key] + "52");
      dot(point.x, point.y, 9, colors[key], "#143a36");
      get("label-" + key).textContent = queue + " в очереди";
    });
    dot(lines.sahil[0].x, lines.sahil[0].y, 8, "#ffffff", "#285044");
    timeline.value = position;
    get("clock").textContent = timecode(position) + " / " + timecode(duration);

    const current = counts[selected];
    const text = "В пути " + current.walk + " · в очереди " + current.queue + " · прошли " + current.finished;
    if (text !== lastDetails) get("station-detail").textContent = text;
    lastDetails = text;
  }

  function stop(status) {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    previous = null;
    play.textContent = position >= duration ? "Повторить" : "Запустить";
    get("play-status").textContent = status;
  }

  function update(timestamp) {
    if (previous !== null) position = Math.min(duration, position + (timestamp - previous) * 0.004);
    previous = timestamp;
    paint();
    if (position < duration) frame = requestAnimationFrame(update);
    else stop("Прогон завершён");
  }

  function loadScenario() {
    const policy = document.querySelector('input[name="strategy"]:checked').value;
    scenario = simulate(policy, Number(demand.value));
    position = 0;
    stop("Готово к запуску");
    const { spectatorP90, ordinaryP90, coverage, cost } = scenario.metrics;
    get("demand-value").textContent = demand.value;
    get("spectator-metric").textContent = minutes(spectatorP90);
    get("ordinary-metric").textContent = minutes(ordinaryP90);
    get("coverage-metric").textContent = percent.format(coverage);
    get("cost-metric").textContent = number.format(cost) + " AZN";
    paint();
  }

  play.addEventListener("click", () => {
    if (frame !== null) {
      stop("Пауза");
      return;
    }
    if (position >= duration) position = 0;
    play.textContent = "Пауза";
    get("play-status").textContent = "Идёт прогон";
    frame = requestAnimationFrame(update);
  });
  timeline.addEventListener("input", () => {
    position = Number(timeline.value);
    stop(position >= duration ? "Прогон завершён" : "Пауза");
    paint();
  });
  get("reset").addEventListener("click", () => {
    position = 0;
    stop("Готово к запуску");
    paint();
  });
  demand.addEventListener("input", loadScenario);
  document.querySelectorAll('input[name="strategy"]').forEach((option) => option.addEventListener("change", loadScenario));
  markers.forEach((marker) => {
    const name = marker.dataset.station;
    setPin(marker, geometry[name].at(-1));
    marker.addEventListener("click", () => {
      selected = name;
      markers.forEach((item) => item.setAttribute("aria-pressed", item === marker));
      get("station-name").textContent = stations[selected].name;
      paint();
    });
  });
  setPin(get("origin"), geometry.sahil[0]);
  loadScenario();
})();
