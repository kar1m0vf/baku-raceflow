// All user-facing labels live here. The simulation model only returns measurements.
globalThis.raceFlowLocales = (() => {
  const messages = {
    en: {
      title: "Baku RaceFlow — after the finish",
      description: "Compare routes to two Baku Metro stations after the Grand Prix. An interactive simulation, not live metro data.",
      language: "Language",
      source: "View the project on GitHub",
      heading: "After the finish",
      intro: "Compare routes to two Baku Metro stations after the Grand Prix.",
      mode: "Simulated data",
      mapTitle: "Routes to the metro",
      ready: "Ready to start",
      running: "Running",
      paused: "Paused",
      complete: "Run complete",
      sea: "Caspian Sea",
      origin: "Spectator start",
      sahil: "Sahil",
      icheri: "Icherisheher",
      start: "Start",
      pause: "Pause",
      replay: "Replay",
      reset: "Reset to start",
      timeline: "Simulation time",
      controls: "Scenario and results",
      scenario: "Scenario",
      nearest: "Nearest station",
      nearestHelp: "All spectators walk to the nearest station",
      split: "Fixed split",
      splitHelp: "Send some spectators to the second station",
      adaptive: "Queue-aware routing",
      adaptiveHelp: "Compare walking time and expected wait",
      demand: "Spectators in the first hour",
      results: "Scenario results",
      spectator: "Spectator time to entry",
      ordinary: "Regular passengers’ wait",
      percentile: "90th percentile",
      cost: "Wayfinding cost",
      coverage: "Spectators through within 45 min",
      explainer: "90% of the group took no longer than the p90 time. The spectator p90 includes only those who entered within 45 minutes of setting off.",
      note: "Map based on OpenStreetMap. The starting point, queue parameters and costs are illustrative. Results are calculated in your browser.",
      minute: "min",
      queue: (value) => value + " in queue",
      stationDetail: (walk, queue, finished) => "Walking " + walk + " · In queue " + queue + " · Through " + finished,
    },
    ru: {
      title: "Baku RaceFlow — после финиша",
      description: "Интерактивное сравнение маршрутов к Бакинскому метро после финиша гонки.",
      language: "Язык",
      source: "Проект на GitHub",
      heading: "После финиша",
      intro: "Сравни, как зрители добираются до двух станций метро после гонки.",
      mode: "Демонстрационные данные",
      mapTitle: "Маршруты к метро",
      ready: "Готово к запуску",
      running: "Идёт прогон",
      paused: "Пауза",
      complete: "Прогон завершён",
      sea: "Каспийское море",
      origin: "Старт зрителей",
      sahil: "Сахил",
      icheri: "Ичери-шехер",
      start: "Запустить",
      pause: "Пауза",
      replay: "Повторить",
      reset: "Сначала",
      timeline: "Минута сценария",
      controls: "Сценарий и результаты",
      scenario: "Сценарий",
      nearest: "Ближайшая станция",
      nearestHelp: "Один маршрут для всех зрителей",
      split: "Фиксированное разделение",
      splitHelp: "Часть зрителей идёт ко второй станции",
      adaptive: "С учётом очереди",
      adaptiveHelp: "Сравнивается путь пешком и ожидание",
      demand: "Зрители за первый час",
      results: "Итог сценария",
      spectator: "Время зрителей до входа",
      ordinary: "Ожидание обычных пассажиров",
      percentile: "90-й процентиль",
      cost: "Расходы на навигацию",
      coverage: "Зрители, прошедшие за 45 мин",
      explainer: "p90 — время, в которое укладываются 90% участников. У зрителей — среди вошедших за 45 минут.",
      note: "Карта основана на OpenStreetMap. Точка старта, параметры очередей и расходы заданы для демонстрации. Итоги рассчитываются в браузере.",
      minute: "мин",
      queue: (value) => value + " в очереди",
      stationDetail: (walk, queue, finished) => "В пути " + walk + " · в очереди " + queue + " · прошли " + finished,
    },
  };

  const key = "baku-raceflow-language";
  const isSupported = (value) => value === "en" || value === "ru";
  function readPreference() {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }
  function initialLanguage() {
    const requested = new URLSearchParams(location.search).get("lang")?.toLowerCase();
    const preference = readPreference();
    return isSupported(requested) ? requested : isSupported(preference) ? preference : "en";
  }
  function rememberLanguage(language) {
    try {
      localStorage.setItem(key, language);
    } catch { /* The switch still works with storage disabled. */ }
    try {
      const url = new URL(location.href);
      url.searchParams.set("lang", language);
      history.replaceState(history.state, "", url);
    } catch { /* The switch also works if the URL cannot be updated. */ }
  }

  function applyLanguage(language) {
    const copy = messages[language];
    document.documentElement.lang = language;
    document.title = copy.title;
    document.querySelector(".brand").href = "?lang=" + language;
    document.querySelector('meta[name="description"]').content = copy.description;
    document.querySelectorAll("[data-i18n]").forEach((element) => {
      element.textContent = copy[element.dataset.i18n];
    });
    document.querySelectorAll("[data-i18n-label]").forEach((element) => {
      element.setAttribute("aria-label", copy[element.dataset.i18nLabel]);
    });
    document.querySelectorAll("[data-i18n-title]").forEach((element) => {
      element.title = copy[element.dataset.i18nTitle];
    });
    document.querySelectorAll("[data-language]").forEach((button) => {
      button.setAttribute("aria-pressed", String(button.dataset.language === language));
    });
    return copy;
  }

  return { initialLanguage, rememberLanguage, applyLanguage };
})();
