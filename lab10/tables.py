"""Regenerate the report's Markdown tables directly from the experiment files."""

from pathlib import Path
import re

from lab10.common import read_json


RULE_NAME = {"A": "А", "B": "Б", "C": "В"}
CASE_NAME = {"base": "Номинальный профиль", "background_-10": "Фон −10%", "background_+10": "Фон +10%",
             "viewers_-10": "Зрители −10%", "viewers_+10": "Зрители +10%", "follow_-20": "Согласие −20%",
             "follow_+20": "Согласие +20%", "empirical": "Эмпирический проход"}
CHECK = re.compile(r"<!-- table: ([a-z_]+) -->\s*.*?<!-- /table -->", re.DOTALL)


def number(value, decimals=2):
    if round(value, decimals) == 0:
        value = 0.0
    return f"{value:.{decimals}f}".replace(".", ",").replace("-", "−")


def span(ci, decimals=2):
    return f"{number(ci['mean'], decimals)} ± {number(ci['half'], decimals)}"


def title(key):
    rule, a, b = key.split("-")
    return f"{RULE_NAME[rule]} ({a}, {b})"


def markdown(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (header, ("---",) * len(header), *rows))


def status(row):
    return "У" if row["robust"] else "Г" if row["admissible"] else "—"


def build(outdir):
    precision = read_json(outdir / "precision.json")
    factorial = read_json(outdir / "factorial.json")
    search = read_json(outdir / "search.json")
    sensitivity = read_json(outdir / "sensitivity.json")
    replay = read_json(outdir / "replay.json")
    options = {row["config"]: row for row in search["configurations"]}
    tables = {}
    tables["levels"] = markdown(("Управляемый фактор", "Нижний уровень −", "Верхний уровень +"), [
        ("A. Каналы в Sahil", 3, 4), ("B. Каналы в Icherisheher", 3, 4),
        ("C. Правило навигации", "А, ближайший вход", "Б, фиксированные указатели"),
    ])
    tables["pilot"] = markdown(("Конфигурация", "Среднее p95, мин", "Пилотное s, мин", "n для 10%", "n для 5%"), [
        (title(row["config"]), number(row["mean"], 3), number(row["sd"], 3), row["n_10pct"], row["n_5pct"])
        for row in precision["pilot"]
    ])
    tables["prefixes"] = markdown(("Прогоны", "p95, мин ± h", "h / среднее, %"), [
        (row["n"], span(row, 3), number(100 * row["half"] / row["mean"], 2)) for row in precision["prefixes"]
    ])
    tables["budget"] = markdown(("Прогоны × длительность", "Стоп от финиша, мин", "p95, мин ± h", "Ожидания без допуска"), [
        (f"{row['n']} × {row['duration_min']} мин", row["stop_min"], span(row, 3),
         f"{row['censored']:,} / {row['total_ordinary']:,}".replace(",", " ")) for row in precision["budget"]
    ])
    tables["cells"] = markdown(("A", "B", "C", "Конфигурация", "Среднее p95, мин ± h"), [
        (*("+" if lev == 1 else "−" for lev in row["levels"]), title(row["config"]), span(row, 3))
        for row in factorial["cells"]
    ])
    terms = sorted(factorial["effects"], key=lambda row: -abs(row["mean"]))
    tables["effects"] = markdown(("Член", "Эффект, мин", "95%-й интервал, мин", "Отличим от нуля", "За порогом ±1 мин"), [
        (row["term"], number(row["mean"], 3), f"{number(row['lower'], 3)} … {number(row['upper'], 3)}",
         "Да" if row["detectable"] else "Нет", "Да" if row["practical"] else "Нет") for row in terms
    ])
    tables["search"] = markdown(("Sahil / Icheri", "А · 0 AZN", "Б · 120 AZN", "В · 340 AZN"), [
        (f"{a} / {b}", *[f"{span(options[f'{r}-{a}-{b}']['metrics']['p95'])} ({status(options[f'{r}-{a}-{b}'])})"
                        for r in "ABC"]) for a in range(2, 5) for b in range(2, 5)
    ])
    guards = dict.fromkeys(search["admissible_order"][:1] + search["robust_order"][:1]
                           + ["A-4-2", "B-3-3", "B-4-4", "C-4-4"])
    tables["guardrails"] = markdown(("Конфигурация", "Каналы", "p95 · верх, мин", "p90 зрителей · верх, мин", "Охват · низ, %"), [
        (title(key), options[key]["total_gates"], number(options[key]["metrics"]["p95"]["upper"], 3),
         number(options[key]["metrics"]["viewer_p90"]["upper"], 3),
         number(options[key]["metrics"]["coverage_pct"]["lower"], 2)) for key in guards
    ])
    tables["sensitivity"] = markdown(("Сценарий", *(title(key) for key in sensitivity["configs"])), [
        (CASE_NAME[case], *[f"{span(results[key]['metrics']['p95'], 3)} ({status(results[key])})"
                            for key in sensitivity["configs"]])
        for case in CASE_NAME if (results := sensitivity["cases"].get(case)) is not None
    ])
    des = {(r["profile"], r["gates"], r["rule"]): r["metrics"] for r in replay["des"]}
    selections = (("C-3-3", "viewer_p90_min", "p90 времени зрителей"), ("C-3-3", "ordinary_p90_min", "p90 обычных"),
                  ("B-4-4", "ordinary_p90_min", "p90 обычных"), ("A-1-1", "ordinary_p90_min", "p90 обычных"))
    items = [(config, label, des["mean", int(config[2]), config[0]][metric]) for config, metric, label in selections]
    tables["replay_des"] = markdown(("Режим", "Показатель, мин", "30 мин", "Уэлч", "Парное изменение"), [
        (title(config), label, span(row["before"], 3), span(row["after"], 3), span(row["delta"], 3))
        for config, label, row in items
    ])
    cases = replay["agent"]["cases"]
    tables["replay_abm"] = markdown(("Режим", "p90 зрителей при 30 мин", "p90 зрителей при разогреве Уэлча"), [
        ("DES, цель" if key == "des" else "Обновление 30 с" if key == "refresh=.5"
         else f"α = {key.removeprefix('alpha=').replace('.', ',')}",
         span(case["viewer_p90"]["before"], 3), span(case["viewer_p90"]["after"], 3))
        for key, case in cases.items()
    ])
    ranking = replay["ranking"]
    tables["ranks"] = markdown(("Метод", "Ранги при 30 мин", "Ранги при разогреве Уэлча"), [
        (label, " → ".join(ranking["old_orders"][key]["order"]), " → ".join(ranking["orders"][key]["order"]))
        for key, label in (("ahp", "AHP"), ("topsis", "TOPSIS"), ("ahp_minmax", "AHP, min–max"),
                           ("topsis_minmax", "TOPSIS, min–max"))
    ])
    return tables


def write(outdir, report: Path | None = None):
    tables = build(outdir)
    text = "# ЛР №10. Воспроизводимые таблицы\n\n" + "\n\n".join(
        f"<!-- table: {name} -->\n{table}\n<!-- /table -->" for name, table in tables.items())
    (outdir / "report_tables.md").write_text(text + "\n", encoding="utf-8")
    if report is not None:
        original = report.read_text(encoding="utf-8")
        if sorted(CHECK.findall(original)) != sorted(tables):
            raise ValueError("The report must contain one marker for each generated table")
        updated = CHECK.sub(lambda m: f"<!-- table: {m[1]} -->\n{tables[m[1]]}\n<!-- /table -->", original)
        report.write_text(updated, encoding="utf-8")
