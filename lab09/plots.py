"""Render membership functions and full threshold curves from the experiment."""

from io import StringIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fis import DOMAINS, TERMS, trap


LABELS = {
    "rate": ("Интенсивность, пак./с", ("Низкая", "Средняя", "Высокая")),
    "size": ("Средний размер, Б", ("Малый", "Средний", "Большой")),
    "fanout": ("Нормированный охват", ("Узкий", "Широкий", "Очень широкий")),
    "threat": ("Оценка угрозы, баллы", ("Безопасный", "Подозрительный", "Вредоносный")),
}
COLORS = ("#176b60", "#9b4a20", "#395398")
LINESTYLES = ("-", "--", "-.")


def membership_figure(chosen):
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 3.75), layout="constrained")
    for ax, (variable, baseline) in zip(axes.flat, TERMS.items(), strict=True):
        lo, hi = DOMAINS[variable]
        x = np.linspace(lo, hi, 1001)
        title, labels = LABELS[variable]
        for k, label, color, style in zip(baseline, labels, COLORS, LINESTYLES, strict=True):
            ax.plot(x, trap(x, *baseline[k]), label=label, color=color, linestyle=style, linewidth=1.6)
            if baseline[k] != chosen[variable][k]:
                ax.plot(x, trap(x, *chosen[variable][k]), color=color, linestyle=":", linewidth=1.25)
        ax.set(xlim=(lo, hi), ylim=(-.03, 1.08), yticks=(0, .5, 1), ylabel="μ")
        ax.set_title(title, loc="left", fontweight="bold", pad=4)
        ax.grid(alpha=.22)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.10), ncol=3, frameon=False,
                  fontsize=8.5, handlelength=2.15, columnspacing=1)
    return fig


def threshold_figure(rows, best):
    fig, ax = plt.subplots(figsize=(7.8, 2.65), layout="constrained")
    for key, label, color, style in zip(("precision", "recall", "f1"),
                                       ("Точность", "Полнота", "F₁"), COLORS, LINESTYLES, strict=True):
        ax.plot([r["threshold"] for r in rows], [r[key] for r in rows], color=color,
                label=label, linestyle=style, linewidth=1.75)
    t = best["threshold"]
    ax.axvline(t, color="#667771", linewidth=1, linestyle=":")
    ax.scatter([t], [best["f1"]], zorder=4, color=COLORS[2], s=24)
    ax.annotate(f"Порог {t}", (t, best["f1"]), xytext=(7, 8), textcoords="offset points", fontsize=9)
    ax.set(xlim=(0, 100), ylim=(-.02, 1.07), xticks=range(0, 101, 10),
           xlabel="Порог тревоги, баллы", ylabel="Доля")
    ax.grid(alpha=.22)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    return fig


def write_figures(path, png_path, rows, best, chosen):
    with plt.rc_context({"font.family": "Liberation Serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#1a2828", "svg.hashsalt": "raceflow-lw9", "svg.fonttype": "none"}):
        for name, figure in (("memberships", membership_figure(chosen)),
                             ("thresholds", threshold_figure(rows, best))):
            svg = StringIO()
            figure.savefig(svg, format="svg", metadata={"Date": None})
            lines = [line.rstrip() for line in svg.getvalue().splitlines()]
            (path / f"{name}.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")
            if png_path is not None:
                png_path.mkdir(parents=True, exist_ok=True)
                figure.savefig(png_path / f"{name}.png", dpi=230)
            plt.close(figure)
