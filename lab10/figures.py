"""Draw the Welch trajectories and the factorial contrasts for Lab 10."""

import csv
from io import StringIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab10.common import read_json


TEAL = "#176b60"
OCHRE = "#9b4a20"
BLUE = "#395398"


def welch(outdir):
    info = read_json(outdir / "warmup.json")
    with (outdir / "welch.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    time = [float(row["minute"]) for row in rows]
    plateau, tol = info["plateau_sec"], info["tolerance_sec"]
    fig, ax = plt.subplots(figsize=(7.8, 3.05), layout="constrained")
    ax.axhspan(plateau - tol, plateau + tol, color=TEAL, alpha=.10, linewidth=0)
    ax.axhline(plateau, color=TEAL, alpha=.3, linewidth=.8)
    for name, label, color, style, width in (
        ("mean_sec", "По бинам", "#8f9c98", "-", .8), ("w2_sec", "w = 2", BLUE, "--", 1.15),
        ("w4_sec", "w = 4", TEAL, "-", 1.9), ("w8_sec", "w = 8", OCHRE, "-.", 1.2),
    ):
        ax.plot(time, [float(r[name]) if r[name] else np.nan for r in rows], label=label, color=color,
                linestyle=style, linewidth=width)
    cutoff = info["selected_min"]
    ax.axvline(cutoff, color="#324442", linestyle=":", linewidth=1.2)
    ax.annotate(f"{cutoff} мин", (cutoff, .84), xycoords=("data", "axes fraction"), xytext=(6, 0), textcoords="offset points")
    ax.set(xlim=(0, 60), ylim=(0, None), xlabel="Минуты с пустого старта",
           ylabel="Среднее ожидание в Sahil, с")
    ax.grid(alpha=.20)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=4, frameon=False, columnspacing=1.6)
    return fig


def factorial(outdir):
    data = read_json(outdir / "factorial.json")
    effects = data["effects"]
    fig, (ax, interaction) = plt.subplots(1, 2, figsize=(7.8, 3.0), layout="constrained")
    ax.axvspan(-data["practical_min"], data["practical_min"], color=TEAL, alpha=.12)
    ax.axvline(0, linewidth=.85, color="#697a74")
    for y, row in enumerate(effects):
        ax.errorbar(row["mean"], y, xerr=row["half"], marker="o", markersize=4.0,
                    color=TEAL if row["practical"] else "#667773", linewidth=1.25, capsize=2.7)
    ax.set(yticks=range(len(effects)), yticklabels=[r["term"] for r in effects], xlabel="Эффект, мин")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.20)
    levels = data["interaction_ac"]
    for column, color, label, style in (("nearest", BLUE, "Ближайший вход", "--"),
                                         ("signs", OCHRE, "Фиксированные указатели", "-")):
        interaction.errorbar([r["sahil"] for r in levels], [r[column]["mean"] for r in levels],
                             yerr=[r[column]["half"] for r in levels], fmt="o", linestyle=style, color=color,
                             label=label, linewidth=1.5, markersize=4.5, capsize=3)
    interaction.set(xlim=(2.8, 4.2), xticks=(3, 4), xlabel="Активные каналы в Sahil", ylabel="p95 ожидания, мин")
    interaction.grid(alpha=.20)
    interaction.legend(loc="upper right", frameon=False, fontsize=9)
    return fig


def write(outdir, png_dir=None):
    with plt.rc_context({"font.family": "Liberation Serif", "font.size": 10.5, "text.color": "#182b29",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.hashsalt": "raceflow-lw10", "svg.fonttype": "none"}):
        for name, create in (("welch", welch), ("factor_effects", factorial)):
            fig = create(outdir)
            output = StringIO()
            fig.savefig(output, format="svg", metadata={"Date": None})
            clean = "\n".join(line.rstrip() for line in output.getvalue().splitlines())
            (outdir / f"{name}.svg").write_text(clean + "\n", encoding="utf-8")
            if png_dir is not None:
                png_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(png_dir / f"{name}.png", dpi=235)
            plt.close(fig)
