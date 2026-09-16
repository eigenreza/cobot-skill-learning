"""Scientific figures reconstructed from compact, checked episode summaries."""

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .reporting import read_json, write_json

COLORS = {"bc": "#0072b2", "act": "#a15300", "diffusion": "#8e4d85", "flow": "#008267",
          "student": "#735bc1", "wait": "#0072b2", "switch": "#a15300", "ensemble": "#8e4d85", "rtc": "#008267"}
NAMES = {"bc": "Baseline", "act": "ACT", "diffusion": "Diffusion", "flow": "Flow", "student": "One-step"}
MARKERS = {"Baseline": "s", "ACT": "^", "Diffusion": "D", "Flow": "o", "One-step": "P",
           "Wait": "s", "Switch": "^", "Ensemble": "D", "RTC": "o",
           "Euler": "o", "Heun": "^", "Multistep": "s", "None": "s", "Classic": "^", "Barrier": "o",
           "Residual practice": "o", "Helper corrections": "^"}


def draw_series(axis, cells, metric, x_value, label, color, style="-", percentage=False):
    points = sorted([(x_value(cell), cell["metrics"][metric]) for cell in cells
                     if metric in cell["metrics"] and cell["metrics"][metric]["status"] == "measured"], key=lambda item: item[0])
    if not points:
        return
    factor = 100 if percentage else 1
    x = [point[0] for point in points]
    y, low, high = [[factor*point[1][key] for point in points] for key in ["mean", "low", "high"]]
    axis.plot(x, y, style, label=label, color=color, marker=MARKERS.get(label.split(" (")[0], "o"),
              markersize=4, linewidth=1.6)
    axis.fill_between(x, low, high, color=color, alpha=.12)
    axis.errorbar(x, y, yerr=[np.subtract(y, low), np.subtract(high, y)], fmt="none", color=color, linewidth=.8)


def format_axis(axis, title, x_label, y_label, percentage=False):
    axis.set(title=title, xlabel=x_label, ylabel=y_label)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#dce5e9", linewidth=.6)
    axis.set_axisbelow(True)
    if percentage:
        axis.set_ylim(0, 100)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(frameon=False, fontsize=8)


def generate_figures(root="results"):
    root = Path(root)
    summary = read_json(root/"summary.json")
    cells = [cell for cell in summary["cells"] if cell["status"] == "complete"]
    output = root/"figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "figure.dpi": 120, "savefig.dpi": 220})
    manifest = {}
    def save(name, figure):
        figure.suptitle("Shading and error bars: 95% bootstrap intervals", fontsize=9, y=1.02)
        figure.tight_layout()
        path = output/(name+".png")
        figure.savefig(path, bbox_inches="tight", metadata={"Software": None})
        plt.close(figure)
        manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, task in zip(axes, ["push", "insert"]):
        selected = [cell for cell in cells if cell["study"] == "main" and cell["task"] == task and cell["input"] == "state"]
        for family in ["bc", "act", "diffusion", "flow"]:
            draw_series(axis, [cell for cell in selected if cell["family"] == family], "success",
                        lambda cell: cell["count"], NAMES[family], COLORS[family], percentage=True)
        axis.set_xscale("log")
        axis.set_xticks([10,25,50,100,200], ["10","25","50","100","200"])
        format_axis(axis, task.capitalize(), "Expert trajectories", "Success (%)", True)
    save("learning", figure)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, task in enumerate(["push", "insert"]):
        for column, study in enumerate(["practice", "help"]):
            selected = [cell for cell in cells if cell["study"] == study and cell["task"] == task]
            def x_value(cell):
                count = cell["condition"]["practice_episodes"]
                if study == "practice":
                    return count
                return cell["helper_cost"]["mean"]
            draw_series(axes[row,column], selected, "success", x_value, "Residual practice" if study=="practice" else "Helper corrections",
                        COLORS["flow"] if study=="practice" else COLORS["act"], percentage=True)
            if study == "practice" and task == "push" and "noise_practice" in summary.get("extensions", {}):
                curve = summary["extensions"]["noise_practice"]["curve"]
                draw_series(axes[row,column], curve, "success", lambda cell: cell["budget"],
                            "Noise-space practice", COLORS["flow"], "--", percentage=True)
            if study == "help":
                for cell in selected:
                    cost, value = cell["helper_cost"], cell["metrics"]["success"]
                    axes[row,column].errorbar(cost["mean"], 100*value["mean"],
                        xerr=[[cost["mean"]-cost["low"]], [cost["high"]-cost["mean"]]],
                        fmt="none", color=COLORS["act"], linewidth=.8, capsize=2)
            format_axis(axes[row,column], task.capitalize(), "Practice budget (episodes)" if study=="practice" else "Mean cumulative helper interventions spent", "Success (%)", True)
    save("practice", figure)
    for metric, title, percentage in [("success","Success (%)",True),("jerk","Mean squared jerk (m²/s⁶)",False)]:
        figure, axes = plt.subplots(2, 2, figsize=(11, 7))
        for row, task in enumerate(["push", "insert"]):
            for column, family in enumerate(["flow", "diffusion"]):
                selected = [cell for cell in cells if cell["study"]=="solver" and cell["task"]==task and cell["family"]==family]
                for solver, style in [("euler","-"),("heun","--"),("multistep",":")]:
                    draw_series(axes[row,column], [cell for cell in selected if cell["condition"]["solver"]==solver], metric,
                                lambda cell: cell["condition"]["steps"], solver.capitalize(), COLORS[family], style, percentage)
                if family == "flow":
                    students = [cell for cell in cells if cell["study"]=="student" and cell["task"]==task]
                    if students:
                        draw_series(axes[row,column], students, metric, lambda cell:1,
                                    f"One-step (teacher: {students[0]['count']} trajectories)", COLORS["student"], "", percentage)
                axes[row,column].set_xscale("log",base=2)
                axes[row,column].set_xticks([1,2,4,8,16],["1","2","4","8","16"])
                counts = ", ".join(str(count) for count in sorted({cell["count"] for cell in selected}))
                panel_title = task.capitalize()+" / "+NAMES[family]+(f" ({counts} trajectories)" if counts else "")
                format_axis(axes[row,column], panel_title, "Integration steps", title, percentage)
        save("solver-"+metric, figure)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for row, task in enumerate(["push", "insert"]):
        for column, metric in enumerate(["success", "jerk"]):
            selected = [cell for cell in cells if cell["study"]=="delay" and cell["task"]==task]
            for scheme in ["wait","switch","ensemble","rtc"]:
                draw_series(axes[row,column], [cell for cell in selected if cell["condition"]["scheme"]==scheme], metric,
                            lambda cell: cell["condition"]["delay_ms"], scheme.upper() if scheme=="rtc" else scheme.capitalize(), COLORS[scheme], percentage=metric=="success")
            configurations = [item for item in summary.get("delay_tolerance", []) if item["task"] == task]
            title = task.capitalize()
            if configurations:
                title += f" / {configurations[0]['horizon']} actions, {configurations[0]['execute']} executed"
            format_axis(axes[row,column], title, "Injected delay (ms)", "Success (%)" if metric=="success" else "Mean squared jerk (m²/s⁶)",metric=="success")
    save("delay", figure)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, metric, label in zip(axes.flat,["success","violation","minimum_distance","success_seconds"],["Task completion (%)","Episodes with violation (%)","Mean minimum separation (m)","Time to success (s)"]):
        selected = [cell for cell in cells if cell["study"]=="safety"]
        for index, mode in enumerate(["none","classic","barrier"]):
            draw_series(axis, [cell for cell in selected if cell["condition"]["mode"]==mode],metric,lambda cell:index,mode.capitalize(),[COLORS["bc"],COLORS["act"],COLORS["flow"]][index],percentage=metric in ["success", "violation"])
        axis.set_xticks([0,1,2],["None","Classic","Barrier"])
        format_axis(axis,"Shared workspace","Filter",label,metric in ["success", "violation"])
    save("safety", figure)
    from .extension_figures import draw_extensions
    draw_extensions(summary.get("extensions", {}), save)
    write_json(output/"manifest.json", {"summary_sha256": hashlib.sha256((root/"summary.json").read_bytes()).hexdigest(),
                                      "coverage": summary["coverage"], "files": manifest})
    return manifest


def check_figures(root="results"):
    root = Path(root)
    manifest = read_json(root/"figures/manifest.json")
    if manifest["summary_sha256"] != hashlib.sha256((root/"summary.json").read_bytes()).hexdigest():
        raise ValueError("Figures do not match the current result summary.")
    for name, digest in manifest["files"].items():
        if hashlib.sha256((root/"figures"/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Figure content differs from its recorded hash.")
    return manifest
