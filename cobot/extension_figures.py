"""Measured comparisons for the additional frozen studies."""

import matplotlib.pyplot as plt
import numpy as np

from .figures import COLORS, draw_series, format_axis


def draw_extensions(studies, save):
    if "path_safety" in studies:
        data = studies["path_safety"]
        figure, axes = plt.subplots(3, 2, figsize=(10, 10))
        fields = [("success", "Completion by 15 s (%)", True),
                  ("violation", "Any violation by 15 s (%)", True),
                  ("moving_violation", "Violation while moving by 15 s (%)", True),
                  ("success_25_seconds", "Completion by 25 s (%)", True),
                  ("minimum_distance", "Mean minimum separation (m)", False),
                  ("success_seconds", "Time among 15 s successes (s)", False)]
        for axis, (metric, label, percentage) in zip(axes.flat, fields):
            for i, (mode, name, color) in enumerate([
                ("none", "None", COLORS["bc"]), ("classic", "Classic", COLORS["act"]),
                ("barrier", "Barrier", COLORS["flow"]), ("path", "Along path", COLORS["diffusion"])]):
                draw_series(axis, [{"metrics": data["modes"][mode]}], metric, lambda cell: i,
                            name, color, percentage=percentage)
            axis.set_xticks(range(4), ["None", "Classic", "Barrier", "Along path"], rotation=15)
            format_axis(axis, "Shared workspace", "Filter", label, percentage)
            axis.get_legend().remove()
            if percentage:
                axis.set_ylim(-3, 103)
                axis.set_yticks([0, 20, 40, 60, 80, 100])
        save("path-safety", figure)

    if "noisy_experts" in studies:
        data = studies["noisy_experts"]
        figure, axes = plt.subplots(2, 1, figsize=(8.5, 14))
        names = {"nominal": "Ordinary conditions", "barrier": "Barrier filter", "path": "Along-path filter"}
        axes_names = {"actuator_delay_ms": "Delay (ms)", "state_noise_std_m": "State noise (m)",
                      "friction_multiplier": "Friction multiplier", "mass_multiplier": "Mass multiplier",
                      "size_multiplier": "Size multiplier"}
        for axis, count in zip(axes, [50, 200]):
            rows = [row for row in data["comparisons"] if row["count"] == count]
            labels = []
            for i, row in enumerate(rows):
                key = row["condition"]
                if key in names:
                    labels.append(names[key])
                else:
                    field, number = key.rsplit("-", 1)
                    labels.append(axes_names[field] + ": " + number)
                value = row["paired_difference"]["success"]
                mean, low, high = [value[k] * 100 for k in ["mean", "low", "high"]]
                axis.errorbar(mean, i, xerr=[[max(0, mean-low)], [max(0, high-mean)]],
                              color=COLORS["flow"], fmt="o", capsize=3, markersize=4)
            axis.set_yticks(range(len(rows)), labels, fontsize=10)
            axis.invert_yaxis()
            axis.axvline(0, color="#52646e", linewidth=1)
            format_axis(axis, f"{count} trajectories", "Completion change: noisy-trained minus original Flow\n(percentage points)", "")
            axis.set_xlim(-100, 100)
        save("noisy-experts", figure)

    if "camera_recipe" in studies:
        data = studies["camera_recipe"]
        figure, axis = plt.subplots(figsize=(7, 4))
        for source, name, style in [("original", "Flow / trainable MobileNet", "--"),
                                     ("reference", "Flow / spatial ResNet-18", "-")]:
            rows = [{"shift": row["camera_shift_m"], "metrics": row[source]} for row in data["comparisons"]]
            line_index = len(axis.lines)
            draw_series(axis, rows, "success", lambda row: row["shift"], name,
                        COLORS["flow"], style, percentage=True)
            line = axis.lines[line_index]
            line.set_marker("o" if source == "original" else "s")
            line.set_markerfacecolor("white" if source == "original" else COLORS["flow"])
            line.set_markeredgewidth(1.2)
        format_axis(axis, "Camera policies / 200 trajectories", "Camera shift (m)", "Completion (%)", True)
        # Padding keeps zero-valued markers above the bottom axis.
        axis.set_ylim(-3, 100)
        axis.set_yticks([0, 20, 40, 60, 80, 100])
        axis.set_xticks([row["camera_shift_m"] for row in data["comparisons"]])
        save("camera-recipe", figure)

    if "integer_arithmetic" in studies:
        data = studies["integer_arithmetic"]
        figure, axes = plt.subplots(1, len(data["comparisons"]), figsize=(9, 4), squeeze=False)
        for axis, row in zip(axes.flat, data["comparisons"]):
            choice = row["selection"]
            color = COLORS[choice["family"]]
            for i, source in enumerate(["float", "integer"]):
                value = row[source]["success"]
                mean, low, high = [value[k] * 100 for k in ["mean", "low", "high"]]
                axis.bar(i, mean, color="white" if source == "float" else color,
                         edgecolor=color, linewidth=1.5, width=.5, hatch="//" if source == "float" else None)
                axis.errorbar(i, mean, yerr=np.array([[max(0,mean-low)], [max(0,high-mean)]]),
                              color="#20323e", fmt="none", capsize=4)
            axis.set_xticks([0, 1], ["Float", f"{choice['bits']}-bit" + (", refined" if choice["refined"] else " weights")])
            title = f"{'Flow' if choice['family'] == 'flow' else 'ACT'} / {choice['task'].capitalize()}"
            format_axis(axis, title, "Within validation margin" if choice["within_margin"] else "Outside validation margin; float retained", "Completion (%)", True)
        save("integer-arithmetic", figure)
