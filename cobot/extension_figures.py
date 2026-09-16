"""Measured comparisons for the additional frozen studies."""

import matplotlib.pyplot as plt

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
