"""Static figures for the README, drawn from the benchmark results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from src.ingestion.faults import FAULT_KINDS

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
COLORS = {"raw_z": "#b0b0b0", "z": "#257de0", "forest": "#f47230", "reference": "#00b894",
          "combined": "#8a8a8a", "combined_ref": "#333333"}
ALERT = "#dc3c3d"
SHORT = {"raw_z": "Z-score, raw values", "z": "Z-score, curvature", "forest": "Isolation Forest",
         "reference": "Reference comparison", "combined": "Z-score + forest", "combined_ref": "All three combined"}
UNITS = {"temperature": "Temperature (°C)", "relative_humidity": "Relative humidity (%)"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})


def _save(figure, path: Path):
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def plot_tradeoff(results: dict, path: Path):
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    has_reference = "reference" in results["methods"]
    for method in ("raw_z", "z", "forest") + (("reference",) if has_reference else ()):
        curve = sorted(results["curves"][method], key=lambda p: p["false_alarms_per_week"])
        axis.plot([p["false_alarms_per_week"] for p in curve], [p["recall"] for p in curve],
                  color=COLORS[method], linewidth=2, marker="o", markersize=4, label=SHORT[method])
    for method in ("combined", "combined_ref"):
        if method not in results["methods"]:
            continue
        point = results["methods"][method]["test"]
        axis.scatter(point["false_alarms_per_week"], point["recall"], s=110, color=COLORS[method],
                     edgecolor="white", linewidth=2, zorder=5, label=f"{SHORT[method]} (chosen thresholds)")
        axis.annotate(f"{point['recall']:.0%}", (point["false_alarms_per_week"], point["recall"]),
                      xytext=(9, 3), textcoords="offset points", fontsize=9, color=TEXT)
    axis.set_xlim(0, 4)
    axis.set_ylim(0, 1)
    axis.set_xlabel("False alarms per week")
    axis.set_ylabel("Fault events detected (recall)")
    axis.set_title("Detection rate against false alarms, as each threshold is swept")
    axis.legend(loc="lower right")
    _save(figure, path)


def plot_recall_by_fault(results: dict, path: Path):
    best = "combined_ref" if "combined_ref" in results["methods"] else "combined"
    methods = ["z", "forest"] + (["reference"] if best == "combined_ref" else []) + [best]
    figure, axis = plt.subplots(figsize=(7.6, 4.2))
    width = 0.76 / len(methods) - 0.015
    for i, method in enumerate(methods):
        recalls = [results["methods"][method]["test"]["recall_by_kind"][kind] for kind in FAULT_KINDS]
        positions = np.arange(len(FAULT_KINDS)) + (i - (len(methods) - 1) / 2) * (width + 0.015)
        rate = results["methods"][method]["test"]["false_alarms_per_week"]
        bars = axis.bar(positions, recalls, width, color=COLORS[method],
                        label=f"{SHORT[method]}\n{rate:.2f} false alarms/week")
        if method == best:
            for bar, recall in zip(bars, recalls):
                axis.text(bar.get_x() + bar.get_width() / 2, recall + 0.02, f"{recall:.0%}",
                          ha="center", va="bottom", fontsize=9, color=TEXT)
    axis.set_xticks(np.arange(len(FAULT_KINDS)))
    axis.set_xticklabels([kind.capitalize() for kind in FAULT_KINDS])
    axis.set_ylim(0, 1.12)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    axis.set_ylabel("Fault events detected")
    axis.grid(axis="x", visible=False)
    axis.set_title("Detection rate by fault type (test set)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(methods))
    _save(figure, path)


def plot_example(engine, run: dict, path: Path, hours: int = 24 * 21):
    """A stretch of the test series with the injected faults and what the engine flagged."""
    faulty, events = run["faulty"], run["events"]
    flags = engine.flags_by_channel(engine.score_frame(faulty))

    # Pick the window that shows the most distinct fault kinds.
    best_start, best_kinds = 0, -1
    for start in range(0, len(faulty) - hours, 24):
        kinds = {e.kind for e in events if start + 12 <= e.start and e.end <= start + hours - 12}
        if len(kinds) > best_kinds:
            best_start, best_kinds = start, len(kinds)
    window = slice(best_start, best_start + hours)
    frame = faulty.iloc[window]

    figure, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True)
    for axis, channel in zip(axes, engine.channels):
        flagged = flags[channel].to_numpy()[window]
        axis.plot(frame.index, frame[channel], color=COLORS["z"], linewidth=1.3)
        for event in events:
            if event.end <= best_start or event.start >= best_start + hours:
                continue
            left = faulty.index[event.start] - np.timedelta64(30, "m")
            right = faulty.index[event.end - 1] + np.timedelta64(30, "m")
            if event.channel == channel:
                axis.axvspan(left, right, color=ALERT, alpha=0.13, linewidth=0)
                axis.annotate(event.kind, xy=(left + (right - left) / 2, 1.0), xycoords=("data", "axes fraction"),
                              ha="center", va="bottom", fontsize=9, color=MUTED)
        axis.scatter(frame.index[flagged], frame[channel][flagged], s=26, color=ALERT,
                     edgecolor="white", linewidth=0.8, zorder=5, label="Flagged by the engine")
        axis.set_ylabel(UNITS.get(channel, channel))
    axes[0].set_title("Injected faults (shaded) and the readings the engine flagged", pad=18)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    _save(figure, path)


def plot_spike_sensitivity(results: dict, path: Path):
    sensitivity = results["spike_sensitivity"]
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    shipped = "combined_ref" if "combined_ref" in results["methods"] else "combined"
    for method, style in (("z", "z"), ("forest", "forest"), ("combined", shipped)):
        axis.plot(sensitivity["sizes_deg_c"], sensitivity["recall"][method], color=COLORS[style],
                  linewidth=2, marker="o", markersize=5, label=SHORT[style])
    axis.set_ylim(0, 1.05)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axis.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    axis.set_xlabel("Size of a one-hour temperature spike (°C)")
    axis.set_ylabel("Spikes detected")
    axis.set_title("How small a spike can be caught")
    axis.legend(loc="lower right")
    _save(figure, path)


def make_figures(results: dict, engine, example_run: dict, operating_points: dict, output: Path):
    plot_tradeoff(results, output / "tradeoff.png")
    plot_recall_by_fault(results, output / "recall_by_fault.png")
    shipped = operating_points.get("combined_ref", operating_points["combined"])
    engine.z_score_threshold = shipped["z"]
    engine.forest_threshold = shipped["forest_threshold"]
    engine.reference_threshold = shipped.get("reference")
    plot_example(engine, example_run, output / "example_detections.png")
    plot_spike_sensitivity(results, output / "spike_sensitivity.png")
