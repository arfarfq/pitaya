"""Configurable waveform and averaging-spectrum plots."""

from itertools import count
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_results(results, captures, write_directory, config):
    """Return enabled figures by name, optionally save PNGs and show them.

    Averaged plots require a selected method, its result, and its plot switch.
    Config must already be validated. Log plots use logarithmic y-axes and
    mask nonpositive values. Method D plots mean squared amplitude in V².
    """
    settings = config["plot"]
    if not settings["enabled"]:
        return {}
    available_methods = set(config["averaging"]["methods"]).intersection(results)
    figures = {}

    def axes(name, title, xlabel, ylabel):
        figure, axis = plt.subplots(figsize=tuple(settings["figsize"]), layout="constrained")
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(True, alpha=settings["grid_alpha"])
        figures[name] = figure
        return axis

    if settings["single_signal"]:
        key, capture = next(iter(captures.items()))
        axis = axes("single_signal", f"Single capture: {key}", "Time (ms)", "Voltage (V)")
        axis.plot(capture.time_s * 1000, capture.voltage_v, linewidth=settings["linewidth"])

    if "time" in available_methods and settings["average_signal"]:
        average = results["time"]
        axis = axes("average_signal", f"Time-domain average: N = {len(captures)}",
                    "Time (ms)", "Voltage (V)")
        axis.plot(average.time_s * 1000, average.voltage_v, linewidth=settings["linewidth"])

    if "time" in available_methods and settings["single_vs_average"]:
        capture = next(iter(captures.values()))
        average = results["time"]
        axis = axes("single_vs_average", f"Single capture and time-domain average: N = {len(captures)}",
                    "Time (ms)", "Voltage (V)")
        axis.plot(capture.time_s * 1000, capture.voltage_v,
                  linewidth=settings["linewidth"], alpha=0.6, label="Single capture")
        axis.plot(average.time_s * 1000, average.voltage_v,
                  linewidth=settings["linewidth"], label="Time average")
        axis.legend()

    methods = (
        ("a", "time", "FFT of time-domain average"),
        ("b", "complex_spectra", "Complex-spectrum average"),
        ("c", "amplitude_spectra", "Amplitude-spectrum average"),
        ("d", "power_spectra", "Mean squared amplitude"),
    )
    for method, result_name, title in methods:
        if result_name not in available_methods:
            continue
        for logarithmic in (False, True):
            name = f"method_{method}" + ("_log" if logarithmic else "")
            if not settings[name]:
                continue
            capture = results[result_name]
            values = np.asarray(capture.power_v2) if method == "d" else np.abs(capture.spectrum)
            ylabel = "Squared amplitude (V²)" if method == "d" else "Amplitude (V)"
            suffix = " (log scale)" if logarithmic else ""
            axis = axes(name, f"Method {method.upper()}: {title}, N = {len(captures)}{suffix}",
                        "Frequency (kHz)", ylabel)
            if logarithmic:
                axis.set_yscale("log", nonpositive="mask")
                positive = values > 0
                plotted = np.ma.masked_where(~positive, values)
                if not positive.any():
                    axis.text(0.5, 0.5, "No positive values to display on a log scale",
                              ha="center", va="center", transform=axis.transAxes)
            else:
                plotted = values
            axis.plot(capture.frequency_khz, plotted, linewidth=settings["linewidth"])

    if not figures:
        return figures

    if settings["save"]:
        for index in count(1):
            destination = Path(write_directory) / f"plots_{index}"
            try:
                destination.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                continue
            break
        for name, figure in figures.items():
            figure.savefig(destination / f"{name}.png", dpi=150)
        print(f"Saved {len(figures)} plots to {destination}")

    if settings["show"]:
        plt.show()
    else:
        for figure in figures.values():
            plt.close(figure)
    return figures

