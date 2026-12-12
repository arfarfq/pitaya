"""Configurable waveform and averaging-spectrum plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DB_REFERENCE_V = 1.0  # Fixed peak-voltage reference shared by all dB plots.


def plot_results(results, captures, run_directory, config, *, snr_n=None):
    """Return enabled figures by name, optionally save PNGs and show them.

    Averaged plots require a selected method, its result, and its plot switch.
    Pass the directory returned by save_data() to keep all run files together.
    Config must already be validated. The _log plots convert amplitudes with
    20*log10(A / 1 V peak), and mean squared amplitudes with
    10*log10(P / (1 V peak)**2), on linear axes. Nonpositive/nonfinite values
    are masked. Linear method D plots retain mean squared amplitude in V².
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
            suffix = " (dB)" if logarithmic else ""
            if logarithmic:
                ylabel = "Level (dB re 1 V peak)"
            axis = axes(name, f"Method {method.upper()}: {title}, N = {len(captures)}{suffix}",
                        "Frequency (kHz)", ylabel)
            if logarithmic:
                positive = np.isfinite(values) & (values > 0)
                masked = np.ma.masked_where(~positive, values)
                reference = DB_REFERENCE_V ** 2 if method == "d" else DB_REFERENCE_V
                multiplier = 10 if method == "d" else 20
                plotted = multiplier * np.ma.log10(masked / reference)
                if not positive.any():
                    axis.text(0.5, 0.5, "No positive finite values to display in dB",
                              ha="center", va="center", transform=axis.transAxes)
            else:
                plotted = values
            axis.plot(capture.frequency_khz, plotted, linewidth=settings["linewidth"])

    if config["averaging"]["snr_sweep"] and settings["snr_plot"] and snr_n:
        counts = sorted(snr_n)
        styles = {
            "time": ("A: time average", "o", "-"),
            "complex_spectra": ("B: complex average", "x", "--"),
            "amplitude_spectra": ("C: amplitude average", "s", "-"),
            "power_spectra": ("D: power average", "^", "--"),
        }
        included = [name for name in config["averaging"]["methods"]
                    if any(name in values for values in snr_n.values())]
        if included:
            axis = axes("snr_plot", "Spectral SNR versus number of averaged captures",
                        "Number of captures", "SNR (dB)")
            for name in included:
                label, marker, linestyle = styles[name]
                values = np.asarray([snr_n[n].get(name, np.nan) for n in counts], dtype=float)
                axis.plot(counts, np.ma.masked_invalid(values), label=label, marker=marker,
                          linestyle=linestyle, linewidth=settings["linewidth"])
            axis.set_xscale("log", base=2)
            axis.set_xticks(counts, labels=[str(n) for n in counts])
            axis.legend()

    if not figures:
        return figures

    if settings["save"]:
        destination = Path(run_directory)
        destination.mkdir(parents=True, exist_ok=True)
        for name, figure in figures.items():
            figure.savefig(destination / f"{name}.png", dpi=150)
        print(f"Saved {len(figures)} plots to {destination}")

    if settings["show"]:
        plt.show()
    else:
        for figure in figures.values():
            plt.close(figure)
    return figures

