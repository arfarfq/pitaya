"""Plot cumulative A-D spectral SNR using saved captures from I/O.read."""

from copy import deepcopy
from collections.abc import Mapping
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import _run, analyze_captures, saved_capture_paths
from src.config import DEFAULTS, validate_config


N_VALUES = (1, 4, 16, 64, 128)


def run_snr_sweep(config=DEFAULTS):
    """Read 128 captures once, save the SNR table/figure, and return the table.

    This command always reads files, regardless of config.mode. It never
    generates or acquires new captures. N uses cumulative prefixes in numeric
    filename order. FFT and SNR settings are unchanged across comparisons.
    """
    config = deepcopy(config)
    if isinstance(config, Mapping):
        config["mode"] = "read"
        if isinstance(config.get("averaging"), Mapping):
            config["averaging"]["N"] = N_VALUES[-1]
    validate_config(config)
    directory = Path(config["I/O"]["read"])
    paths = saved_capture_paths(directory)
    if len(paths) < N_VALUES[-1]:
        raise ValueError(
            f"SNR sweep requires {N_VALUES[-1]} captures in {directory}; found {len(paths)}"
        )
    paths = paths[:N_VALUES[-1]]
    show = config["plot"]["enabled"]
    config["plot"]["enabled"] = False

    full_results = _run(config)
    captures = full_results["captures"]
    rows = []
    timing_rows = []
    for n in N_VALUES:
        results = full_results if n == N_VALUES[-1] else analyze_captures(
            {i: captures[i] for i in range(n)}, config,
            dft_times_s=full_results["capture_dft_times_s"]
        )
        row = {"N": n, **{f"snr_{method}_db": results["snr_db"][method] for method in "ABCD"}}
        row["complex_error_v"] = results["complex_error"]
        for method in "ABCD":
            timing = results["timing_s"][method]
            timing_rows.append({"N": n, "method": method, **timing})
            for field in ("dft_s", "averaging_s", "total_s"):
                row[f"{method}_{field}"] = timing[field]
        rows.append(row)

    table = pd.DataFrame(rows)
    snr_columns = [f"snr_{method}_db" for method in "ABCD"]
    if not np.isfinite(table[snr_columns].to_numpy()).all():
        raise ValueError("SNR sweep contains non-finite SNR; check signal/noise bands and capture data")
    table["expected_coherent_snr_db"] = table["snr_A_db"].iloc[0] + 10 * np.log10(table["N"])
    for method in "ABCD":
        table[f"improvement_{method}_db"] = table[f"snr_{method}_db"] - table[f"snr_{method}_db"].iloc[0]

    destination = Path(config["I/O"]["write_directory"]) / "snr_sweep"
    destination.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination / "snr_vs_n.csv", index=False)
    timing_table = pd.DataFrame(timing_rows)
    timing_table.to_csv(destination / "timing_vs_n.csv", index=False)
    metadata = {
        "subset_strategy": "cumulative prefixes in numeric filename order",
        "n_values": N_VALUES,
        "capture_files": [str(path.resolve()) for path in paths],
        "noise_statistic": "RMS spectral amplitude in configured noise band",
        "method_D": "RMS amplitude = sqrt(mean squared amplitude)",
        "effective_analysis_config": config,
        "timing": {
            "clock": "time.perf_counter; single measurements, seconds",
            "dft": "Mean removal, window, FFT, normalization and cutoff",
            "averaging": "Stacking, averaging, magnitude/power/RMS calculations",
            "A": "Time average plus one DFT of the averaged waveform",
            "B_C_D": "Sum of the selected captures' DFT times plus method averaging time",
            "shared_work": "Individual DFTs measured once and charged in full to each of B-D",
            "excluded": "I/O, acquisition, SNR, validation, printing and plotting",
            "note": "Cumulative DFT times reuse measured per-capture times; timings depend on warm-up and system load",
        },
    }
    (destination / "snr_vs_n_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    styles = {"A": ("o", "-"), "B": ("x", "--"), "C": ("s", "-"), "D": ("^", "-")}
    for method, (marker, linestyle) in styles.items():
        axes[0].plot(table["N"], table[f"snr_{method}_db"], marker=marker,
                     linestyle=linestyle, label=method)
        axes[1].plot(table["N"], table[f"improvement_{method}_db"], marker=marker,
                     linestyle=linestyle, label=method)
    axes[0].plot(table["N"], table["expected_coherent_snr_db"], "k:",
                 label="Expected coherent trend")
    axes[1].plot(table["N"], 10 * np.log10(table["N"]), "k:",
                 label="10 log10(N)")
    axes[0].set(title="Spectral SNR", ylabel="SNR (dB)")
    axes[1].set(title="Improvement relative to N = 1", ylabel="SNR improvement (dB)")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(N_VALUES, labels=[str(n) for n in N_VALUES])
        ax.set_xlabel("Number of averaged captures, N")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"Cumulative averaging of saved captures: {directory}")
    fig.savefig(destination / "snr_vs_n.png", dpi=180)
    fig.savefig(destination / "snr_vs_n.svg")
    timing_fig, timing_axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    for method, ax in zip("ABCD", timing_axes.flat):
        values = timing_table[timing_table["method"] == method]
        positions = np.arange(len(N_VALUES))
        dft_ms = values["dft_s"].to_numpy() * 1000
        averaging_ms = values["averaging_s"].to_numpy() * 1000
        ax.bar(positions, dft_ms, label="DFT processing")
        ax.bar(positions, averaging_ms, bottom=dft_ms, label="Averaging")
        ax.set_xticks(positions, labels=[str(n) for n in N_VALUES])
        ax.set(title=f"Method {method}", xlabel="Number of captures, N", ylabel="Time (ms)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    timing_fig.suptitle("DFT processing + averaging time per method")
    timing_fig.savefig(destination / "timing_vs_n.png", dpi=180)
    timing_fig.savefig(destination / "timing_vs_n.svg")
    if show:
        plt.show()
    plt.close(fig)
    plt.close(timing_fig)
    print(table.to_string(index=False))
    print(f"Saved SNR sweep to {destination}")
    return table


if __name__ == "__main__":
    run_snr_sweep()
