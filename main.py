"""Run Dummy, Saved_Data_Mode or Experimental through the same analysis."""

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIG_PATH, DEFAULTS
from src.data_processor import Capture, DataProcessor
from src.transient import RecordTransient


def positive_count(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_captures(config):
    """Obtain raw records; one generator instance provides fresh noise each run."""
    mode = config["mode"]
    count = config["averaging"]["N"]
    counts = config["averaging"]["counts"]
    if not counts:
        raise ValueError("averaging.counts must not be empty")
    for value in counts:
        positive_count(value, "averaging.counts")
    if count is not None:
        positive_count(count, "averaging.N")
    captures = {}
    source_times = []
    sources = []
    reference = None
    if mode == "Saved_Data_Mode":
        directory = CONFIG_PATH.parent / Path(config["saved_data"]["directory"])
        paths = sorted(directory.glob(config["saved_data"]["pattern"]))
        if not paths:
            raise ValueError(f"No capture files found in {directory}")
        if count is not None and count > len(paths):
            raise ValueError("averaging.N exceeds the number of saved captures")
        paths = paths if count is None else paths[:count]
        for i, path in enumerate(paths):
            started = perf_counter()
            df = pd.read_csv(path)
            captures[i] = Capture(df["time_s"].to_numpy(), df["voltage_v"].to_numpy())
            source_times.append(perf_counter() - started)
            sources.append(str(path))
    else:
        count = count if count is not None else max(counts)
        recorder = RecordTransient(config)
        rng_state_before = deepcopy(recorder.rng.bit_generator.state)
        for i in range(count):
            started = perf_counter()
            time_s, voltage_v = recorder.run()
            source_times.append(perf_counter() - started)
            captures[i] = Capture(time_s, voltage_v)
            if i == 0:
                clean_time, clean = (recorder.generate_sine() if config["waveform"]["type"] == "sine"
                                     else recorder.generate_triangle())
                amplitude = config["waveform"]["amplitude_v"]
                reference = {
                    "time_s": clean_time,
                    "noiseless_v": amplitude * clean / recorder.normalization_factor,
                    "generated_v": amplitude * recorder.generated_samples.copy(),
                    "normalization_factor": recorder.normalization_factor,
                    "noise_sigma_normalized": recorder.noise_sigma,
                    "rng_state_before": rng_state_before,
                }
        sources = [f"{mode} repetition {i + 1}" for i in range(count)]
    return captures, source_times, sources, reference


def average_captures(captures, config):
    """Calculate A–D using the same normalized single-record FFTs."""
    started = perf_counter()
    processor = DataProcessor(captures[0], config)
    average = Capture(captures[0].time_s, processor.average_time_domain(captures))
    average_processor = DataProcessor(average, config)
    average_processor.dft()
    spectrum_b, amplitude_b = processor.average_complex_spectra(captures)
    amplitude_c = processor.average_amplitude_spectra(captures)
    power_d, rms_d = processor.average_power_spectra(captures)
    np.testing.assert_allclose(average.spectrum, spectrum_b, rtol=1e-10, atol=1e-12)
    result = {
        "captures": captures, "average_capture": average,
        "spectrum_complex": spectrum_b, "amplitude_complex_v": amplitude_b,
        "mean_amplitude_v": amplitude_c, "power_mean_v2": power_d,
        "amplitude_rms_v": rms_d,
        "complex_error": float(np.max(np.abs(average.spectrum - spectrum_b))),
    }
    methods = {"A": np.abs(average.spectrum), "B": amplitude_b,
               "C": amplitude_c, "D": rms_d}
    result["measurements"] = {
        method: average_processor.measure_spectrum(amplitude)
        for method, amplitude in methods.items()
    }
    result["averaging_analysis_time_s"] = perf_counter() - started
    return result


def run_condition(config):
    """Process a cumulative count sweep for one noise condition."""
    started = perf_counter()
    captures, source_times, sources, reference = load_captures(config)
    fft_times = []
    for capture in captures.values():
        tick = perf_counter()
        DataProcessor(capture, config).dft()
        fft_times.append(perf_counter() - tick)
    available = len(captures)
    requested = sorted(set(config["averaging"]["counts"]))
    counts = sorted(set([n for n in requested if n <= available] + [available]))
    skipped = [n for n in requested if n > available]
    batches = []
    rows = []
    for count in counts:
        batch = average_captures({i: captures[i] for i in range(count)}, config)
        batch["N"] = count
        batch["source_time_s"] = float(sum(source_times[:count]))
        batch["acquisition_time_s"] = batch["source_time_s"] if config["mode"] == "Experimental" else None
        batch["processing_time_s"] = float(sum(fft_times[:count]) + batch["averaging_analysis_time_s"])
        for method, measurement in batch["measurements"].items():
            fundamental = measurement["fundamental"]
            rows.append({"N": count, "method": method,
                         "frequency_khz": fundamental["frequency_khz"],
                         "amplitude_v": fundamental["amplitude_v"],
                         "fwhm_khz": fundamental["fwhm_khz"],
                         "noise_floor_v": measurement["noise_floor_v"],
                         "noise_std_v": measurement["noise_std_v"],
                         "snr_db": fundamental["snr_db"],
                         "source_time_s": batch["source_time_s"],
                         "acquisition_time_s": batch["acquisition_time_s"],
                         "processing_time_s": batch["processing_time_s"]})
        batches.append(batch)
    # Report observed changes beside the theoretical independent-noise trend.
    summary = pd.DataFrame(rows)
    for column in ("frequency_khz", "amplitude_v", "fwhm_khz", "snr_db", "acquisition_time_s"):
        summary[column] = pd.to_numeric(summary[column])
    for method in ("A", "B", "C", "D"):
        select = summary["method"] == method
        first = summary.loc[select].iloc[0]
        summary.loc[select, "expected_coherent_gain_db"] = 10 * np.log10(summary.loc[select, "N"] / first.N)
        summary.loc[select, "expected_coherent_noise_v"] = first.noise_floor_v * np.sqrt(first.N / summary.loc[select, "N"])
        summary.loc[select, "measured_snr_gain_db"] = pd.to_numeric(summary.loc[select, "snr_db"]) - (first.snr_db if first.snr_db is not None else np.nan)
    # The final batch keeps the earlier main() result keys for convenient use.
    result = dict(batches[-1])
    result.update(mode=config["mode"], config=deepcopy(config), batches=batches,
                  summary=summary, requested_counts=requested,
                  skipped_counts=skipped, sources=sources, reference=reference,
                  source_times_s=np.asarray(source_times), fft_times_s=np.asarray(fft_times),
                  total_time_s=perf_counter() - started)
    print(f"{config['mode']}: {available} captures; analyzed counts {counts}.")
    print(f"A/B maximum complex difference: {result['complex_error']:.3g}")
    if skipped:
        print(f"Counts requiring more captures: {skipped}")
    return result

def plot_results(results, show=True):
    """Show the same time/spectrum comparison as average.ipynb."""
    first = next(iter(results["captures"].values()))
    average = results["average_capture"]
    frequency = average.frequency_khz
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))

    axes[0, 0].plot(first.time_s, first.voltage_v, alpha=0.5, label="Single capture")
    axes[0, 0].plot(average.time_s, average.voltage_v, label="Average")
    axes[0, 0].set(title="Time-domain signals", xlabel="Time (s)", ylabel="Voltage (V)")
    axes[0, 0].legend()

    axes[0, 1].plot(frequency, np.abs(first.spectrum))
    axes[0, 1].set(title="Single-capture spectrum", ylabel="Amplitude (V)")

    axes[1, 0].plot(frequency, np.abs(average.spectrum), label="A: FFT of time average")
    axes[1, 0].plot(frequency, results["amplitude_complex_v"], "--", label="B: Complex FFT average")
    axes[1, 0].set(title="Coherent averaging: A and B", ylabel="Amplitude (V)")
    axes[1, 0].legend()

    axes[1, 1].plot(frequency, results["mean_amplitude_v"])
    axes[1, 1].set(title="C: Amplitude-spectrum average", ylabel="Amplitude (V)")

    axes[2, 0].plot(frequency, results["power_mean_v2"])
    axes[2, 0].set(title="D: Power-spectrum average", ylabel="Squared amplitude (V²)")

    axes[2, 1].plot(frequency, results["amplitude_rms_v"])
    axes[2, 1].set(title="D: RMS spectral amplitude", ylabel="Amplitude (V)")

    for ax in [axes[0, 1], axes[1, 0], axes[1, 1], axes[2, 0], axes[2, 1]]:
        ax.set_xlabel("Frequency (kHz)")
        ax.set_xlim(0, frequency[-1])
    for ax in axes.flat:
        ax.grid(alpha=0.3)

    fig.suptitle(f"Four averaging methods: N = {len(results['captures'])}")
    fig.tight_layout()
    if show:
        plt.show()
    return fig



def plot_study(results):
    """SNR and noise trends; the theoretical curve is a comparison, not a fit."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    summary = results["summary"]
    for method in ("A", "B", "C", "D"):
        table = summary[summary["method"] == method]
        axes[0].plot(table.N, table.snr_db, "o-", label=method)
        axes[1].plot(table.N, table.noise_floor_v, "o-", label=method)
    coherent = summary[summary["method"] == "A"]
    first = coherent.iloc[0]
    n = coherent.N.to_numpy()
    if pd.notna(first.snr_db):
        axes[0].plot(n, first.snr_db + 10 * np.log10(n / first.N), "k--", label="Expected coherent trend")
    axes[1].plot(n, first.noise_floor_v * np.sqrt(first.N / n), "k--", label="Expected 1/√N")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of captures N")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Measured spectral SNR (dB)")
    axes[1].set_ylabel("RMS spectral noise (V)")
    axes[1].set_yscale("log")
    fig.suptitle("Cumulative averaging study")
    return fig


def plot_reference(reference):
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.plot(reference["time_s"], reference["generated_v"], alpha=0.6, label="Generated waveform")
    ax.plot(reference["time_s"], reference["noiseless_v"], label="Noiseless reference at the same scaling")
    ax.set(xlabel="Time (s)", ylabel="Voltage (V)", title="Generator references")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def main(config=None):
    """Choose one source mode, optionally sweep noise conditions, analyze and save."""
    config = deepcopy(DEFAULTS if config is None else config)
    if config["mode"] not in ("Dummy", "Saved_Data_Mode", "Experimental"):
        raise ValueError("mode must be Dummy, Saved_Data_Mode or Experimental")
    study = config["study"]
    if study["enabled"] and config["mode"] == "Saved_Data_Mode":
        raise ValueError("A saved-data noise sweep requires separately labeled datasets; disable study.enabled")
    conditions = study["snr_db"] if study["enabled"] else ["configured"]
    if not conditions:
        raise ValueError("study.snr_db must not be empty")
    runs = []
    for condition in conditions:
        run_config = deepcopy(config)
        if condition != "configured":
            run_config["noise"]["enabled"] = condition is not None
            if condition is not None:
                if isinstance(condition, bool) or not isinstance(condition, (float, int)) or not np.isfinite(condition):
                    raise ValueError("study.snr_db entries must be finite dB values or null")
                run_config["noise"]["snr_db"] = condition
        result = run_condition(run_config)
        figures = {}
        if run_config["plot"]["enabled"] or run_config["output"]["save_data"]:
            figures["averaging"] = plot_results(result, show=False)
            figures["snr_study"] = plot_study(result)
            if result["reference"] is not None:
                figures["generated_reference"] = plot_reference(result["reference"])
        if run_config["output"]["save_data"]:
            from src.results import save_results
            result["result_directory"] = save_results(result, figures)
            print(f"Saved results to {result['result_directory']}")
        if run_config["plot"]["enabled"]:
            plt.show()
        for figure in figures.values():
            plt.close(figure)
        runs.append(result)
    result = dict(runs[-1])
    result["runs"] = runs
    return result


if __name__ == "__main__":
    main()
