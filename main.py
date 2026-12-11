"""Compare four averaging methods using recorded or saved captures."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIG_PATH, DEFAULTS, validate_mode
from pathlib import Path

from src.data_processor import Capture, DataProcessor
from src.transient import RecordTransient
import time
from functools import wraps

def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            print(f"{func.__name__} took {elapsed:.4f} seconds")

    return wrapper

def plot_results(results):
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
    plt.show()
    return fig

@timer
def fft_agg(captures, config):
    """Store FFT/SNR results and return per-capture DFT processing times in seconds."""

    dft_times_s = {}
    for key, capture in captures.items():
        processor = DataProcessor(capture, config=config)
        start = time.perf_counter()
        processor.dft()
        dft_times_s[key] = time.perf_counter() - start
        processor.snr_calc()
    return dft_times_s



def saved_capture_paths(directory):
    """Sort numbered capture files numerically (capture_2 before capture_10)."""
    return sorted(Path(directory).glob("capture_*.csv"), key=lambda path: [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", path.name)
    ])


def analyze_captures(captures, config, *, dft_times_s):
    """Compare A-D, charging B-D for the shared individual-record DFT work.

    DFT times include mean removal, windowing, FFT and normalization. Averaging
    times include array stacking and the method's amplitude/power conversion.
    File I/O, acquisition, spectral metrics, validation, printing and plotting
    are excluded.
    Totals describe each method run independently; B-D reuse the same DFTs here.
    """
    processor = DataProcessor(config=config)

    # A: average the voltages and calculate the FFT of that average.
    start = time.perf_counter()
    voltage_mean = processor.average_time_domain(captures)
    average_time_s = time.perf_counter() - start
    average_capture = Capture(captures[0].time_s, voltage_mean)
    average_processor = DataProcessor(average_capture, config=config)
    start = time.perf_counter()
    average_processor.dft()
    average_dft_s = time.perf_counter() - start

    # B, C and D: average the individual normalized spectra in different ways.
    start = time.perf_counter()
    mean_spectrum_complex, mean_amplitude_complex_v = processor.average_complex_spectra(captures)
    complex_average_s = time.perf_counter() - start
    start = time.perf_counter()
    mean_amplitude_v = processor.average_amplitude_spectra(captures)
    amplitude_average_s = time.perf_counter() - start
    start = time.perf_counter()
    mean_power_v2, amplitude_rms_v = processor.average_power_spectra(captures)
    power_average_s = time.perf_counter() - start

    individual_dft_s = sum(dft_times_s[key] for key in captures)
    timing_s = {}
    for method, dft_s, averaging_s, count in (
        ("A", average_dft_s, average_time_s, 1),
        ("B", individual_dft_s, complex_average_s, len(captures)),
        ("C", individual_dft_s, amplitude_average_s, len(captures)),
        ("D", individual_dft_s, power_average_s, len(captures)),
    ):
        timing_s[method] = {
            "dft_s": dft_s, "averaging_s": averaging_s,
            "total_s": dft_s + averaging_s, "dft_count": count,
        }

    frequency = average_capture.frequency_khz
    snr_db = {}

    # Measure all methods on linear spectral amplitudes. Method D uses RMS
    # amplitude, keeping its FWHM definition consistent with A-C.
    averaged_captures = {}
    fwhm_khz = {}
    fwhm_errors = {}
    fundamental_khz = {}
    harmonics = {}
    for method, spectrum in (
        ("A", average_capture.spectrum),
        ("B", mean_spectrum_complex),
        ("C", mean_amplitude_v),
        ("D", amplitude_rms_v),
    ):
        if method == "A":
            metric_processor = average_processor
        else:
            metric_capture = Capture(average_capture.time_s, average_capture.voltage_v,
                                     frequency_khz=frequency, spectrum=spectrum)
            metric_processor = DataProcessor(metric_capture, config=config)
        averaged_captures[method] = metric_processor.data
        snr_db[method] = metric_processor.snr_calc()
        metric_processor.data.snr_db = snr_db[method]
        fundamental_khz[method], harmonics[method] = metric_processor.harmonic_detection()
        try:
            fwhm_khz[method] = metric_processor.peak_fwhm(
                band_khz=config["snr"]["signal_band_khz"])
        except ValueError as error:
            # Cancellation, truncation or a missing band can make width undefined.
            fwhm_khz[method] = None
            fwhm_errors[method] = str(error)

    np.testing.assert_allclose(average_capture.spectrum, mean_spectrum_complex, rtol=1e-10, atol=1e-12)
    complex_error = np.max(np.abs(average_capture.spectrum - mean_spectrum_complex))
    print(f"Processed {len(captures)} captures, each with {len(captures[0].time_s):,} samples.")
    print(f"A and B agree. Maximum complex FFT difference: {complex_error:.3g}")
    for method, value in snr_db.items():
        timing = timing_s[method]
        print(f"Method {method} SNR: {value:.2f} dB; "
              f"DFT ({timing['dft_count']}): {timing['dft_s']:.6f} s + "
              f"averaging: {timing['averaging_s']:.6f} s = {timing['total_s']:.6f} s")
        width = fwhm_khz[method]
        width_text = f"{width:.6g} kHz" if width is not None else f"unavailable ({fwhm_errors[method]})"
        fundamental = fundamental_khz[method]
        fundamental_text = f"{fundamental:.6g} kHz" if fundamental is not None else "not detected"
        print(f"  FWHM: {width_text}; fundamental: {fundamental_text}; "
              f"harmonics: {harmonics[method]}")

    results = {
        "captures": captures,
        "average_capture": average_capture,
        "averaged_captures": averaged_captures,
        "spectrum_complex": mean_spectrum_complex,
        "amplitude_complex_v": mean_amplitude_complex_v,
        "mean_amplitude_v": mean_amplitude_v,
        "power_mean_v2": mean_power_v2,
        "amplitude_rms_v": amplitude_rms_v,
        "complex_error": complex_error,
        "snr_db": snr_db,
        "fwhm_khz": fwhm_khz,
        "fwhm_errors": fwhm_errors,
        "fundamental_khz": fundamental_khz,
        "harmonics": harmonics,
        "timing_s": timing_s,
        "capture_dft_times_s": {key: dft_times_s[key] for key in captures},
    }

    return results


@timer
def main(config=DEFAULTS):
    """Record or load N captures, process, compare and optionally plot.

    Select captures from matching experiment settings and aligned triggers.
    mode selects hardware recording, dummy generation, or saved-file reading.
    """
    config = config.copy()
    N = config["averaging"]["N"]

    mode = validate_mode(config["mode"])
    record_signal = mode != "read"
    if (N is not None and (isinstance(N, bool) or not isinstance(N, int) or N <= 0)) or (record_signal and N is None):
        raise ValueError("N must be a positive integer (or None when reading files)")
    output_dir = Path(config["output"]["directory"])
    captures = {}

    if record_signal:
        experiment = RecordTransient(config=config)
        save_index = 1
        for run in range(N):
            time_s, voltage_v = experiment.run()
            captures[run] = Capture(time_s, voltage_v)
            if config["output"]["save_data"]:
                path = output_dir / f"capture_{save_index}.csv"
                while path.exists():
                    save_index += 1
                    path = output_dir / f"capture_{save_index}.csv"
                experiment.save_signal(time_s, voltage_v, path)
                save_index += 1

    else:
        paths = saved_capture_paths(output_dir)
        if not paths:
            raise ValueError(f"No capture_*.csv files found in {output_dir}")
        if N is not None:
            paths = paths[:N]

        for i, path in enumerate(paths):
                df = pd.read_csv(path)
                captures[i] = Capture(df["time_s"].to_numpy(), df["voltage_v"].to_numpy())

    reference_time = captures[0].time_s
    for capture in captures.values():
        if capture.time_s.shape != reference_time.shape or not np.allclose(
            capture.time_s, reference_time, rtol=1e-9, atol=1e-12
        ):
            raise ValueError("Captures must have matching time grids before averaging")

    # Performs FFT on all captures and stores the results in each Capture object.
    dft_times_s = fft_agg(captures, config)

    results = analyze_captures(captures, config, dft_times_s=dft_times_s)

    if config["plot"]["enabled"]:
        plot_results(results)
    return results


if __name__ == "__main__":
    main()
