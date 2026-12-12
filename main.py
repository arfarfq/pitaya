"""Compare four averaging methods using recorded or saved captures."""




import numpy as np
import pandas as pd

from src.config import CONFIG_PATH, DEFAULTS, validate_config
from pathlib import Path

from src.data_processor import Capture, DataProcessor
from src.save_data import save_data, saved_capture_paths
from src.plot import plot_results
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

@timer
def fft_agg(captures, config):
    """Calculate each capture's FFT and store it on that capture."""

    for capture in captures.values():
        processor = DataProcessor(capture, config=config)
        processor.dft()


def analyse(captures, config):
    """Return each selected averaging method's Capture with spectral metrics."""

    averaging_methods = {
        "time": "average_time_domain",
        "complex_spectra": "average_complex_spectra",
        "amplitude_spectra": "average_amplitude_spectra",
        "power_spectra": "average_power_spectra",
    }

    methods = config["averaging"]["methods"]
    results = {}

    for name, method_name in averaging_methods.items():
        if name not in methods:
            continue

        processor = DataProcessor(config=config)
        method = getattr(processor, method_name)
        method(captures)

        if name == "time":
            processor.dft()

        processor.snr_calc()
        processor.peak_fwhm()
        processor.harmonic_detection()

        results[name] = processor.data

    return results


def main(config=DEFAULTS):
    """Record or load N captures, process, compare and optionally plot.

    Select captures from matching experiment settings and aligned triggers.
    mode selects generated recording, dummy generation, saved-file reading,
    or an experimental OUT1 pulse with an IN1 threshold-triggered capture.
    """

    validate_config(config)
    config = config.copy()
    N = config["averaging"]["N"]
    mode = config["mode"]
    record_signal = mode != "read"
    io = config["I/O"]
    write_directory = Path(io["write_directory"])
    captures = {}

    if record_signal:
        experiment = RecordTransient(config=config)
        for run in range(N):
            time_s, voltage_v = experiment.run()
            captures[run] = Capture(time_s, voltage_v)

    else:
        read_directory = Path(io["read"])
        paths = saved_capture_paths(read_directory)
        if not paths:
            raise ValueError(f"No capture_*.csv files found in {read_directory}")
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

    snr_sweep = config["averaging"]["snr_sweep"]
    M = config["averaging"]["M"]
    if snr_sweep and max(M) > len(captures):
        raise ValueError(f"SNR sweep requires {max(M)} captures; got {len(captures)}")

    # Individual FFTs are calculated once and reused by every sweep subset.
    fft_agg(captures, config)
    results = analyse(captures, config)
    snr_n = {}

    if snr_sweep:
        capture_items = list(captures.items())

        for n in M:
            results_n = results if n == len(captures) else analyse(dict(capture_items[:n]), config)

            snr_n[n] = {
                method: capture.snr_db
                for method, capture in results_n.items()
            }

    run_directory = write_directory
    save_plots = config["plot"]["enabled"] and config["plot"]["save"]
    if io["save_data"] or save_plots:
        run_directory = save_data(results, captures, write_directory, config=config,
                                  save_npz=io["save_data"])
        print(f"Saved run to {run_directory}")

    if config["plot"]["enabled"]:
        plot_results(results, captures, run_directory, config=config, snr_n=snr_n)

    return results


if __name__ == "__main__":
    main()
