"""Compare four averaging methods using recorded or saved captures."""




import json

import numpy as np
import pandas as pd

from src.config import CONFIG_PATH, DEFAULTS, validate_config
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data_processor import Capture, DataProcessor
from src.save_data import save_data, save_raw_capture, saved_capture_paths, start_capture_run
from src.plot import plot_results
from src.transient import RecordTransient, TriggerMissed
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


def process_checkpointed_run(directory, config):
    """Keep per-capture arrays on disk while building the usual archive and plots."""
    paths = saved_capture_paths(directory / "captures")
    captures = {}
    buffers = {}
    with TemporaryDirectory(dir=directory) as scratch:
        for index, path in enumerate(paths):
            samples = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
            capture = Capture(samples[:, 0], samples[:, 1])
            if index:
                check_time_grid(next(iter(captures.values())).time_s, capture.time_s)
            DataProcessor(capture, config=config).dft()
            # One mapped array per field keeps descriptors bounded as N grows.
            for field in ("time_s", "voltage_v", "frequency_khz", "spectrum", "amplitude_v"):
                values = getattr(capture, field)
                if index == 0:
                    buffers[field] = np.memmap(Path(scratch) / field, mode="w+",
                                               dtype=values.dtype, shape=(len(paths), values.size))
                row = buffers[field][index]
                row[:] = values
                setattr(capture, field, row)
            key = int(path.stem.split("_")[1]) if config["mode"] == "experimental" else index
            captures[key] = capture
        return finish_run(captures, config, run_directory=directory)


def check_time_grid(reference, times):
    if times.shape != reference.shape or not np.allclose(times, reference, rtol=1e-9, atol=1e-12):
        raise ValueError("Captures must have matching time grids before averaging")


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
        directory = start_capture_run(write_directory, config) if io["save_data"] else None
        if directory:
            print(f"Saving raw captures to {directory / 'captures'}", flush=True)

        def log_attempt(attempt, status, detail=""):
            if directory and mode == "experimental":
                with (directory / "attempts.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(attempt=attempt, status=status, detail=detail)) + "\n")

        consecutive = valid = 0
        for attempt in range(1, N + 1):
            try:
                time_s, voltage_v = experiment.run()
            except TriggerMissed as exc:
                if mode != "experimental":
                    raise
                consecutive += 1
                print(f"Attempt {attempt}/{N} missed its trigger: {exc}", flush=True)
                log_attempt(attempt, "trigger_timeout", str(exc))
                if consecutive >= config["experimental"].get("max_consecutive_timeouts", 3):
                    print(f"Stopping after {consecutive} consecutive missed triggers.", flush=True)
                    break
                continue
            except Exception as exc:
                log_attempt(attempt, "acquisition_error", str(exc))
                raise

            if directory:
                save_raw_capture(directory / "captures" / f"capture_{attempt}.csv", time_s, voltage_v)
            else:
                key = attempt if mode == "experimental" else attempt - 1
                captures[key] = Capture(time_s, voltage_v)
            valid += 1
            consecutive = 0
            log_attempt(attempt, "captured")
        if mode == "experimental":
            print(f"{valid} valid captures from {attempt} attempts ({N} planned).", flush=True)
            if not valid:
                raise RuntimeError("No valid experimental captures to analyse")
        if directory:
            return process_checkpointed_run(directory, config)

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

    reference_time = next(iter(captures.values())).time_s
    for capture in captures.values():
        check_time_grid(reference_time, capture.time_s)

    return finish_run(captures, config)


def finish_run(captures, config, run_directory=None):
    io = config["I/O"]
    write_directory = Path(io["write_directory"])
    snr_sweep = config["averaging"]["snr_sweep"]
    M = config["averaging"]["M"]
    if snr_sweep and max(M) > len(captures):
        if config["mode"] != "experimental":
            raise ValueError(f"SNR sweep requires {max(M)} captures; got {len(captures)}")
        print(f"Skipping SNR sweep counts above {len(captures)} valid captures.")
        M = [n for n in M if n <= len(captures)]

    # Individual FFTs are calculated once and reused by every sweep subset.
    if run_directory is None:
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

    save_plots = config["plot"]["enabled"] and config["plot"]["save"]
    if io["save_data"] or save_plots:
        run_directory = save_data(results, captures, write_directory, config=config,
                                  save_npz=io["save_data"], run_directory=run_directory)
        print(f"Saved run to {run_directory}")

    if config["plot"]["enabled"]:
        plot_results(results, captures, run_directory or write_directory, config=config, snr_n=snr_n)

    return results


if __name__ == "__main__":
    main()
