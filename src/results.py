"""Save and reload experiment arrays, settings, measurements and figures."""

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import CONFIG_PATH
from src.data_processor import Capture


def save_results(results, figures=None):
    """Keep every run in its own folder; never overwrite source capture CSVs."""
    config = results["config"]
    root = CONFIG_PATH.parent / Path(config["output"]["directory"])
    directory = root / f"{results['mode']}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    directory.mkdir(parents=True, exist_ok=False)
    captures = list(results["captures"].values())
    arrays = {
        "time_s": np.stack([capture.time_s for capture in captures]),
        "voltage_v": np.stack([capture.voltage_v for capture in captures]),
        "frequency_khz": np.stack([capture.frequency_khz for capture in captures]),
        "spectra": np.stack([capture.spectrum for capture in captures]),
        "counts": np.asarray([batch["N"] for batch in results["batches"]]),
        "source_times_s": results["source_times_s"], "fft_times_s": results["fft_times_s"],
    }
    measurements = []
    harmonic_rows = []
    for batch in results["batches"]:
        prefix = f"N{batch['N']}_"
        arrays[prefix + "average_voltage_v"] = batch["average_capture"].voltage_v
        arrays[prefix + "spectrum_time"] = batch["average_capture"].spectrum
        for key in ("spectrum_complex", "amplitude_complex_v", "mean_amplitude_v", "power_mean_v2", "amplitude_rms_v"):
            arrays[prefix + key] = batch[key]
        measurements.append({"N": batch["N"], "methods": batch["measurements"],
                             "complex_error": batch["complex_error"],
                             "source_time_s": batch["source_time_s"],
                             "acquisition_time_s": batch["acquisition_time_s"],
                             "processing_time_s": batch["processing_time_s"]})
        for method, metric in batch["measurements"].items():
            for peak in metric["harmonics"]:
                harmonic_rows.append({"N": batch["N"], "method": method, **peak})
    reference = results["reference"]
    if reference is not None:
        for key in ("time_s", "noiseless_v", "generated_v"):
            arrays["reference_" + key] = reference[key]
    np.savez_compressed(directory / "data.npz", **arrays)
    metadata = {
        "format_version": 1, "mode": results["mode"], "sources": results["sources"],
        "requested_counts": results["requested_counts"], "skipped_counts": results["skipped_counts"],
        "total_time_s": results["total_time_s"],
        "original_acquisition_settings_known": results["mode"] != "Saved_Data_Mode",
        "source_time_definition": {"Dummy": "waveform generation",
                                   "Saved_Data_Mode": "CSV loading",
                                   "Experimental": "generation, SCPI upload, acquisition and download"}[results["mode"]],
        "processing_time_definition": "individual FFTs plus batch averaging and spectral measurements; excludes plotting and saving",
        "batch_design": "cumulative prefixes of one sequence, not independent datasets at each count",
        "sample_count": len(captures[0].time_s),
        "sample_rate_hz": 1 / np.diff(captures[0].time_s).mean(),
        "frequency_resolution_hz": 1 / (len(captures[0].time_s) * np.diff(captures[0].time_s).mean()),
        "fft_bin_spacing_hz": 1 / (len(captures[0].time_s) * np.diff(captures[0].time_s).mean()
                                    * config["fft"]["padding_factor"]),
        "reference": ({key: value for key, value in reference.items()
                       if key not in ("time_s", "noiseless_v", "generated_v")} if reference else None),
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    (directory / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (directory / "measurements.json").write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n")
    results["summary"].to_csv(directory / "measurements.csv", index=False)
    pd.DataFrame(harmonic_rows).to_csv(directory / "harmonics.csv", index=False)
    average = results["average_capture"]
    pd.DataFrame({"frequency_khz": average.frequency_khz,
                  "A_amplitude_v": np.abs(average.spectrum),
                  "B_amplitude_v": results["amplitude_complex_v"],
                  "C_amplitude_v": results["mean_amplitude_v"],
                  "D_power_v2": results["power_mean_v2"],
                  "D_rms_v": results["amplitude_rms_v"]}).to_csv(directory / "spectrum.csv", index=False)
    for name, figure in (figures or {}).items():
        figure.savefig(directory / f"{name}.png", dpi=150)
    lines = ["# Averaging experiment", "", f"Mode: {results['mode']}",
             f"Captures: {len(captures)}", f"Analyzed counts: {arrays['counts'].tolist()}",
             f"Skipped counts: {results['skipped_counts']}",
             f"Maximum final A/B difference: {results['complex_error']:.6g}", "",
             "Measurements use RMS amplitude in the configured signal-free frequency band.",
             "FWHM is measured in amplitude above that noise baseline; undetected peaks have null metrics.",
             "D power is squared peak amplitude (V²), not PSD (V²/Hz).", "",
             "The SNR trend is an expected independent-noise comparison, not a guarantee or fitted result.",
             "A/B agreement alone does not establish trigger alignment or independent noise."]
    if results["mode"] == "Saved_Data_Mode":
        lines += ["", "Original acquisition/noise settings are not encoded in these source CSVs.",
                  "config.yaml records the analysis assumptions, not verified historical hardware settings."]
    elif not config["noise"]["enabled"]:
        lines += ["", "No deliberate noise was added. A 1/sqrt(N) improvement need not be visible."]
    (directory / "report.md").write_text("\n".join(lines) + "\n")
    return directory


def load_results(directory):
    """Reload all stored arrays and measurements without pickle or recalculation."""
    directory = Path(directory)
    config = yaml.safe_load((directory / "config.yaml").read_text())
    metadata = json.loads((directory / "metadata.json").read_text())
    measurements = json.loads((directory / "measurements.json").read_text())
    with np.load(directory / "data.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    captures = {i: Capture(arrays["time_s"][i], arrays["voltage_v"][i],
                           arrays["frequency_khz"][i], arrays["spectra"][i])
                for i in range(len(arrays["voltage_v"]))}
    batches = []
    for metric in measurements:
        count = metric["N"]
        prefix = f"N{count}_"
        average = Capture(captures[0].time_s, arrays[prefix + "average_voltage_v"],
                          captures[0].frequency_khz, arrays[prefix + "spectrum_time"])
        batch = {"captures": {i: captures[i] for i in range(count)}, "average_capture": average,
                 "N": count, "measurements": metric["methods"],
                 **{key: metric[key] for key in ("complex_error", "source_time_s", "acquisition_time_s", "processing_time_s")}}
        for key in ("spectrum_complex", "amplitude_complex_v", "mean_amplitude_v", "power_mean_v2", "amplitude_rms_v"):
            batch[key] = arrays[prefix + key]
        batches.append(batch)
    result = dict(batches[-1])
    reference = metadata["reference"]
    if reference is not None:
        for key in ("time_s", "noiseless_v", "generated_v"):
            reference[key] = arrays["reference_" + key]
    result.update(config=config, mode=metadata["mode"], batches=batches,
                  summary=pd.read_csv(directory / "measurements.csv"), metadata=metadata,
                  reference=reference, sources=metadata["sources"],
                  requested_counts=metadata["requested_counts"], skipped_counts=metadata["skipped_counts"],
                  source_times_s=arrays["source_times_s"], fft_times_s=arrays["fft_times_s"],
                  total_time_s=metadata["total_time_s"], result_directory=directory)
    return result
