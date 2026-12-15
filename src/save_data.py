"""Keep each run's archive, metric summary, config, and plots together."""

import csv
import json
from dataclasses import fields
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory
import re
import numpy as np
import yaml

from src.config import DEFAULTS
from src.data_processor import Capture


def create_run_directory(output_dir, mode=None):
    """Reserve the first unused numbered directory for this run mode."""
    if mode is None:
        mode = DEFAULTS["mode"]
    prefix = {"record": "Record", "dummy": "Dummy", "experimental": "Exp", "read": "Read"}[mode]
    for index in count(1):
        directory = Path(output_dir) / f"{prefix}_{index}"
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        return directory


def json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__} in run metadata")

def start_capture_run(output_dir, config):
    directory = create_run_directory(output_dir, config["mode"])
    snapshot = json.loads(json.dumps(config, default=json_value, allow_nan=False))
    (directory / "config.yaml").write_text(yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8")
    (directory / "captures").mkdir()
    return directory


def save_raw_capture(path, time_s, voltage_v):
    """Publish a complete CSV before starting the next acquisition."""
    partial = path.with_suffix(".partial")
    try:
        with partial.open("x", encoding="ascii") as output:
            np.savetxt(output, np.column_stack((time_s, voltage_v)), delimiter=",",
                       header="time_s,voltage_v", comments="")
            output.flush()
            os.fsync(output.fileno())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def save_data(results, captures, output_dir, *, config=None, save_npz=True, run_directory=None):
    """Create a run directory, write its data/summary/config, and return the directory.

    analysis.npz preserves every Capture field. results.csv contains one row per
    selected method with scalar metrics and a JSON harmonic list, without arrays.
    config.yaml records effective settings (DEFAULTS when config is omitted).
    Set save_npz=False for a summary/config run without the raw-data archive.
    Pass the returned directory to plot_results() to save PNGs alongside these.
    """
    config = DEFAULTS if config is None else config
    payload = {}
    missing = []
    harmonic_dtype = [
        ("order", np.int64), ("frequency_khz", np.float64), ("amplitude", np.float64),
    ]
    groups = (
        ("captures", enumerate(captures.values())),
        ("results", results.items()),
    ) if save_npz else ()
    for group, items in groups:
        for name, capture in items:
            for field in fields(Capture):
                key = f"{group}/{name}/{field.name}"
                value = getattr(capture, field.name)
                if value is None:
                    missing.append(key)
                    continue
                if field.name == "harmonics":
                    value = np.array([
                        (harmonic["order"], harmonic["frequency_khz"], harmonic["amplitude"])
                        for harmonic in value
                    ], dtype=harmonic_dtype)
                array = np.asarray(value)
                if array.dtype.hasobject:
                    raise ValueError(f"{key} cannot be saved as an object array")
                payload[key] = array

    metadata = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "capture_keys": list(captures),
        "result_names": list(results),
        "none_fields": missing,
        "config": config,
        "units": {
            "time_s": "s", "voltage_v": "V", "frequency_khz": "kHz",
            "spectrum": "V", "amplitude_v": "V", "power_v2": "V^2",
            "snr_db": "dB", "fwhm": "kHz", "fundamental_khz": "kHz",
            "noise_floor_v": "V", "harmonics.frequency_khz": "kHz",
            "harmonics.amplitude": "V",
        },
    }
    payload["metadata_json"] = np.asarray(json.dumps(metadata, default=json_value, allow_nan=False))

    # Normalize Path and NumPy scalar values identically in the NPZ and YAML.
    config_snapshot = json.loads(payload["metadata_json"].item())["config"]
    config_yaml = yaml.safe_dump(config_snapshot, sort_keys=False, allow_unicode=True)
    columns = ("method", "n_captures", "snr_db", "noise_floor_v", "fwhm_khz",
               "fundamental_khz", "harmonic_count", "harmonics")
    rows = []
    for name, result in results.items():
        harmonics = None if result.harmonics is None else [
            {field: harmonic[field] for field in ("order", "frequency_khz", "amplitude")}
            for harmonic in result.harmonics
        ]
        rows.append({
            "method": name, "n_captures": len(captures), "snr_db": result.snr_db,
            "noise_floor_v": result.noise_floor_v, "fwhm_khz": result.fwhm,
            "fundamental_khz": result.fundamental_khz,
            "harmonic_count": None if harmonics is None else len(harmonics),
            "harmonics": json.dumps(harmonics, default=json_value, allow_nan=False),
        })

    directory = run_directory or create_run_directory(output_dir, config["mode"])
    try:
        with TemporaryDirectory(dir=directory) as temp:
            staging = Path(temp)
            if save_npz:
                with (staging / "analysis.npz").open("xb") as output_file:
                    np.savez_compressed(output_file, **payload)
            with (staging / "results.csv").open("x", newline="", encoding="utf-8") as summary:
                writer = csv.DictWriter(summary, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            (staging / "config.yaml").write_text(config_yaml, encoding="utf-8")
            for path in staging.iterdir():
                path.replace(directory / path.name)
    except BaseException:
        if run_directory is None:
            shutil.rmtree(directory)
        raise
    return directory


def saved_capture_paths(directory):
    """Sort numbered capture files numerically (capture_2 before capture_10)."""
    return sorted(Path(directory).glob("capture_*.csv"), key=lambda path: [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", path.name)
    ])
