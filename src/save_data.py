"""Save captures, analysis results, and run metadata as compressed NPZ archives."""

import json
from dataclasses import fields
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
import re
import numpy as np
from src.data_processor import Capture


def save_data(results, captures, output_dir, *, config=None):
    """Save all Capture fields and run metadata in a compressed NPZ; return its path.

    Arrays use captures/<index>/<field> and results/<method>/<field> keys.
    Missing fields are listed in metadata_json; harmonics use a structured array.
    Everything can be loaded with np.load(path, allow_pickle=False).
    """
    payload = {}
    missing = []
    harmonic_dtype = [
        ("order", np.int64), ("frequency_khz", np.float64), ("amplitude", np.float64),
    ]
    groups = (
        ("captures", enumerate(captures.values())),
        ("results", results.items()),
    )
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

    def json_value(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__} in run metadata")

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

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in count(1):
        path = output_dir / f"analysis_{index}.npz"
        try:
            output_file = path.open("xb")
        except FileExistsError:
            continue
        try:
            with output_file:
                np.savez_compressed(output_file, **payload)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return path

def saved_capture_paths(directory):
    """Sort numbered capture files numerically (capture_2 before capture_10)."""
    return sorted(Path(directory).glob("capture_*.csv"), key=lambda path: [
        int(part) if part.isdigit() else part
        for part in re.split(r"(\d+)", path.name)
    ])
