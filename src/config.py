"""Load defaults and validate a complete configuration before processing."""

import math
from collections.abc import Mapping
from numbers import Integral, Real
from pathlib import Path

import yaml
from scipy.signal.windows import get_window


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def validate_config(config):
    """Check every section once; report all errors without changing the config.

    Call after overrides, before constructing processors or experiments. Their
    methods assume configuration has been validated and only check runtime data.
    """
    if not isinstance(config, Mapping):
        raise ValueError("Invalid config:\n- config must be a mapping")
    mode = config.get("mode")
    errors = []

    def number(value, *, minimum=None, maximum=None, positive=False, integer=False):
        try:
            return (
                not isinstance(value, bool)
                and isinstance(value, Integral if integer else Real)
                and math.isfinite(value)
                and (not positive or value > 0)
                and (minimum is None or value >= minimum)
                and (maximum is None or value <= maximum)
            )
        except OverflowError:
            return False

    def positive(value):
        return number(value, positive=True)

    def nonnegative(value):
        return number(value, minimum=0)

    def positive_integer(value):
        return number(value, positive=True, integer=True)

    def fraction(value):
        return number(value, minimum=0, maximum=1)

    def text(value):
        return isinstance(value, str) and bool(value.strip())

    def band(value):
        return (isinstance(value, (list, tuple)) and len(value) == 2
                and all(nonnegative(bound) for bound in value)
                and value[0] < value[1])

    # Each entry defines its predicate and the error shown for an invalid value.
    finite = (number, "must be a finite number")
    pos = (positive, "must be finite and positive")
    nonneg = (nonnegative, "must be finite and nonnegative")
    pos_int = (positive_integer, "must be a positive integer")
    boolean = (lambda value: isinstance(value, bool), "must be a boolean")
    frac = (fraction, "must be a finite fraction between 0 and 1")
    frequency_band = (band, "must contain finite bounds 0 <= low < high in kHz")
    nonempty_path = (
        lambda value: isinstance(value, Path) or (text(value) and "\0" not in value),
        "must be a nonempty path",
    )
    schema = {
        "connection": {
            "host": (text, "must be a nonempty host name"),
            "port": (lambda v: number(v, integer=True, minimum=1, maximum=65535),
                     "must be an integer between 1 and 65535"),
            "socket_timeout_s": pos,
        },
        "waveform": {
            "type": (lambda v: isinstance(v, str) and v in ("triangle", "sine"),
                     "must be 'triangle' or 'sine'"),
            "one_second": boolean, "debug_time_factor": pos,
            "fundamental_hz": pos, "duration_s": pos,
            "min_duration_s": pos, "max_duration_s": pos,
            "decay_time_s": pos, "phase_rad": finite,
            "amplitude_v": (lambda v: positive(v) and v <= 1,
                            "must be greater than 0 and at most 1 V"),
            "samples": (lambda v: positive_integer(v) and v == 16384,
                        "must be 16384 for the standard waveform buffer"),
        },
        "noise": {
            "enabled": boolean, "snr_db": finite,
            "seed": (lambda v: v is None or number(v, integer=True, minimum=0),
                     "must be null or a nonnegative integer"),
            "headroom_sigma": pos,
        },
        "acquisition": {
            "adc_rate_hz": pos, "decimation": pos_int,
            "pre_trigger_s": nonneg, "post_trigger_s": nonneg,
            "arm_delay_s": nonneg, "capture_timeout_s": pos,
            "poll_interval_s": pos, "read_block_samples": pos_int,
        },
        "experimental": {
            "capture_duration_s": pos,
            "pulse_period_s": (lambda v: number(v, minimum=1 / 50_000_000, maximum=1),
                               "must be between 20 ns and 1 s (generator playback period)"),
            "pulse_delay_s": nonneg, "pulse_width_s": pos,
            "pulse_low_v": (lambda v: number(v, minimum=-1, maximum=1),
                            "must be finite and within [-1, 1] V"),
            "pulse_high_v": (lambda v: number(v, minimum=-1, maximum=1),
                             "must be finite and within [-1, 1] V"),
            "trigger_level_v": finite, "trigger_hysteresis_v": nonneg,
            "trigger_timeout_s": pos,
        },
        "I/O": {
            "save_data": boolean,
            "read": nonempty_path,
            "write_directory": nonempty_path,
        },
        "plot": {
            "enabled": boolean,
            "show": boolean, "save": boolean,
            "snr_plot": boolean,
            "single_signal": boolean, "average_signal": boolean,
            "single_vs_average": boolean,
            "method_a": boolean, "method_b": boolean,
            "method_c": boolean, "method_d": boolean,
            "method_a_log": boolean, "method_b_log": boolean,
            "method_c_log": boolean, "method_d_log": boolean,
            "figsize": (lambda v: isinstance(v, (list, tuple)) and len(v) == 2
                        and all(positive(size) for size in v),
                        "must contain two finite positive dimensions"),
            "linewidth": nonneg, "grid_alpha": frac,
        },
        "fft": {
            "padding_factor": pos_int,
            "cutoff_khz": (lambda v: v is None or positive(v),
                           "must be null or finite and positive"),
            "window": (lambda v: isinstance(v, (str, Real, tuple))
                       and not isinstance(v, bool), "must be a SciPy window specification"),
        },
        "snr": {"signal_band_khz": frequency_band, "noise_band_khz": frequency_band},
        "harmonic_detection": {"prominence": frac, "tolerance_khz": nonneg},
        "averaging": {
            "N": (lambda v: positive_integer(v) or (v is None and mode == "read"),
                  "must be a positive integer (or null when mode is 'read')"),
            "snr_sweep": boolean,
            "M": (lambda value: isinstance(value, list) and bool(value)
                  and all(positive_integer(n) for n in value)
                  and len(value) == len(set(value)),
                  "must be a nonempty list of unique positive integers"),
            "methods": (
                lambda value: isinstance(value, list)
                and all(isinstance(name, str) and name in (
                    "time", "complex_spectra", "amplitude_spectra", "power_spectra"
                ) for name in value)
                and len(value) == len(set(value)),
                "must be a list of unique method names: time, complex_spectra, "
                "amplitude_spectra, power_spectra (use [] to select none)",
            ),
        },
        "decay": {"expected_frequency_hz": pos, "prominence_fraction": frac},
        "calibration": {"ref_khz": pos, "ref_mz": pos},
    }
    if not isinstance(mode, str) or mode not in ("record", "dummy", "read", "experimental"):
        errors.append("mode must be 'record', 'dummy', 'read', or 'experimental'")

    experimental = config.get("experimental")
    if isinstance(experimental, Mapping) and "max_consecutive_timeouts" in experimental:
        schema["experimental"]["max_consecutive_timeouts"] = pos_int

    waveform = config.get("waveform")
    if isinstance(waveform, Mapping) and (
        waveform.get("type") == "sine" or "sine_frequency_hz" in waveform
    ):
        schema["waveform"]["sine_frequency_hz"] = pos

    for key in config.keys() - (schema.keys() | {"mode"}):
        errors.append(f"{key} is an unknown config section")
    valid = {}
    for section, fields in schema.items():
        values = config.get(section)
        if not isinstance(values, Mapping):
            errors.append(f"{section} must be a mapping")
            continue
        for key in values.keys() - fields.keys():
            errors.append(f"{section}.{key} is an unknown setting")
        for key, (predicate, message) in fields.items():
            path = f"{section}.{key}"
            if key not in values:
                errors.append(f"{path} is required")
            elif not predicate(values[key]):
                errors.append(f"{path} {message}")
            else:
                valid[path] = values[key]

    if all(f"waveform.{key}" in valid for key in ("duration_s", "min_duration_s", "max_duration_s")):
        if not waveform["min_duration_s"] <= waveform["duration_s"] <= waveform["max_duration_s"]:
            errors.append("waveform.duration_s must be between min_duration_s and max_duration_s")

    if valid.get("waveform.one_second") and "waveform.debug_time_factor" in valid:
        factor = valid["waveform.debug_time_factor"]
        for key in ("duration_s", "decay_time_s", "fundamental_hz"):
            path = f"waveform.{key}"
            if path in valid:
                scaled = valid[path] / factor if key == "fundamental_hz" else valid[path] * factor
                if not positive(scaled):
                    errors.append(f"{path} must remain finite and positive after debug scaling")

    experiment_keys = ("pulse_period_s", "pulse_delay_s", "pulse_width_s")
    if all(f"experimental.{key}" in valid for key in experiment_keys):
        period, delay, width = (valid[f"experimental.{key}"] for key in experiment_keys)
        sample_step = period / 16384
        if width < sample_step:
            errors.append("experimental.pulse_width_s must span at least one waveform sample")
        if delay + width > period - sample_step:
            errors.append("experimental pulse delay and width must fit in pulse_period_s with a trailing low sample")
    level_keys = ("pulse_low_v", "pulse_high_v", "trigger_level_v", "trigger_hysteresis_v")
    if all(f"experimental.{key}" in valid for key in level_keys):
        low, high, level, hysteresis = (valid[f"experimental.{key}"] for key in level_keys)
        if not (low < level - hysteresis and level + hysteresis < high):
            errors.append("experimental pulse levels must straddle trigger_level_v with trigger_hysteresis_v margin")

    if (valid.get("averaging.snr_sweep") and valid.get("averaging.N") is not None
            and "averaging.M" in valid
            and max(valid["averaging.M"]) > valid["averaging.N"]):
        errors.append("averaging.M cannot exceed averaging.N when snr_sweep is enabled")

    signal = valid.get("snr.signal_band_khz")
    noise = valid.get("snr.noise_band_khz")
    if signal is not None and noise is not None:
        if max(signal[0], noise[0]) <= min(signal[1], noise[1]):
            errors.append("snr signal and noise bands must not overlap (bounds are inclusive)")
        cutoff = valid.get("fft.cutoff_khz")
        if cutoff is not None and cutoff < max(signal[1], noise[1]):
            errors.append("fft.cutoff_khz must cover both snr bands")

    if "fft.window" in valid:
        try:
            window = get_window(valid["fft.window"], 32)
            if not all(math.isfinite(value) for value in window) or window.sum() == 0:
                raise ValueError("window must be finite with a nonzero sum")
        except (ValueError, TypeError, OverflowError, IndexError) as error:
            errors.append(f"fft.window: {error}")

    if errors:
        raise ValueError("Invalid config:\n- " + "\n- ".join(errors))
    return config


with CONFIG_PATH.open(encoding="utf-8") as config_file:
    DEFAULTS = yaml.safe_load(config_file)
