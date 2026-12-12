import os
from copy import deepcopy
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.config import CONFIG_PATH, DEFAULTS, validate_config


class ConfigTests(unittest.TestCase):
    def test_defaults_are_valid_without_mutation(self):
        config = deepcopy(DEFAULTS)
        self.assertIs(validate_config(config), config)
        self.assertEqual(config, DEFAULTS)

    def test_reports_errors_across_sections_together(self):
        config = deepcopy(DEFAULTS)
        config["mode"] = "unknown"
        config["connection"]["port"] = True
        config["waveform"]["amplitude_v"] = 2
        config["noise"]["seed"] = -1
        config["fft"]["padding_factor"] = 1.5
        config["snr"]["signal_band_khz"] = [110, 100]
        config["plot"]["enabled"] = "false"
        config["averaging"]["N"] = None
        del config["calibration"]["ref_mz"]
        with self.assertRaises(ValueError) as raised:
            validate_config(config)
        for path in ("mode", "connection.port", "waveform.amplitude_v", "noise.seed",
                     "fft.padding_factor", "snr.signal_band_khz", "plot.enabled",
                     "averaging.N", "calibration.ref_mz"):
            self.assertIn(path, str(raised.exception))

    def test_rejects_bad_structure_and_required_sections(self):
        for config in (None, [], "read", {}, {**DEFAULTS, "fft": []}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_config(config)

    def test_rejects_unknown_settings_and_debug_overflow(self):
        config = deepcopy(DEFAULTS)
        config["extra"] = {}
        config["fft"]["pading_factor"] = 8
        config["waveform"].update(one_second=True, debug_time_factor=1e-320)
        with self.assertRaises(ValueError) as raised:
            validate_config(config)
        for path in ("extra", "fft.pading_factor", "waveform.fundamental_hz"):
            self.assertIn(path, str(raised.exception))

    def test_numeric_ranges_and_types(self):
        cases = {
            ("connection", "socket_timeout_s"): [0, float("nan"), "5"],
            ("waveform", "debug_time_factor"): [0, -1, float("inf")],
            ("waveform", "samples"): [8192, 16384.0, True],
            ("waveform", "duration_s"): [0, 0.1],
            ("noise", "headroom_sigma"): [0, -1],
            ("noise", "snr_db"): [float("nan"), float("inf")],
            ("acquisition", "pre_trigger_s"): [-1, float("nan")],
            ("acquisition", "decimation"): [0, 1.5, True],
            ("acquisition", "read_block_samples"): [0, 1.5],
            ("I/O", "read"): ["", None, "a\0b"],
            ("I/O", "write_directory"): ["", None, "a\0b"],
            ("I/O", "save_data"): ["true", 1, None],
            ("plot", "figsize"): [[10], [10, 0], "10,4"],
            ("plot", "grid_alpha"): [-0.1, 1.1],
            ("plot", "save"): ["true", 1],
            ("plot", "show"): ["false", 0],
            ("plot", "single_vs_average"): ["false", 0],
            ("plot", "method_a_log"): ["true", 1],
            ("fft", "padding_factor"): [0, -1, True],
            ("fft", "cutoff_khz"): [0, -1, float("inf"), 150],
            ("fft", "window"): [None, "unknown", "kaiser"],
            ("harmonic_detection", "prominence"): [-1, 2, float("nan")],
            ("harmonic_detection", "tolerance_khz"): [-1, float("inf")],
            ("averaging", "methods"): [None, "time", ["unknown"], ["complex"],
                                       ["time", "time"], [1], [{"time": True}]],
            ("averaging", "snr_sweep"): [1, "true", None],
            ("averaging", "M"): [[], None, 4, [0], [-1], [True], [1.5], [1, 1]],
            ("plot", "snr_plot"): [1, "true", None],
            ("decay", "expected_frequency_hz"): [0],
            ("calibration", "ref_mz"): [-1],
        }
        for (section, key), values in cases.items():
            for value in values:
                config = deepcopy(DEFAULTS)
                config[section][key] = value
                with self.subTest(section=section, key=key, value=value):
                    with self.assertRaisesRegex(ValueError, f"{section}.{key}"):
                        validate_config(config)

    def test_snr_bands_must_be_ordered_finite_and_disjoint(self):
        for signal, noise in (([130, 120], [200, 250]), ([-1, 130], [200, 250]),
                              ([120, float("nan")], [200, 250]), ([120], [200, 250]),
                              ([100, 110], [110, 200]), ([100, 110], [90, 105])):
            config = deepcopy(DEFAULTS)
            config["snr"].update(signal_band_khz=signal, noise_band_khz=noise)
            with self.subTest(signal=signal, noise=noise), self.assertRaisesRegex(ValueError, "snr"):
                validate_config(config)

    def test_sine_frequency_is_required_for_sine(self):
        config = deepcopy(DEFAULTS)
        config["waveform"]["type"] = "sine"
        with self.assertRaisesRegex(ValueError, "waveform.sine_frequency_hz"):
            validate_config(config)
        config["waveform"]["sine_frequency_hz"] = 105000
        validate_config(config)

    def test_main_validates_once_before_all_capture_processing(self):
        import main

        config = deepcopy(DEFAULTS)
        config["mode"] = "dummy"
        config["averaging"]["N"] = 3
        config["averaging"]["snr_sweep"] = False
        config["I/O"]["save_data"] = False
        config["plot"]["enabled"] = False
        with (
            patch("main.validate_config", wraps=validate_config) as validate,
            patch("main.fft_agg", return_value={}) as fft,
            patch("main.analyse", return_value={}),
            patch("socket.create_connection", side_effect=AssertionError("Unexpected network")),
        ):
            main.main(config)
        validate.assert_called_once_with(config)
        self.assertEqual(len(fft.call_args.args[0]), 3)

    def test_invalid_config_fails_before_csv_or_hardware_io(self):
        import main

        config = deepcopy(DEFAULTS)
        config["fft"]["padding_factor"] = 0
        with patch("main.RecordTransient") as experiment, patch("main.pd.read_csv") as read:
            with self.assertRaisesRegex(ValueError, "fft.padding_factor"):
                main.main(config)
        experiment.assert_not_called()
        read.assert_not_called()

    def test_main_imports_shared_config_without_hardware(self):
        config = deepcopy(DEFAULTS)
        config["I/O"]["read"] = "custom-output"
        with (
            patch("src.config.DEFAULTS", config),
            patch("socket.create_connection", side_effect=AssertionError("Unexpected network")),
        ):
            namespace = runpy.run_path(str(CONFIG_PATH.parent / "main.py"))
        self.assertIs(namespace["DEFAULTS"], config)
        self.assertEqual(namespace["CONFIG_PATH"], CONFIG_PATH)
        self.assertIn("RecordTransient", namespace)

    def test_processor_loads_config_outside_repository(self):
        root = Path(__file__).resolve().parent.parent
        env = {**os.environ, "PYTHONPATH": str(root), "MPLBACKEND": "Agg"}
        with tempfile.TemporaryDirectory() as directory:
            env["MPLCONFIGDIR"] = directory
            result = subprocess.run(
                [sys.executable, "-c", """
import numpy as np
from src.config import CONFIG_PATH, DEFAULTS
from src.data_processor import Capture, DataProcessor

assert CONFIG_PATH.is_file()
processor = DataProcessor(Capture(np.arange(16) * 1e-6, np.ones(16)), config=DEFAULTS)
assert processor.config['fft']['padding_factor'] == DEFAULTS['fft']['padding_factor']
assert processor.config['fft']['cutoff_khz'] == DEFAULTS['fft']['cutoff_khz']
frequencies, amplitudes = processor.dft()
assert len(frequencies) > 0
assert np.all(amplitudes == 0)
"""],
                cwd=directory, env=env, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
