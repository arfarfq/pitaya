"""Check cumulative SNR sweeps on saved captures with no hardware access."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import DEFAULTS, validate_config
from snr_sweep import N_VALUES, run_snr_sweep


class SnrSweepTests(unittest.TestCase):
    def test_numeric_cumulative_subsets_and_exports_without_hardware(self):
        config = deepcopy(DEFAULTS)
        config["mode"] = "record"  # Sweep must explicitly override hardware mode.
        config["plot"]["enabled"] = False
        config["fft"].update(window="boxcar", padding_factor=1, cutoff_khz=None)
        time = np.arange(400) / 1e6
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            config["I/O"]["read"] = directory
            config["I/O"]["write_directory"] = str(Path(directory) / "build")
            original = deepcopy(config)
            for i in range(1, 129):
                voltage = 0.3 * np.sin(2 * np.pi * 105000 * time)
                voltage += rng.normal(0, 0.1, time.size)
                pd.DataFrame({"time_s": time, "voltage_v": voltage}).to_csv(
                    Path(directory) / f"capture_{i}.csv", index=False)
            with (
                patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")),
                patch("main.pd.read_csv", wraps=pd.read_csv) as read_csv,
                patch("numpy.fft.rfft", wraps=np.fft.rfft) as fft,
                patch("snr_sweep.validate_config", wraps=validate_config) as validate,
            ):
                table = run_snr_sweep(config)
            self.assertEqual(config, original)
            validate.assert_called_once()
            self.assertEqual(validate.call_args.args[0]["mode"], "read")
            self.assertEqual(validate.call_args.args[0]["averaging"]["N"], 128)
            self.assertEqual(read_csv.call_count, 128)
            self.assertEqual(fft.call_count, 128 + len(N_VALUES))
            loaded = [Path(call.args[0]).name for call in read_csv.call_args_list]
            self.assertEqual(loaded, [f"capture_{i}.csv" for i in range(1, 129)])
            self.assertEqual(table["N"].tolist(), list(N_VALUES))
            for method in "ABCD":
                np.testing.assert_allclose(table[f"{method}_total_s"],
                                           table[f"{method}_dft_s"] + table[f"{method}_averaging_s"])
                self.assertTrue((table[f"{method}_total_s"] > 0).all())
            np.testing.assert_array_equal(table.B_dft_s, table.C_dft_s)
            np.testing.assert_array_equal(table.B_dft_s, table.D_dft_s)
            self.assertTrue((np.diff(table.B_dft_s) > 0).all())
            np.testing.assert_allclose(table.snr_A_db, table.snr_B_db)
            np.testing.assert_allclose(table.iloc[0][[f"snr_{m}_db" for m in "ABCD"]], table.snr_A_db.iloc[0])
            np.testing.assert_allclose(table.expected_coherent_snr_db - table.snr_A_db.iloc[0],
                                       10 * np.log10(N_VALUES))
            destination = Path(directory) / "build" / "snr_sweep"
            for filename in ("snr_vs_n.csv", "snr_vs_n.png", "snr_vs_n.svg", "snr_vs_n_metadata.json", "timing_vs_n.csv", "timing_vs_n.png", "timing_vs_n.svg"):
                self.assertGreater((destination / filename).stat().st_size, 0)
            timing = pd.read_csv(destination / "timing_vs_n.csv")
            self.assertEqual(len(timing), 4 * len(N_VALUES))
            for row in timing.itertuples():
                self.assertEqual(row.dft_count, 1 if row.method == "A" else row.N)
            metadata = json.loads((destination / "snr_vs_n_metadata.json").read_text())
            self.assertEqual(len(metadata["capture_files"]), 128)

    def test_insufficient_files_fail_before_processing(self):
        config = deepcopy(DEFAULTS)
        with tempfile.TemporaryDirectory() as directory:
            config["I/O"]["read"] = directory
            config["I/O"]["write_directory"] = str(Path(directory) / "build")
            with patch("snr_sweep._run") as process:
                with self.assertRaisesRegex(ValueError, "requires 128.*found 0"):
                    run_snr_sweep(config)
                process.assert_not_called()

    def test_invalid_config_fails_before_file_discovery(self):
        config = deepcopy(DEFAULTS)
        config["fft"]["padding_factor"] = 0
        config["noise"]["seed"] = -1
        with patch("snr_sweep.saved_capture_paths") as paths:
            with self.assertRaises(ValueError) as raised:
                run_snr_sweep(config)
        self.assertIn("fft.padding_factor", str(raised.exception))
        self.assertIn("noise.seed", str(raised.exception))
        paths.assert_not_called()
