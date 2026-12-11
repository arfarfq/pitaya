"""Validate spectral SNR comparison on saved captures without hardware."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from main import main
from src.config import DEFAULTS


class AveragingSnrTests(unittest.TestCase):
    def test_saved_capture_workflow_returns_snr_for_all_methods(self):
        config = deepcopy(DEFAULTS)
        config["mode"] = "read"
        config["plot"]["enabled"] = False
        config["averaging"]["N"] = 16
        config["fft"].update(window="boxcar", padding_factor=1, cutoff_khz=None)
        config["snr"].update(signal_band_khz=[100, 110], noise_band_khz=[200, 250])
        time = np.arange(4000) / 1e6
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            config["output"]["directory"] = directory
            for i in range(16):
                voltage = 0.3 * np.sin(2 * np.pi * 105000 * time)
                voltage += rng.normal(0, 0.1, time.size)
                pd.DataFrame({"time_s": time, "voltage_v": voltage}).to_csv(
                    Path(directory) / f"capture_{i:02}.csv", index=False)
            with patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")):
                results = main(config)

        self.assertEqual(set(results["snr_db"]), {"A", "B", "C", "D"})
        self.assertAlmostEqual(results["snr_db"]["A"], results["snr_db"]["B"], places=10)
        self.assertEqual(results["average_capture"].snr_db, results["snr_db"]["A"])
        for capture in results["captures"].values():
            self.assertTrue(np.isfinite(capture.snr_db))
            mask = (capture.frequency_khz >= 200) & (capture.frequency_khz <= 250)
            self.assertAlmostEqual(capture.noise_floor_v,
                                   np.sqrt(np.mean(np.abs(capture.spectrum[mask]) ** 2)))

        frequency = results["average_capture"].frequency_khz
        signal = (frequency >= 100) & (frequency <= 110)
        noise = (frequency >= 200) & (frequency <= 250)
        spectra = {
            "A": results["average_capture"].spectrum,
            "B": results["spectrum_complex"],
            "C": results["mean_amplitude_v"],
            "D": np.sqrt(results["power_mean_v2"]),
        }
        for method, spectrum in spectra.items():
            amplitude = np.abs(spectrum)
            expected = 20 * np.log10(amplitude[signal].max()
                                     / np.sqrt(np.mean(amplitude[noise] ** 2)))
            self.assertAlmostEqual(results["snr_db"][method], expected)
            self.assertAlmostEqual(results["averaged_captures"][method].noise_floor_v,
                                   np.sqrt(np.mean(amplitude[noise] ** 2)))
        self.assertGreater(results["snr_db"]["A"], results["snr_db"]["C"])
        self.assertGreater(results["snr_db"]["A"], results["snr_db"]["D"])

    def test_timing_charges_individual_dfts_to_each_spectral_method(self):
        import main as workflow
        from src.data_processor import Capture, DataProcessor

        config = deepcopy(DEFAULTS)
        config["fft"].update(window="boxcar", padding_factor=1, cutoff_khz=None)
        time = np.arange(400) / 1e6
        rng = np.random.default_rng(42)
        captures = {}
        for i in range(2):
            capture = Capture(time, np.sin(2 * np.pi * 105000 * time)
                              + rng.normal(0, 0.1, time.size))
            DataProcessor(capture, config=config).dft()
            captures[i] = capture
        with patch("main.time.perf_counter", side_effect=[0, 2, 10, 13, 20, 25, 30, 37, 40, 51]):
            results = workflow.analyze_captures(captures, config, dft_times_s={0: 0.5, 1: 0.75})
        self.assertEqual(results["timing_s"]["A"],
                         {"dft_s": 3, "averaging_s": 2, "total_s": 5, "dft_count": 1})
        for method, average in (("B", 5), ("C", 7), ("D", 11)):
            self.assertEqual(results["timing_s"][method],
                             {"dft_s": 1.25, "averaging_s": average,
                              "total_s": 1.25 + average, "dft_count": 2})
