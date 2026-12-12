"""Exercise the dictionary of Capture results returned by the analysis methods."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import main
from src.config import DEFAULTS
from src.data_processor import Capture


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.config["averaging"]["snr_sweep"] = False
        self.config["plot"]["enabled"] = False
        self.config["plot"]["save"] = False
        self.config["I/O"]["save_data"] = False
        self.config["averaging"]["N"] = 2
        time = np.arange(2000) / 1e6
        rng = np.random.default_rng(42)
        self.captures = {}
        for index, scale in enumerate((1, 2)):
            voltage = scale * (np.cos(2 * np.pi * 105000 * time)
                               + 0.2 * np.cos(2 * np.pi * 315000 * time))
            voltage += rng.normal(0, 0.01, time.size)
            self.captures[index] = Capture(time, voltage)
        main.fft_agg(self.captures, self.config)

    def test_analysis_returns_four_complete_capture_results(self):
        results = main.analyse(self.captures, self.config)
        self.assertEqual(set(results),
                         {"time", "complex_spectra", "amplitude_spectra", "power_spectra"})
        self.assertEqual(len({id(capture) for capture in results.values()}), 4)
        for name, capture in results.items():
            with self.subTest(method=name):
                self.assertIsInstance(capture, Capture)
                self.assertEqual(capture.frequency_khz.shape, capture.spectrum.shape)
                np.testing.assert_allclose(capture.amplitude_v, abs(capture.spectrum))
                self.assertTrue(np.isfinite(capture.snr_db))
                self.assertGreater(capture.noise_floor_v, 0)
                self.assertGreater(capture.fwhm, 0)
                self.assertAlmostEqual(capture.fundamental_khz, 105)
                self.assertIn(3, [harmonic["order"] for harmonic in capture.harmonics])
        np.testing.assert_allclose(results["time"].spectrum,
                                   results["complex_spectra"].spectrum, atol=1e-12)
        expected_power = np.mean([abs(capture.spectrum) ** 2
                                  for capture in self.captures.values()], axis=0)
        np.testing.assert_allclose(results["power_spectra"].power_v2, expected_power)
        np.testing.assert_allclose(results["power_spectra"].amplitude_v,
                                   np.sqrt(expected_power))

    def test_analysis_returns_the_stored_captures(self):
        processors = [Mock(data=Capture()) for _ in range(4)]
        with patch("main.DataProcessor", side_effect=processors):
            results = main.analyse(self.captures, self.config)
        for name, processor in zip(results, processors):
            self.assertIs(results[name], processor.data)
            processor.snr_calc.assert_called_once_with()
            processor.peak_fwhm.assert_called_once_with()
            processor.harmonic_detection.assert_called_once_with()
        processors[0].dft.assert_called_once_with()
        for processor in processors[1:]:
            processor.dft.assert_not_called()

    def test_efficient_analysis_returns_the_same_results(self):
        explicit = main.analyse(self.captures, self.config)
        efficient = main.analyse_eff(self.captures, self.config)
        self.assertEqual(set(efficient), set(explicit))
        for name in explicit:
            self.assertIsInstance(efficient[name], Capture)
            np.testing.assert_allclose(efficient[name].spectrum, explicit[name].spectrum)
            self.assertEqual(efficient[name].snr_db, explicit[name].snr_db)
            self.assertEqual(efficient[name].fwhm, explicit[name].fwhm)

    def test_main_returns_results_and_plots_without_writing_files(self):
        self.config["mode"] = "read"
        self.config["plot"]["enabled"] = True
        with tempfile.TemporaryDirectory() as directory:
            self.config["I/O"]["read"] = directory
            self.config["I/O"]["write_directory"] = str(Path(directory) / "build")
            for index, capture in self.captures.items():
                pd.DataFrame({"time_s": capture.time_s, "voltage_v": capture.voltage_v}).to_csv(
                    Path(directory) / f"capture_{index}.csv", index=False)
            before = {path.name: path.read_bytes() for path in Path(directory).iterdir()}
            try:
                with (
                    patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")),
                    patch("src.plot.plt.show") as show,
                ):
                    results = main.main(self.config)
                show.assert_called_once_with()
                self.assertEqual(len(plt.get_fignums()), 11)
                power_axes = [plt.figure(number).axes[0] for number in plt.get_fignums()
                              if plt.figure(number).axes[0].get_ylabel() == "Squared amplitude (V²)"
                              and plt.figure(number).axes[0].get_yscale() == "linear"]
                self.assertEqual(len(power_axes), 1)
                np.testing.assert_allclose(power_axes[0].lines[0].get_ydata(),
                                           results["power_spectra"].power_v2)
                self.assertEqual(len(results), 4)
                self.assertTrue(all(isinstance(capture, Capture) for capture in results.values()))
                self.assertEqual(before, {path.name: path.read_bytes()
                                          for path in Path(directory).iterdir()})
            finally:
                plt.close("all")

    def test_main_can_plot_only_complex_averaging_without_time_result(self):
        self.config["mode"] = "read"
        self.config["averaging"]["methods"] = ["complex_spectra"]
        self.config["plot"].update(enabled=True, show=False, save=False)
        figures = {}
        plot = main.plot_results

        def collect_figures(*args, **kwargs):
            figures.update(plot(*args, **kwargs))
            return figures

        with tempfile.TemporaryDirectory() as directory:
            self.config["I/O"]["read"] = directory
            self.config["I/O"]["write_directory"] = str(Path(directory) / "build")
            for index, capture in self.captures.items():
                pd.DataFrame({"time_s": capture.time_s, "voltage_v": capture.voltage_v}).to_csv(
                    Path(directory) / f"capture_{index}.csv", index=False)
            with patch("main.plot_results", side_effect=collect_figures):
                results = main.main(self.config)
        self.assertEqual(set(results), {"complex_spectra"})
        self.assertEqual(set(figures), {"single_signal", "method_b", "method_b_log"})
