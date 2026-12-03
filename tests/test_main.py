from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import main
from src.data_processor import Capture


class SavedCaptureWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config = deepcopy(main.DEFAULTS)
        self.config["saved_data"]["directory"] = self.directory.name
        self.config["output"]["save_data"] = False
        self.config["averaging"]["counts"] = [1, 4, 16]
        self.config["analysis"]["noise_band_khz"] = [200, 240]
        self.config["waveform"]["fundamental_hz"] = 125000
        self.config["plot"]["enabled"] = False
        self.config["fft"].update(window="boxcar", padding_factor=1, cutoff_khz=None)
        self.time = np.arange(128) * 1e-6
        self.voltage = 0.3 * np.cos(2 * np.pi * 125000 * self.time)

    def save_capture(self, name, voltage, time=None):
        pd.DataFrame({"time_s": self.time if time is None else time,
                      "voltage_v": voltage}).to_csv(Path(self.directory.name) / name, index=False)

    def test_loads_saved_captures_runs_four_methods_without_hardware_or_writes(self):
        self.save_capture("capture_1.csv", self.voltage)
        self.save_capture("capture_2.csv", -self.voltage)
        self.save_capture("generated_1.csv", self.voltage * 20)
        before = sorted(Path(self.directory.name).iterdir())
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")):
            results = main.main(self.config)
        self.assertEqual(len(results["captures"]), 2)
        self.assertIsInstance(results["captures"][0], Capture)
        self.assertIsInstance(results["average_capture"], Capture)
        index = np.argmin(abs(results["average_capture"].frequency_khz - 125))
        self.assertAlmostEqual(abs(results["average_capture"].spectrum[index]), 0)
        self.assertAlmostEqual(results["amplitude_complex_v"][index], 0)
        self.assertAlmostEqual(results["mean_amplitude_v"][index], 0.3)
        self.assertAlmostEqual(results["power_mean_v2"][index], 0.09)
        self.assertAlmostEqual(results["amplitude_rms_v"][index], 0.3)
        self.assertEqual(before, sorted(Path(self.directory.name).iterdir()))

    def test_one_capture_all_amplitude_methods_agree(self):
        self.save_capture("capture_1.csv", self.voltage)
        self.save_capture("capture_2.csv", -self.voltage)
        self.config["averaging"]["N"] = 1
        result = main.main(self.config)
        self.assertEqual(len(result["captures"]), 1)
        amplitude = abs(result["average_capture"].spectrum)
        for name in ("amplitude_complex_v", "mean_amplitude_v", "amplitude_rms_v"):
            np.testing.assert_allclose(result[name], amplitude, atol=1e-12)

    def test_empty_directory(self):
        with self.assertRaisesRegex(ValueError, "No capture"):
            main.main(self.config)

    def test_plot_contains_six_comparison_axes(self):
        self.save_capture("capture_1.csv", self.voltage)
        self.config["plot"]["enabled"] = True
        with patch("main.plt.show") as show, patch("main.plt.close"):
            main.main(self.config)
            figures = [plt.figure(number) for number in plt.get_fignums()]
            self.assertTrue(any(len(figure.axes) == 6 for figure in figures))
        show.assert_called_once()
        plt.close("all")
