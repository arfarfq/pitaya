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
        self.config["mode"] = "read"
        self.config["output"]["directory"] = self.directory.name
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
        # Exact cancellation has undefined SNR; this test checks averaging/I/O.
        with (
            patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")),
            patch("main.DataProcessor.snr_calc", return_value=0.0),
        ):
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

    def test_none_loads_all_files(self):
        self.config["averaging"]["N"] = None
        self.save_capture("capture_1.csv", self.voltage)
        self.save_capture("capture_2.csv", self.voltage)
        self.assertEqual(len(main.main(self.config)["captures"]), 2)

    def test_rejects_mismatched_time_grids(self):
        self.save_capture("capture_1.csv", self.voltage)
        for time in (self.time + 1e-6, self.time * 2, self.time[:-1]):
            self.save_capture("capture_2.csv", self.voltage[:len(time)], time)
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "matching time grids"):
                main.main(self.config)

    def test_recording_requires_positive_integer_count_before_io(self):
        for mode in ("record", "dummy"):
            self.config["mode"] = mode
            for count in (None, 0, -1, 1.5, True):
                self.config["averaging"]["N"] = count
                with self.subTest(mode=mode, count=count), patch("main.RecordTransient") as experiment:
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        main.main(self.config)
                    experiment.assert_not_called()

    def test_invalid_mode_is_rejected_before_io(self):
        for mode in ("unknown", None, True, {"record": False, "dummy": True}):
            self.config["mode"] = mode
            with self.subTest(mode=mode), patch("main.RecordTransient") as experiment:
                with patch("main.pd.read_csv") as read_csv:
                    with self.assertRaisesRegex(ValueError, "mode must be"):
                        main.main(self.config)
                    experiment.assert_not_called()
                    read_csv.assert_not_called()

    def test_recording_reuses_generator_and_saves_without_overwriting(self):
        self.config["mode"] = "dummy"
        self.config["output"]["save_data"] = True
        self.config["averaging"]["N"] = 2
        self.config["noise"].update(enabled=True, seed=42)
        self.save_capture("capture_1.csv", self.voltage)
        existing = (Path(self.directory.name) / "capture_1.csv").read_bytes()
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")):
            results = main.main(self.config)
        self.assertFalse(np.array_equal(results["captures"][0].voltage_v,
                                       results["captures"][1].voltage_v))
        self.assertEqual((Path(self.directory.name) / "capture_1.csv").read_bytes(), existing)
        for index, capture in results["captures"].items():
            saved = pd.read_csv(Path(self.directory.name) / f"capture_{index + 2}.csv")
            np.testing.assert_allclose(saved["voltage_v"], capture.voltage_v)

    def test_hardware_recording_processes_returned_captures_without_saving(self):
        self.config["mode"] = "record"
        self.config["output"]["save_data"] = False
        self.config["averaging"]["N"] = 2
        with (
            patch.object(main.RecordTransient, "upload_signal") as upload,
            patch("main.DataProcessor.snr_calc", return_value=0.0),
            patch.object(main.RecordTransient, "capture_signal",
                         side_effect=[(self.time, self.voltage), (self.time, -self.voltage)]) as capture,
        ):
            results = main.main(self.config)
        self.assertEqual(upload.call_count, 2)
        self.assertEqual(capture.call_count, 2)
        np.testing.assert_allclose(results["amplitude_complex_v"], 0, atol=1e-12)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_plot_contains_six_comparison_axes(self):
        self.save_capture("capture_1.csv", self.voltage)
        self.config["plot"]["enabled"] = True
        with patch("main.plt.show") as show:
            main.main(self.config)
        show.assert_called_once()
        self.assertEqual(len(plt.gcf().axes), 6)
        plt.close("all")
