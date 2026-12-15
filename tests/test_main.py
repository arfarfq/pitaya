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
        self.config["averaging"]["snr_sweep"] = False
        self.config["mode"] = "read"
        self.config["I/O"]["read"] = self.directory.name
        self.config["I/O"]["write_directory"] = str(Path(self.directory.name) / "build")
        self.config["I/O"]["save_data"] = False
        self.config["plot"]["enabled"] = False
        self.config["plot"]["save"] = False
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
            patch("main.DataProcessor.peak_fwhm"),
            patch("main.fft_agg", wraps=main.fft_agg) as fft,
        ):
            results = main.main(self.config)
        self.assertEqual(len(fft.call_args.args[0]), 2)
        self.assertIsInstance(results["time"], Capture)
        index = np.argmin(abs(results["time"].frequency_khz - 125))
        self.assertAlmostEqual(abs(results["time"].spectrum[index]), 0)
        self.assertAlmostEqual(results["complex_spectra"].amplitude_v[index], 0)
        self.assertAlmostEqual(results["amplitude_spectra"].amplitude_v[index], 0.3)
        self.assertAlmostEqual(results["power_spectra"].power_v2[index], 0.09)
        self.assertAlmostEqual(results["power_spectra"].amplitude_v[index], 0.3)
        self.assertEqual(before, sorted(Path(self.directory.name).iterdir()))

    def test_one_capture_all_amplitude_methods_agree(self):
        self.save_capture("capture_1.csv", self.voltage)
        self.save_capture("capture_2.csv", -self.voltage)
        self.config["averaging"]["N"] = 1
        with patch("main.pd.read_csv", wraps=pd.read_csv) as read:
            result = main.main(self.config)
        self.assertEqual(read.call_count, 1)
        amplitude = abs(result["time"].spectrum)
        self.assertTrue(all(isinstance(capture, Capture) for capture in result.values()))
        self.assertIs(result["power_spectra"].spectrum, result["power_spectra"].amplitude_v)
        for capture in result.values():
            np.testing.assert_allclose(capture.amplitude_v, amplitude, atol=1e-12)

    def test_empty_directory(self):
        with self.assertRaisesRegex(ValueError, "No capture"):
            main.main(self.config)

    def test_none_loads_all_files(self):
        self.config["averaging"]["N"] = None
        self.save_capture("capture_1.csv", self.voltage)
        self.save_capture("capture_2.csv", self.voltage)
        with patch("main.pd.read_csv", wraps=pd.read_csv) as read:
            main.main(self.config)
        self.assertEqual(read.call_count, 2)

    def test_rejects_mismatched_time_grids(self):
        self.save_capture("capture_1.csv", self.voltage)
        for time in (self.time + 1e-6, self.time * 2, self.time[:-1]):
            self.save_capture("capture_2.csv", self.voltage[:len(time)], time)
            with self.subTest(time=time), self.assertRaisesRegex(ValueError, "matching time grids"):
                main.main(self.config)

    def test_recording_requires_positive_integer_count_before_io(self):
        for mode in ("record", "dummy", "experimental"):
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
        self.config["I/O"]["save_data"] = True
        self.config["averaging"]["N"] = 2
        self.config["noise"].update(enabled=True, seed=42)
        self.save_capture("capture_1.csv", self.voltage)
        existing = (Path(self.directory.name) / "capture_1.csv").read_bytes()
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")):
            main.main(self.config)
        run = Path(self.config["I/O"]["write_directory"]) / "Dummy_1"
        captures = [np.loadtxt(path, delimiter=",", skiprows=1)
                    for path in main.saved_capture_paths(run / "captures")]
        self.assertEqual(len(captures), 2)
        self.assertFalse(np.array_equal(captures[0][:, 1], captures[1][:, 1]))
        self.assertEqual((Path(self.directory.name) / "capture_1.csv").read_bytes(), existing)
        archives = list(Path(self.config["I/O"]["write_directory"]).glob("Dummy_*/analysis.npz"))
        self.assertEqual(len(archives), 1)
        self.assertEqual(len(list(Path(self.directory.name).glob("capture_*.csv"))), 1)
        with np.load(archives[0], allow_pickle=False) as saved:
            for index, samples in enumerate(captures):
                np.testing.assert_array_equal(saved[f"captures/{index}/voltage_v"], samples[:, 1])

    def test_timeout_preserves_completed_experimental_capture_for_replay(self):
        self.config["mode"] = "experimental"
        self.config["I/O"]["save_data"] = True
        self.config["averaging"]["N"] = 2
        run = Path(self.config["I/O"]["write_directory"]) / "Exp_1"
        def acquisitions():
            yield self.time, self.voltage
            self.assertTrue((run / "config.yaml").is_file())
            self.assertTrue((run / "captures/capture_1.csv").is_file())
            raise TimeoutError("second trigger")
        with patch.object(main.RecordTransient, "run", side_effect=acquisitions()):
            with self.assertRaisesRegex(TimeoutError, "second trigger"):
                main.main(self.config)
        self.assertEqual(len(main.saved_capture_paths(run / "captures")), 1)
        self.config["mode"] = "read"
        self.config["I/O"].update(read=str(run / "captures"), save_data=False)
        results = main.main(self.config)
        np.testing.assert_allclose(results["time"].voltage_v, self.voltage, atol=1e-15)

    def test_analysis_failure_preserves_all_raw_captures(self):
        self.config["mode"] = "record"
        self.config["I/O"]["save_data"] = True
        self.config["averaging"]["N"] = 2
        with patch.object(main.RecordTransient, "run", return_value=(self.time, self.voltage)):
            with patch("main.analyse", side_effect=ValueError("analysis failed")):
                with self.assertRaisesRegex(ValueError, "analysis failed"):
                    main.main(self.config)
        run = Path(self.config["I/O"]["write_directory"]) / "Record_1"
        self.assertEqual(len(main.saved_capture_paths(run / "captures")), 2)
        self.assertFalse((run / "analysis.npz").exists())

    def test_hardware_recording_processes_returned_captures_without_saving(self):
        self.config["mode"] = "record"
        self.config["I/O"]["save_data"] = False
        self.config["averaging"]["N"] = 2
        with (
            patch.object(main.RecordTransient, "upload_signal") as upload,
            patch("main.DataProcessor.snr_calc", return_value=0.0),
            patch("main.DataProcessor.peak_fwhm"),
            patch.object(main.RecordTransient, "capture_signal",
                         side_effect=[(self.time, self.voltage), (self.time, -self.voltage)]) as capture,
        ):
            results = main.main(self.config)
        self.assertEqual(upload.call_count, 2)
        self.assertEqual(capture.call_count, 2)
        np.testing.assert_allclose(results["complex_spectra"].amplitude_v, 0, atol=1e-12)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_plot_opens_all_enabled_figures(self):
        self.save_capture("capture_1.csv", self.voltage)
        self.config["plot"]["enabled"] = True
        plt.close("all")
        with patch("src.plot.plt.show") as show:
            main.main(self.config)
        show.assert_called_once()
        self.assertEqual(len(plt.get_fignums()), 11)
        plt.close("all")

    def test_all_methods_report_width_and_harmonics_from_linear_amplitudes(self):
        time = np.arange(4000) / 1e6
        for i, (scale, phase) in enumerate(((1, 0), (2, np.pi / 2))):
            voltage = scale * (np.cos(2 * np.pi * 105000 * time + phase)
                               + 0.2 * np.cos(2 * np.pi * 315000 * time + phase))
            self.save_capture(f'capture_{i + 1}.csv', voltage, time=time)
        results = main.main(self.config)
        scales = {'time': np.sqrt(5) / 2, 'complex_spectra': np.sqrt(5) / 2,
                  'amplitude_spectra': 1.5, 'power_spectra': np.sqrt(2.5)}
        for method, scale in scales.items():
            with self.subTest(method=method):
                capture = results[method]
                self.assertAlmostEqual(capture.fwhm, 0.25)
                self.assertAlmostEqual(capture.fundamental_khz, 105)
                self.assertTrue(np.isfinite(capture.snr_db))
                harmonics = capture.harmonics
                self.assertEqual(len(harmonics), 1)
                self.assertEqual(harmonics[0]['order'], 3)
                self.assertAlmostEqual(harmonics[0]['frequency_khz'], 315)
                self.assertAlmostEqual(harmonics[0]['amplitude'], 0.2 * scale)

    def test_cancellation_reports_unavailable_width_without_stopping_other_methods(self):
        time = np.arange(4000) / 1e6
        voltage = np.cos(2 * np.pi * 105000 * time)
        self.save_capture('capture_1.csv', voltage, time=time)
        self.save_capture('capture_2.csv', -voltage, time=time)
        with patch('main.DataProcessor.snr_calc', return_value=0):
            results = main.main(self.config)
        for method in ('time', 'complex_spectra'):
            self.assertIsNone(results[method].fwhm)
            self.assertIsNone(results[method].fundamental_khz)
            self.assertEqual(results[method].harmonics, [])
        for method in ('amplitude_spectra', 'power_spectra'):
            self.assertAlmostEqual(results[method].fwhm, 0.25)
            self.assertAlmostEqual(results[method].fundamental_khz, 105)
