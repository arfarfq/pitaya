"""Verify complete NPZ exports, including complex arrays and optional results."""

from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import main
from src.config import DEFAULTS
from src.data_processor import Capture
from src.save_data import save_data


class SaveDataTests(unittest.TestCase):
    def setUp(self):
        self.captures = {
            7: Capture([0, 1e-6, 2e-6], [0.1, -0.2, 0.3],
                       frequency_khz=np.array([0, 105, 210]),
                       spectrum=np.array([0, 1 + 2j, 0.5j])),
            "second": Capture([0, 1e-6], [0.2, -0.1]),
        }
        self.results = {
            "time": Capture([0, 1e-6, 2e-6], [0.1, -0.2, 0.3]),
            "complex_spectra": Capture(),
            "amplitude_spectra": Capture(),
            "power_spectra": Capture(),
        }
        for capture in self.results.values():
            capture.frequency_khz = np.array([0, 105, 210])
            capture.spectrum = np.array([0, 2 + 3j, 0.5j])
            capture.amplitude_v = abs(capture.spectrum)
            capture.snr_db = 20.0
            capture.noise_floor_v = 0.01
            capture.fwhm = 0.5
            capture.fundamental_khz = 105.0
            capture.harmonics = [{"order": 2, "frequency_khz": 210.0, "amplitude": 0.5}]
        self.results["complex_spectra"].harmonics = []
        self.results["amplitude_spectra"].spectrum = self.results["amplitude_spectra"].amplitude_v
        power = self.results["power_spectra"]
        power.spectrum = power.amplitude_v
        power.power_v2 = power.amplitude_v ** 2
        power.snr_db = np.inf
        power.fwhm = np.nan

    def test_saves_every_capture_field_without_pickle(self):
        config = deepcopy(DEFAULTS)
        config["I/O"]["write_directory"] = Path("outputs/test")
        config["noise"]["seed"] = np.int64(42)
        with tempfile.TemporaryDirectory() as directory:
            path = save_data(self.results, self.captures, Path(directory) / "nested", config=config)
            self.assertEqual(path.name, "analysis_1.npz")
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata_json"].item())
                self.assertEqual(metadata["format_version"], 1)
                self.assertEqual(metadata["capture_keys"], [7, "second"])
                self.assertEqual(metadata["result_names"], list(self.results))
                self.assertEqual(metadata["config"]["noise"]["seed"], 42)
                self.assertEqual(metadata["config"]["I/O"]["write_directory"], "outputs/test")
                self.assertEqual(metadata["units"]["fwhm"], "kHz")
                self.assertTrue(all(not archive[key].dtype.hasobject for key in archive.files))
                groups = (("captures", enumerate(self.captures.values())),
                          ("results", self.results.items()))
                for group, items in groups:
                    for name, capture in items:
                        for field in fields(Capture):
                            key = f"{group}/{name}/{field.name}"
                            value = getattr(capture, field.name)
                            with self.subTest(key=key):
                                if value is None:
                                    self.assertNotIn(key, archive.files)
                                    self.assertIn(key, metadata["none_fields"])
                                elif field.name == "harmonics":
                                    self.assertEqual(archive[key].dtype.names,
                                                     ("order", "frequency_khz", "amplitude"))
                                    self.assertEqual(len(archive[key]), len(value))
                                    for row, harmonic in zip(archive[key], value):
                                        for column in archive[key].dtype.names:
                                            self.assertEqual(row[column], harmonic[column])
                                else:
                                    np.testing.assert_array_equal(archive[key], value)

    def test_repeated_saves_preserve_earlier_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            first = save_data(self.results, self.captures, directory)
            before = first.read_bytes()
            self.results["time"].snr_db = 35.0
            second = save_data(self.results, self.captures, directory)
            self.assertEqual(second.name, "analysis_2.npz")
            self.assertEqual(first.read_bytes(), before)
            with np.load(second, allow_pickle=False) as archive:
                self.assertEqual(archive["results/time/snr_db"].item(), 35.0)
                self.assertIsNone(json.loads(archive["metadata_json"].item())["config"])

    def test_rejects_object_arrays_before_creating_output(self):
        self.captures[7].spectrum = np.array([{"invalid": True}], dtype=object)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "output"
            with self.assertRaisesRegex(ValueError, "cannot be saved as an object array"):
                save_data(self.results, self.captures, destination)
            self.assertFalse(destination.exists())

    def test_failed_write_removes_only_the_new_incomplete_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            first = save_data(self.results, self.captures, directory)
            before = first.read_bytes()
            with patch("src.save_data.np.savez_compressed", side_effect=OSError("Write failed")):
                with self.assertRaisesRegex(OSError, "Write failed"):
                    save_data(self.results, self.captures, directory)
            self.assertEqual(list(Path(directory).iterdir()), [first])
            self.assertEqual(first.read_bytes(), before)

    def test_main_exports_captures_results_and_config_before_plotting(self):
        config = deepcopy(DEFAULTS)
        config["mode"] = "read"
        config["averaging"]["N"] = 2
        config["I/O"]["save_data"] = True
        config["plot"]["enabled"] = True
        time = np.arange(2000) / 1e6
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            read_directory = Path(directory) / "read"
            read_directory.mkdir()
            write_directory = Path(directory) / "build"
            config["I/O"]["read"] = str(read_directory)
            config["I/O"]["write_directory"] = str(write_directory)
            inputs = {}
            for index in range(2):
                voltage = np.cos(2 * np.pi * 105000 * time) + rng.normal(0, 0.01, time.size)
                path = read_directory / f"capture_{index}.csv"
                pd.DataFrame({"time_s": time, "voltage_v": voltage}).to_csv(path, index=False)
                inputs[path] = path.read_bytes()

            def plot(results, captures, plot_write_directory, config):
                self.assertEqual(plot_write_directory, write_directory)
                archives = list(write_directory.glob("analysis_*.npz"))
                self.assertEqual(len(archives), 1)
                with np.load(archives[0], allow_pickle=False) as archive:
                    for index, capture in captures.items():
                        np.testing.assert_array_equal(archive[f"captures/{index}/voltage_v"],
                                                      capture.voltage_v)
                        np.testing.assert_array_equal(archive[f"captures/{index}/spectrum"],
                                                      capture.spectrum)
                    for name, capture in results.items():
                        np.testing.assert_array_equal(archive[f"results/{name}/spectrum"],
                                                      capture.spectrum)
                        self.assertEqual(archive[f"results/{name}/snr_db"].item(), capture.snr_db)
                    self.assertEqual(json.loads(archive["metadata_json"].item())["config"], config)

            with (
                patch("main.plot_results", side_effect=plot) as plotting,
                patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")),
            ):
                results = main.main(config)
            plotting.assert_called_once()
            self.assertEqual(len(results), 4)
            self.assertEqual(set(read_directory.iterdir()), set(inputs))
            for path, before in inputs.items():
                self.assertEqual(path.read_bytes(), before)
