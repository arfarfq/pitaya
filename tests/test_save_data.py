"""Verify complete NPZ exports, including complex arrays and optional results."""

from copy import deepcopy
import csv
from dataclasses import fields
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import yaml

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
        config["mode"] = "dummy"
        config["I/O"]["write_directory"] = Path("outputs/test")
        config["noise"]["seed"] = np.int64(42)
        with tempfile.TemporaryDirectory() as directory:
            run = save_data(self.results, self.captures, Path(directory) / "nested", config=config)
            self.assertEqual(run.name, "Dummy_1")
            self.assertEqual({path.name for path in run.iterdir()},
                             {"analysis.npz", "results.csv", "config.yaml"})
            path = run / "analysis.npz"
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata_json"].item())
                self.assertEqual(metadata["format_version"], 1)
                self.assertEqual(metadata["capture_keys"], [7, "second"])
                self.assertEqual(metadata["result_names"], list(self.results))
                self.assertEqual(metadata["config"]["noise"]["seed"], 42)
                self.assertEqual(metadata["config"]["I/O"]["write_directory"], "outputs/test")
                self.assertEqual(yaml.safe_load((run / "config.yaml").read_text()), metadata["config"])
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

    def test_modes_get_independent_run_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            for index in (1, 2):
                for mode, prefix in (("record", "Record"), ("dummy", "Dummy"),
                                     ("experimental", "Exp"), ("read", "Read")):
                    config = dict(DEFAULTS, mode=mode)
                    run = save_data({}, {}, directory, config=config, save_npz=False)
                    self.assertEqual(run.name, f"{prefix}_{index}")

    def test_repeated_saves_preserve_earlier_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "analysis_1.npz"
            legacy.write_bytes(b"Existing standalone archive")
            first = save_data(self.results, self.captures, directory)
            before = {path.name: path.read_bytes() for path in first.iterdir()}
            self.results["time"].snr_db = 35.0
            second = save_data(self.results, self.captures, directory)
            self.assertEqual(second.name, first.name.removesuffix("_1") + "_2")
            self.assertEqual(legacy.read_bytes(), b"Existing standalone archive")
            self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, before)
            with np.load(second / "analysis.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["results/time/snr_db"].item(), 35.0)
                self.assertEqual(json.loads(archive["metadata_json"].item())["config"], DEFAULTS)

    def test_csv_contains_selected_method_metrics_and_full_harmonics_without_arrays(self):
        self.results["time"].noise_floor_v = None
        self.results["time"].harmonics = None
        with tempfile.TemporaryDirectory() as directory:
            run = save_data(self.results, self.captures, directory)
            with (run / "results.csv").open(newline="", encoding="utf-8") as summary:
                reader = csv.DictReader(summary)
                rows = list(reader)
                self.assertEqual(set(reader.fieldnames), {
                    "method", "n_captures", "snr_db", "noise_floor_v", "fwhm_khz",
                    "fundamental_khz", "harmonic_count", "harmonics",
                })
            self.assertEqual(len(rows), len(self.results))
            for row in rows:
                result = self.results[row["method"]]
                self.assertEqual(int(row["n_captures"]), len(self.captures))
                for column, field in (("snr_db", "snr_db"), ("noise_floor_v", "noise_floor_v"),
                                      ("fwhm_khz", "fwhm"), ("fundamental_khz", "fundamental_khz")):
                    value = getattr(result, field)
                    if value is None:
                        self.assertEqual(row[column], "")
                    else:
                        np.testing.assert_equal(float(row[column]), value)
                self.assertEqual(json.loads(row["harmonics"]), result.harmonics)
                if result.harmonics is None:
                    self.assertEqual(row["harmonic_count"], "")
                else:
                    self.assertEqual(int(row["harmonic_count"]), len(result.harmonics))

    def test_empty_results_write_a_header_only_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            run = save_data({}, self.captures, directory)
            with (run / "results.csv").open(newline="", encoding="utf-8") as summary:
                reader = csv.DictReader(summary)
                self.assertEqual(list(reader), [])
                self.assertIn("snr_db", reader.fieldnames)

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
            before = {path.name: path.read_bytes() for path in first.iterdir()}
            with patch("src.save_data.np.savez_compressed", side_effect=OSError("Write failed")):
                with self.assertRaisesRegex(OSError, "Write failed"):
                    save_data(self.results, self.captures, directory)
            self.assertEqual(list(Path(directory).iterdir()), [first])
            self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, before)

    def test_main_exports_captures_results_and_config_before_plotting(self):
        config = deepcopy(DEFAULTS)
        config["mode"] = "read"
        config["averaging"]["N"] = 2
        config["averaging"]["snr_sweep"] = False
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

            def plot(results, captures, plot_write_directory, config, *, snr_n=None):
                self.assertEqual(plot_write_directory, write_directory / "Read_1")
                self.assertTrue((plot_write_directory / "results.csv").is_file())
                self.assertTrue((plot_write_directory / "config.yaml").is_file())
                archives = list(plot_write_directory.glob("analysis.npz"))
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

    def prepare_run(self, directory, *, save_npz=True, save_plots=True):
        root = Path(directory)
        read_directory = root / "read"
        read_directory.mkdir()
        config = deepcopy(DEFAULTS)
        config["mode"] = "read"
        config["averaging"].update(N=2, methods=["complex_spectra"], snr_sweep=False)
        config["I/O"].update(read=str(read_directory), write_directory=str(root / "build"),
                             save_data=save_npz)
        config["plot"].update(enabled=True, show=False, save=save_plots,
                              single_signal=False, method_b=True, method_b_log=False)
        time = np.arange(2000) / 1e6
        rng = np.random.default_rng(42)
        for index in range(2):
            voltage = np.cos(2 * np.pi * 105000 * time) + rng.normal(0, 0.01, time.size)
            pd.DataFrame({"time_s": time, "voltage_v": voltage}).to_csv(
                read_directory / f"capture_{index}.csv", index=False)
        return config, root / "build"

    def test_main_keeps_npz_csv_config_and_png_in_the_same_new_run_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            config, output = self.prepare_run(directory)
            with patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")):
                main.main(config)
                first = output / "Read_1"
                before = {path.name: path.read_bytes() for path in first.iterdir()}
                main.main(config)
            expected = {"analysis.npz", "results.csv", "config.yaml", "method_b.png"}
            self.assertEqual(set(before), expected)
            self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, before)
            self.assertEqual({path.name for path in (output / "Read_2").iterdir()}, expected)
            self.assertEqual({path.name for path in output.iterdir()}, {"Read_1", "Read_2"})
            self.assertEqual(yaml.safe_load((first / "config.yaml").read_text()), config)
            summary = pd.read_csv(first / "results.csv")
            self.assertEqual(summary["method"].tolist(), ["complex_spectra"])
            self.assertEqual(summary["n_captures"].tolist(), [2])

    def test_main_respects_npz_and_plot_saving_switches(self):
        for save_npz, save_plots in ((True, False), (False, True), (False, False)):
            with self.subTest(save_npz=save_npz, save_plots=save_plots), tempfile.TemporaryDirectory() as directory:
                config, output = self.prepare_run(directory, save_npz=save_npz, save_plots=save_plots)
                main.main(config)
                if not save_npz and not save_plots:
                    self.assertFalse(output.exists())
                    continue
                expected = {"results.csv", "config.yaml"}
                if save_npz:
                    expected.add("analysis.npz")
                if save_plots:
                    expected.add("method_b.png")
                self.assertEqual({path.name for path in (output / "Read_1").iterdir()}, expected)
