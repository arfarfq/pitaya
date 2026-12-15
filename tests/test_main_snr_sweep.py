"""Check configurable cumulative SNR sweeps and the single-axis comparison."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import main
from src.config import DEFAULTS, validate_config
from src.plot import plot_results


class MainSnrSweepTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.config["mode"] = "read"
        self.config["I/O"]["save_data"] = False
        self.config["averaging"].update(N=4, M=[1, 2, 4], snr_sweep=True,
                                         methods=["time", "complex_spectra"])
        plot = self.config["plot"]
        for key, value in plot.items():
            if isinstance(value, bool):
                plot[key] = False
        plot.update(enabled=True, snr_plot=True)
        self.addCleanup(plt.close, "all")

    def captures(self, directory, count=4):
        self.config["I/O"]["read"] = str(Path(directory) / "read")
        self.config["I/O"]["write_directory"] = str(Path(directory) / "build")
        source = Path(self.config["I/O"]["read"])
        source.mkdir()
        time = np.arange(1000) / 1e6
        rng = np.random.default_rng(42)
        for index in range(count):
            voltage = np.cos(2 * np.pi * 105000 * time) + rng.normal(0, 0.1, time.size)
            pd.DataFrame({"time_s": time, "voltage_v": voltage}).to_csv(
                source / f"capture_{index}.csv", index=False)

    def test_sweep_reuses_individual_ffts_and_full_n_results(self):
        plot = main.plot_results
        figures = {}
        received = {}

        def capture_plot(*args, **kwargs):
            received.update(kwargs["snr_n"])
            figures.update(plot(*args, **kwargs))

        with tempfile.TemporaryDirectory() as directory:
            self.captures(directory)
            with (
                patch("main.fft_agg", wraps=main.fft_agg) as fft,
                patch("main.analyse", wraps=main.analyse) as analyse,
                patch("main.plot_results", side_effect=capture_plot),
                patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")),
            ):
                results = main.main(self.config)
            fft.assert_called_once()
            self.assertEqual([len(call.args[0]) for call in analyse.call_args_list], [4, 1, 2])
            self.assertEqual(set(received), {1, 2, 4})
            self.assertEqual(set(results), {"time", "complex_spectra"})
            for name in results:
                self.assertEqual(received[4][name], results[name].snr_db)
            self.assertEqual(set(figures), {"snr_plot"})
            axis = figures["snr_plot"].axes[0]
            self.assertEqual(len(axis.lines), 2)
            self.assertEqual(axis.get_ylabel(), "SNR (dB)")
            for line, name in zip(axis.lines, self.config["averaging"]["methods"]):
                np.testing.assert_array_equal(line.get_xdata(), [1, 2, 4])
                np.testing.assert_allclose(line.get_ydata(), [received[n][name] for n in (1, 2, 4)])
            self.assertFalse(Path(self.config["I/O"]["write_directory"]).exists())

    def test_sweep_disabled_uses_regular_analysis_once(self):
        self.config["averaging"]["snr_sweep"] = False
        with tempfile.TemporaryDirectory() as directory:
            self.captures(directory)
            with patch("main.analyse", wraps=main.analyse) as analyse, patch("main.plot_results") as plot:
                main.main(self.config)
            analyse.assert_called_once()
            self.assertEqual(plot.call_args.kwargs["snr_n"], {})

    def test_full_n_analysis_is_kept_when_n_is_not_a_sweep_point(self):
        self.config["averaging"]["M"] = [1, 2]
        with tempfile.TemporaryDirectory() as directory:
            self.captures(directory)
            with patch("main.analyse", wraps=main.analyse) as analyse, patch("main.plot_results") as plot:
                results = main.main(self.config)
            self.assertEqual([len(call.args[0]) for call in analyse.call_args_list], [4, 1, 2])
            self.assertEqual(set(plot.call_args.kwargs["snr_n"]), {1, 2})
            self.assertEqual(results["time"].time_s.size, 1000)

    def test_insufficient_loaded_captures_fail_before_fft(self):
        self.config["averaging"]["N"] = None
        with tempfile.TemporaryDirectory() as directory:
            self.captures(directory, count=2)
            with patch("main.fft_agg") as fft:
                with self.assertRaisesRegex(ValueError, "requires 4 captures; got 2"):
                    main.main(self.config)
            fft.assert_not_called()

    def test_config_rejects_m_above_n_only_for_enabled_sweeps(self):
        self.config["averaging"]["M"] = [1, 8]
        with self.assertRaisesRegex(ValueError, "averaging.M cannot exceed averaging.N"):
            validate_config(self.config)
        self.config["averaging"]["snr_sweep"] = False
        validate_config(self.config)

    def test_snr_plot_requires_both_flags_and_uses_selected_methods(self):
        values = {4: {"time": 14, "complex_spectra": 13, "power_spectra": 10},
                  1: {"time": 8, "complex_spectra": 7, "power_spectra": 6}}
        with tempfile.TemporaryDirectory() as directory:
            for sweep, plot_flag in ((False, True), (True, False)):
                self.config["averaging"]["snr_sweep"] = sweep
                self.config["plot"]["snr_plot"] = plot_flag
                self.assertEqual(plot_results({}, {}, directory, self.config, snr_n=values), {})
            self.config["averaging"]["snr_sweep"] = True
            self.config["plot"]["snr_plot"] = True
            figures = plot_results({}, {}, directory, self.config, snr_n=values)
            self.assertEqual(len(figures["snr_plot"].axes), 1)
            axis = figures["snr_plot"].axes[0]
            self.assertEqual(len(axis.lines), 2)
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), [1, 4])
            self.assertEqual(axis.get_yscale(), "linear")
            self.assertFalse(any("power" in line.get_label() for line in axis.lines))
            self.config["averaging"]["methods"] = list(DEFAULTS["averaging"]["methods"])
            for entry in values.values():
                entry["amplitude_spectra"] = 9
            figures = plot_results({}, {}, directory, self.config, snr_n=values)
            self.assertEqual(len(figures["snr_plot"].axes), 1)
            self.assertEqual(len(figures["snr_plot"].axes[0].lines), 4)
            self.config["plot"]["enabled"] = False
            self.assertEqual(plot_results({}, {}, directory, self.config, snr_n=values), {})

    def test_snr_png_is_saved_with_the_existing_run_files(self):
        self.config["I/O"]["save_data"] = True
        self.config["plot"]["save"] = True
        with tempfile.TemporaryDirectory() as directory:
            self.captures(directory)
            main.main(self.config)
            run = Path(self.config["I/O"]["write_directory"]) / "Read_1"
            self.assertEqual({path.name for path in run.iterdir()},
                             {"analysis.npz", "results.csv", "config.yaml", "snr_plot.png"})
