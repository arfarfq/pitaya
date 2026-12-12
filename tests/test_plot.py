"""Check plot selection, plotted physical quantities, log axes, and PNG exports."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import matplotlib.pyplot as plt
import numpy as np

from src.config import DEFAULTS, validate_config
from src.data_processor import Capture
from src.plot import plot_results


PLOT_SWITCHES = (
    "single_signal", "average_signal", "single_vs_average",
    "method_a", "method_b", "method_c", "method_d",
    "method_a_log", "method_b_log", "method_c_log", "method_d_log",
)


class PlotTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.settings = self.config["plot"]
        self.settings.update(enabled=True, show=False, save=False, figsize=[6, 3])
        time = np.arange(4) * 1e-6
        frequency = np.array([0, 105, 210])
        self.captures = {"first": Capture(time, [0, 0.4, 0, -0.4]),
                         "second": Capture(time, [0, 0.2, 0, -0.2])}
        self.results = {
            "time": Capture(time, [0, 0.3, 0, -0.3], frequency_khz=frequency,
                            spectrum=np.array([0, 2j, 0.5j])),
            "complex_spectra": Capture(frequency_khz=frequency, spectrum=np.array([0, 1 + 1j, 0.25j])),
            "amplitude_spectra": Capture(frequency_khz=frequency, spectrum=np.array([0, 2, 0.4])),
            "power_spectra": Capture(frequency_khz=frequency, spectrum=np.sqrt([0, 5, 0.25]),
                                     power_v2=np.array([0, 5, 0.25])),
        }
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.destination = Path(self.directory.name) / "build"
        self.addCleanup(plt.close, "all")

    def only(self, *names):
        for name in PLOT_SWITCHES:
            self.settings[name] = name in names

    def test_each_plot_can_be_toggled_independently(self):
        for name in PLOT_SWITCHES:
            with self.subTest(plot=name):
                self.only(name)
                validate_config(self.config)
                figures = plot_results(self.results, self.captures, self.destination, self.config)
                self.assertEqual(set(figures), {name})
                self.assertEqual(len(figures[name].axes), 1)
        self.assertFalse(self.destination.exists())
        self.assertEqual(plt.get_fignums(), [])

    def test_only_selected_averaging_methods_are_plotted(self):
        cases = {
            "time": {"single_signal", "average_signal", "single_vs_average", "method_a", "method_a_log"},
            "complex_spectra": {"single_signal", "method_b", "method_b_log"},
            "amplitude_spectra": {"single_signal", "method_c", "method_c_log"},
            "power_spectra": {"single_signal", "method_d", "method_d_log"},
        }
        for selected, expected in cases.items():
            with self.subTest(method=selected):
                self.config["averaging"]["methods"] = [selected]
                validate_config(self.config)
                results = {selected: self.results[selected]}
                figures = plot_results(results, self.captures, self.destination, self.config)
                self.assertEqual(set(figures), expected)

    def test_method_selection_and_plot_switch_must_both_be_enabled(self):
        self.config["averaging"]["methods"] = ["complex_spectra"]
        self.only("method_a", "method_a_log", "method_b_log", "method_c", "method_d")
        figures = plot_results(self.results, self.captures, self.destination, self.config)
        self.assertEqual(set(figures), {"method_b_log"})

    def test_empty_method_list_keeps_only_the_single_capture_plot(self):
        self.config["averaging"]["methods"] = []
        validate_config(self.config)
        figures = plot_results({}, self.captures, self.destination, self.config)
        self.assertEqual(set(figures), {"single_signal"})
        self.only("method_b", "method_b_log")
        self.settings.update(save=True, show=True)
        with patch("src.plot.plt.show") as show:
            self.assertEqual(plot_results({}, self.captures, self.destination, self.config), {})
        show.assert_not_called()
        self.assertFalse(self.destination.exists())

    def test_missing_results_are_not_accessed_even_when_selected(self):
        self.settings["single_signal"] = False
        results = {"power_spectra": self.results["power_spectra"]}
        figures = plot_results(results, self.captures, self.destination, self.config)
        self.assertEqual(set(figures), {"method_d", "method_d_log"})

    def test_time_spectrum_and_power_units_and_values(self):
        figures = plot_results(self.results, self.captures, self.destination, self.config)
        self.assertEqual(set(figures), set(PLOT_SWITCHES))
        single = figures["single_signal"].axes[0].lines[0]
        np.testing.assert_array_equal(single.get_xdata(), self.captures["first"].time_s * 1000)
        np.testing.assert_array_equal(single.get_ydata(), self.captures["first"].voltage_v)
        overlay = figures["single_vs_average"].axes[0]
        self.assertEqual(len(overlay.lines), 2)
        np.testing.assert_array_equal(overlay.lines[1].get_ydata(), self.results["time"].voltage_v)
        for method, result_name in zip("abcd", self.results):
            result = self.results[result_name]
            expected = result.power_v2 if method == "d" else abs(result.spectrum)
            linear = figures[f"method_{method}"].axes[0]
            log = figures[f"method_{method}_log"].axes[0]
            np.testing.assert_array_equal(linear.lines[0].get_xdata(), result.frequency_khz)
            np.testing.assert_array_equal(linear.lines[0].get_ydata(), expected)
            self.assertEqual(linear.get_yscale(), "linear")
            self.assertEqual(log.get_yscale(), "log")
            self.assertEqual(log.get_xscale(), "linear")
            np.testing.assert_allclose(log.lines[0].get_ydata()[1:], expected[1:])
            self.assertTrue(np.ma.getmaskarray(log.lines[0].get_ydata())[0])
        self.assertEqual(figures["method_d"].axes[0].get_ylabel(), "Squared amplitude (V²)")
        np.testing.assert_array_equal(self.results["power_spectra"].power_v2, [0, 5, 0.25])
        np.testing.assert_array_equal(self.results["time"].spectrum, [0, 2j, 0.5j])
        np.testing.assert_allclose(figures["method_a"].get_size_inches(), self.settings["figsize"])

    def test_disabled_plots_create_no_figures_files_or_windows(self):
        self.settings.update(enabled=False, save=True, show=True)
        with patch("src.plot.plt.subplots") as subplots, patch("src.plot.plt.show") as show:
            self.assertEqual(plot_results({}, {}, self.destination, self.config), {})
            self.settings["enabled"] = True
            self.only()
            self.assertEqual(plot_results({}, {}, self.destination, self.config), {})
        subplots.assert_not_called()
        show.assert_not_called()
        self.assertFalse(self.destination.exists())

    def test_zero_spectra_do_not_invent_values_for_log_plots(self):
        self.only("method_a_log", "method_d_log")
        self.results["time"].spectrum[:] = 0
        self.results["power_spectra"].power_v2[:] = 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            figures = plot_results(self.results, self.captures, self.destination, self.config)
            for figure in figures.values():
                figure.canvas.draw()
                axis = figure.axes[0]
                self.assertTrue(np.ma.getmaskarray(axis.lines[0].get_ydata()).all())
                self.assertIn("No positive values", axis.texts[0].get_text())
        self.assertFalse(any("no positive values" in str(warning.message).lower() for warning in caught))

    def test_saves_selected_pngs_without_overwriting_earlier_plots(self):
        self.only("single_vs_average", "method_a_log", "method_d")
        self.settings["save"] = True
        with patch("src.plot.plt.show") as show:
            plot_results(self.results, self.captures, self.destination, self.config)
            first = self.destination / "plots_1"
            before = {path.name: path.read_bytes() for path in first.iterdir()}
            self.assertEqual(set(before), {f"{name}.png" for name in PLOT_SWITCHES if self.settings[name]})
            self.assertTrue(all(len(value) > 0 for value in before.values()))
            plot_results(self.results, self.captures, self.destination, self.config)
        show.assert_not_called()
        self.assertEqual(before, {path.name: path.read_bytes() for path in first.iterdir()})
        self.assertEqual({path.name for path in (self.destination / "plots_2").iterdir()}, set(before))
        self.assertEqual(plt.get_fignums(), [])

    def test_show_opens_enabled_figures_once(self):
        self.only("single_signal", "method_b_log")
        self.settings["show"] = True
        with patch("src.plot.plt.show") as show:
            figures = plot_results(self.results, self.captures, self.destination, self.config)
        show.assert_called_once_with()
        self.assertEqual(len(figures), 2)
        self.assertEqual(len(plt.get_fignums()), 2)
        self.assertFalse(self.destination.exists())
