from copy import deepcopy
import unittest
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
from unittest.mock import patch

import numpy as np

import main


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(main.DEFAULTS)

    def run_signal(self, rng=None):
        if rng is None:
            rng = np.random.default_rng(self.config["noise"]["seed"])
        return main.RecordTransient(self.config, rng=rng).run()

    def test_dummy_uses_settings_and_skips_all_hardware(self):
        self.config["mode"]["dummy"] = True
        self.config["noise"]["enabled"] = False
        self.config["waveform"].update(fundamental_hz=50_000, phase_rad=np.pi / 2, amplitude_v=0.4)
        with (
            patch.object(main.RecordTransient, "upload_signal") as upload,
            patch.object(main.RecordTransient, "capture_signal") as capture,
            patch("socket.create_connection", side_effect=AssertionError("Unexpected network")),
        ):
            times, volts = self.run_signal()
        self.assertEqual(times.size, 16384)
        self.assertAlmostEqual(volts[0], 0.4)
        expected = 0.4 * np.exp(-times / self.config["waveform"]["decay_time_s"]) * (2 / np.pi) * np.arcsin(
            np.sin(2 * np.pi * 50_000 * times + np.pi / 2))
        np.testing.assert_allclose(volts, expected, atol=1e-12)
        upload.assert_not_called()
        capture.assert_not_called()

    def test_main_passes_config_and_uploads_before_capture(self):
        self.config["mode"]["dummy"] = False
        self.config["connection"].update(host="test-board", port=5001, socket_timeout_s=7)
        self.config["acquisition"].update(decimation=128, pre_trigger_s=0.002)
        samples = np.zeros(16384)
        capture = (np.arange(3), np.zeros(3))
        order = []
        with (
            patch.object(main.RecordTransient, "prepare_signal", return_value=(None, samples)),
            patch.object(main.RecordTransient, "upload_signal", autospec=True,
                         side_effect=lambda *a: order.append("upload")) as upload,
            patch.object(main.RecordTransient, "capture_signal", autospec=True,
                         side_effect=lambda *a: order.append("capture") or capture) as receive,
        ):
            self.assertIs(self.run_signal(), capture)
        self.assertEqual(order, ["upload", "capture"])
        instance = upload.call_args.args[0]
        self.assertIs(receive.call_args.args[0], instance)
        self.assertIs(upload.call_args.args[1], samples)
        self.assertEqual(instance.config, self.config)

    def test_reusing_generator_produces_fresh_reproducible_noise(self):
        self.config["mode"]["dummy"] = True
        self.config["noise"]["enabled"] = True
        rng = np.random.default_rng(42)
        first = self.run_signal(rng)[1]
        second = self.run_signal(rng)[1]
        repeated = self.run_signal(np.random.default_rng(42))[1]
        np.testing.assert_array_equal(first, repeated)
        self.assertFalse(np.array_equal(first, second))

    def test_protocol_duration_is_checked_before_hardware(self):
        self.config["waveform"]["duration_s"] = 0.1
        with patch.object(main.RecordTransient, "upload_signal") as upload:
            with self.assertRaises(ValueError):
                self.run_signal()
        upload.assert_not_called()

    def test_main_uses_class_to_save_and_plot(self):
        self.config["output"]["save_data"] = True
        self.config["plot"].update(enabled=True, linewidth=1.2)
        times, volts = np.arange(3), np.array([0.1, 0.2, 0.3])
        with tempfile.TemporaryDirectory() as directory:
            self.config["output"]["directory"] = directory
            with (
                patch.object(main.RecordTransient, "run", return_value=(times, volts)),
                patch("src.transient.plt.show"),
            ):
                main.main(self.config)
            paths = list(Path(directory).glob("capture_*.csv"))
            self.assertEqual(len(paths), 1)
            np.testing.assert_array_equal(np.loadtxt(paths[0], delimiter=",", skiprows=1),
                                          np.column_stack((times, volts)))
            fig = plt.gcf()
            try:
                self.assertEqual(fig.axes[0].lines[0].get_linewidth(), 1.2)
            finally:
                plt.close(fig)

    def test_debug_duration_frequency_and_decay_scaling(self):
        self.config["mode"]["dummy"] = True
        self.config["waveform"]["one_second"] = True
        self.config["noise"]["enabled"] = False
        times, volts = self.run_signal()
        self.assertGreater(times[-1], 0.99)
        self.assertLess(times[-1], 1)
        expected = self.config["waveform"]["amplitude_v"] * np.exp(-times / 0.3) * (2 / np.pi) * np.arcsin(
            np.sin(2 * np.pi * 1050 * times))
        np.testing.assert_allclose(volts, expected)

    def test_main_constructs_processor_without_automatic_analysis(self):
        self.config["mode"]["dummy"] = True
        self.config["output"]["save_data"] = False
        self.config["plot"]["enabled"] = False
        with (
            patch("socket.create_connection", side_effect=AssertionError("Unexpected network")),
            patch("src.data_processor.get_window", side_effect=AssertionError("Unexpected window")),
            patch.object(main.DataProcessor, "dft", side_effect=AssertionError("Unexpected FFT")),
        ):
            main.main(self.config)
