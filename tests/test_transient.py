from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from src.config import DEFAULTS
from src.transient import RecordTransient


class FakeSocket:
    def __init__(self, replies=""):
        self.replies = io.BytesIO(replies.encode("ascii"))
        self.commands = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def makefile(self, mode):
        return self.replies

    def sendall(self, command):
        self.commands.append(command.decode("ascii").strip())


class TransientTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.config["mode"] = "dummy"
        self.config["noise"]["enabled"] = False

    def test_constructor_has_no_io_and_keeps_independent_settings(self):
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")):
            experiment = RecordTransient(self.config)
        self.config["waveform"]["duration_s"] = 0.005
        self.assertEqual(experiment.duration_s, 0.010)
        self.assertIsNone(experiment.generated_samples)
        self.assertIsNone(experiment.voltage_v)

    def test_run_rejects_read_and_invalid_modes_before_preparation(self):
        for mode in ("read", "unknown", {"dummy": True}):
            self.config["mode"] = mode
            experiment = RecordTransient(self.config)
            with self.subTest(mode=mode), patch.object(experiment, "prepare_signal") as prepare:
                with self.assertRaises(ValueError):
                    experiment.run()
                prepare.assert_not_called()

    def test_dummy_waveform_units_and_debug_scaling(self):
        for debug in (False, True):
            with self.subTest(debug=debug):
                self.config["waveform"]["one_second"] = debug
                experiment = RecordTransient(self.config)
                with patch("socket.create_connection", side_effect=AssertionError("Unexpected hardware")):
                    times, volts = experiment.run()
                factor = 100 if debug else 1
                expected = 0.8 * np.exp(-times / (0.003 * factor)) * (2 / np.pi) * np.arcsin(
                    np.sin(2 * np.pi * (105000 / factor) * times))
                np.testing.assert_allclose(volts, expected)
                self.assertEqual(times.size, 16384)
                self.assertIs(experiment.time_s, times)
                self.assertIs(experiment.voltage_v, volts)
                np.testing.assert_allclose(volts, 0.8 * experiment.generated_samples)

    def test_noise_is_fresh_on_each_run_and_reproducible_between_instances(self):
        self.config["noise"].update(enabled=True, seed=42)
        first = RecordTransient(self.config)
        second = RecordTransient(self.config)
        a = first.run()[1]
        b = first.run()[1]
        np.testing.assert_array_equal(a, second.run()[1])
        self.assertFalse(np.array_equal(a, b))

    def test_hardware_upload_arm_trigger_and_capture(self):
        self.config["mode"] = "record"
        self.config["waveform"].update(duration_s=8e-6, min_duration_s=1e-6)
        self.config["acquisition"].update(adc_rate_hz=64_000_000,
                                          pre_trigger_s=4e-6, post_trigger_s=4e-6)
        upload = FakeSocket()
        capture = FakeSocket("16777216\n4096\nWAIT\n1\n29\n{0,1}\n"
                             "{2,3,4,5,6,7,8,9,10,11,12,13,14,15}\n")
        experiment = RecordTransient(self.config)
        with (
            patch("socket.create_connection", side_effect=[upload, capture]) as connect,
            patch("src.transient.time.sleep"),
        ):
            times, volts = experiment.run()
        self.assertEqual(connect.call_count, 2)
        self.assertNotIn("SOUR1:TRig:INT", upload.commands)
        self.assertEqual(upload.commands[-1], "OUTPUT1:STATE OFF")
        self.assertIn("ACQ:AXI:SOUR1:SET:Buffer 16777216,64", capture.commands)
        self.assertLess(capture.commands.index("ACQ:TRIG AWG_PE"),
                        capture.commands.index("SOUR1:TRig:INT"))
        np.testing.assert_allclose(times, np.arange(-4, 12) * 1e-6)
        np.testing.assert_array_equal(volts, np.arange(16))
        self.assertEqual(capture.commands[-3:], [
            "ACQ:STOP", "ACQ:AXI:SOUR1:ENable OFF", "OUTPUT1:STATE OFF",
        ])

    def test_failed_capture_clears_previous_result_and_disables_output(self):
        experiment = RecordTransient(self.config)
        experiment.run()
        capture = FakeSocket("16777216\n16777216\nWAIT\n0\n")
        with (
            patch("socket.create_connection", return_value=capture),
            patch("src.transient.time.sleep"),
            patch("src.transient.time.monotonic", side_effect=[0, 10]),
        ):
            with self.assertRaises(TimeoutError):
                experiment.capture_signal()
        self.assertIsNone(experiment.time_s)
        self.assertIsNone(experiment.voltage_v)
        self.assertEqual(capture.commands[-1], "OUTPUT1:STATE OFF")

    def test_csv_and_plot_preserve_time_and_voltage_units(self):
        experiment = RecordTransient(self.config)
        times, volts = experiment.run()
        with tempfile.TemporaryDirectory() as directory:
            path = experiment.save_signal(times, volts, Path(directory) / "nested" / "capture.csv")
            np.testing.assert_array_equal(np.loadtxt(path, delimiter=",", skiprows=1),
                                          np.column_stack((times, volts)))
        fig, ax = experiment.plot_signal(times, volts, show=False)
        try:
            np.testing.assert_array_equal(ax.lines[0].get_xdata(), times * 1000)
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), volts)
            fig.canvas.draw()
        finally:
            plt.close(fig)

    def test_square_control_and_invalid_duration(self):
        experiment = RecordTransient(self.config)
        times, samples = experiment.generate_square(0.002, 0.004, 1, 0)
        np.testing.assert_array_equal(samples, ((times >= 0.002) & (times < 0.006)).astype(float))
        with self.assertRaises(ValueError):
            experiment.validate_duration(0)
        with self.assertRaises(ValueError):
            experiment.validate_duration(0.011)

    def test_noise_snr_and_invalid_noise_inputs(self):
        experiment = RecordTransient(self.config, rng=np.random.default_rng(42))
        clean = experiment.generate_triangle()[1]
        for snr_db in (20, 10, 0):
            with self.subTest(snr_db=snr_db):
                experiment.config["noise"]["snr_db"] = snr_db
                noisy = experiment.add_white_noise(clean)
                signal_rms = np.sqrt(np.mean(clean ** 2))
                sigma = signal_rms / 10 ** (snr_db / 20)
                recovered_noise = noisy * (1 + 6 * sigma) - clean
                measured = 20 * np.log10(signal_rms / np.sqrt(np.mean(recovered_noise ** 2)))
                self.assertAlmostEqual(measured, snr_db, delta=0.25)
                self.assertTrue(np.all(np.abs(noisy) <= 1))
        for samples in ([], [float("nan")], [1.1]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                experiment.add_white_noise(samples)

    def test_invalid_upload_is_rejected_without_network(self):
        experiment = RecordTransient(self.config)
        for samples in (np.zeros(10), np.full(16384, float("nan")), np.full(16384, 1.1)):
            with self.subTest(size=len(samples)), patch("socket.create_connection") as connect:
                with self.assertRaises(ValueError):
                    experiment.upload_signal(samples)
                connect.assert_not_called()

    def test_upload_interruption_disables_output(self):
        experiment = RecordTransient(self.config)
        upload = FakeSocket()
        original_send = upload.sendall

        def interrupt(command):
            original_send(command)
            if command.startswith(b"SOUR1:TRAC:DATA:DATA "):
                raise KeyboardInterrupt

        with patch("socket.create_connection", return_value=upload), patch.object(upload, "sendall", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                experiment.upload_signal(experiment.generate_triangle()[1])
        self.assertEqual(upload.commands[-1], "OUTPUT1:STATE OFF")

    def test_capture_errors_disable_output_and_dma(self):
        self.config["waveform"].update(duration_s=8e-6, min_duration_s=1e-6)
        self.config["acquisition"].update(adc_rate_hz=64_000_000,
                                          pre_trigger_s=4e-6, post_trigger_s=4e-6)
        for replies, message in (
            ("16777216\n63\n", "Insufficient Deep Memory"),
            ("16777216\n4096\nTD\n", "did not arm"),
            ("16777216\n4096\nWAIT\n1\n31\n{0,1}\n", "invalid data block"),
        ):
            with self.subTest(message=message):
                capture = FakeSocket(replies)
                experiment = RecordTransient(self.config)
                with patch("socket.create_connection", return_value=capture), patch("src.transient.time.sleep"):
                    with self.assertRaisesRegex(RuntimeError, message):
                        experiment.capture_signal()
                self.assertEqual(capture.commands[-3:], [
                    "ACQ:STOP", "ACQ:AXI:SOUR1:ENable OFF", "OUTPUT1:STATE OFF",
                ])
                self.assertIsNone(experiment.voltage_v)
                if message != "invalid data block":
                    self.assertNotIn("SOUR1:TRig:INT", capture.commands)
