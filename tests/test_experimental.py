"""Exercise the experimental OUT1 pulse and physical IN1 threshold trigger."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import main
from src.config import DEFAULTS, validate_config
from src.transient import RecordTransient, TriggerMissed
from tests.test_transient import FakeSocket


class ExperimentalTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.config["mode"] = "experimental"
        self.config["experimental"].update(
            capture_duration_s=8e-6, pulse_period_s=8e-6,
            pulse_delay_s=2e-6, pulse_width_s=2e-6,
            pulse_low_v=-0.2, pulse_high_v=0.6,
            trigger_level_v=0.2, trigger_hysteresis_v=0.01, trigger_timeout_s=0.1,
        )
        self.config["acquisition"].update(adc_rate_hz=64_000_000,
                                          pre_trigger_s=4e-6, post_trigger_s=4e-6)
        self.config["averaging"].update(N=1, snr_sweep=False)
        self.config["I/O"]["save_data"] = False
        self.config["plot"]["enabled"] = False
        validate_config(self.config)

    @staticmethod
    def successful_capture():
        return FakeSocket("16777216\n4096\nWAIT\nTD\n1\n29\n{0,1}\n"
                          "{2,3,4,5,6,7,8,9,10,11,12,13,14,15}\n")

    def test_one_configured_pulse_is_played_after_in1_is_armed(self):
        upload, capture = FakeSocket(), self.successful_capture()
        experiment = RecordTransient(self.config)
        with (
            patch("socket.create_connection", side_effect=[upload, capture]),
            patch("src.transient.time.sleep"),
            patch.object(experiment, "prepare_signal", side_effect=AssertionError("Unexpected waveform")),
            patch.object(experiment, "add_white_noise", side_effect=AssertionError("Unexpected noise")),
        ):
            time, voltage = experiment.run()
        expected = np.where((experiment.generated_time_s >= 2e-6)
                            & (experiment.generated_time_s < 4e-6), 0.6, -0.2)
        np.testing.assert_array_equal(experiment.generated_samples, expected)
        command = next(command for command in upload.commands if command.startswith("SOUR1:TRAC:DATA:DATA "))
        np.testing.assert_array_equal(np.fromstring(command.split(" ", 1)[1], sep=","), expected)
        for command in ("SOUR1:FREQ:FIX 125000.000000000000", "SOUR1:VOLT 1",
                        "SOUR1:INITValue -0.2", "SOUR1:BURS:LASTValue -0.2",
                        "SOUR1:BURS:NCYC 1", "SOUR1:BURS:NOR 1"):
            self.assertIn(command, upload.commands)
        self.assertNotIn("SOUR1:TRig:INT", upload.commands)
        self.assertEqual(upload.commands[-1], "OUTPUT1:STATE OFF")
        self.assertIn("ACQ:TRIG:LEV 0.2", capture.commands)
        self.assertIn("ACQ:TRIG:HYST 0.01", capture.commands)
        self.assertNotIn("ACQ:TRIG AWG_PE", capture.commands)
        self.assertLess(capture.commands.index("ACQ:START"), capture.commands.index("ACQ:TRIG CH1_PE"))
        self.assertLess(capture.commands.index("ACQ:TRIG CH1_PE"), capture.commands.index("SOUR1:TRig:INT"))
        self.assertLess(capture.commands.index("ACQ:TRIG:STAT?"), capture.commands.index("SOUR1:TRig:INT"))
        self.assertEqual(capture.commands.count("SOUR1:TRig:INT"), 1)
        np.testing.assert_allclose(time, np.arange(-4, 12) * 1e-6)
        np.testing.assert_array_equal(voltage, np.arange(16))
        self.assertEqual(capture.commands[-3:], ["ACQ:STOP", "ACQ:AXI:SOUR1:ENable OFF", "OUTPUT1:STATE OFF"])

    def test_experimental_capture_and_pulse_ignore_waveform_debug_scaling(self):
        self.config["waveform"].update(one_second=True, duration_s=0.005, amplitude_v=0.1)
        experiment = RecordTransient(self.config)
        self.assertEqual(experiment.factor, 1)
        self.assertEqual(experiment.duration_s, 8e-6)
        with patch.object(experiment, "upload_signal") as upload, patch.object(experiment, "capture_signal"):
            experiment.run()
        self.assertEqual(experiment.generated_time_s[-1], 8e-6 * 16383 / 16384)
        self.assertEqual(upload.call_args.kwargs, {"duration_s": 8e-6, "amplitude_v": 1.0, "idle_v": -0.2})

    def test_missing_threshold_trigger_times_out_and_disables_output(self):
        experiment = RecordTransient(self.config)
        experiment.time_s, experiment.voltage_v = np.ones(2), np.ones(2)
        capture = FakeSocket("16777216\n4096\nWAIT\nWAIT\n0\n0\n")
        with (
            patch("socket.create_connection", return_value=capture),
            patch("src.transient.time.sleep"),
            patch("src.transient.time.monotonic", side_effect=[0, 1]),
        ):
            with self.assertRaisesRegex(TriggerMissed, "IN1 threshold crossing"):
                experiment.capture_signal()
        self.assertIsNone(experiment.time_s)
        self.assertIsNone(experiment.voltage_v)
        self.assertEqual(capture.commands[-5:], ["ACQ:STOP", "ACQ:AXI:SOUR1:ENable OFF",
                                                "OUTPUT1:STATE OFF", "OUTPUT1:STATE?", "SYST:ERR:COUN?"])

    def test_cleanup_error_after_timeout_stops_before_another_pulse(self):
        for replies in ("ON\n", "OFF\n1\n"):
            with self.subTest(replies=replies):
                capture = FakeSocket("16777216\n4096\nWAIT\nWAIT\n" + replies)
                self.config["averaging"]["N"] = 2
                with (
                    patch("socket.create_connection", side_effect=[FakeSocket(), capture]),
                    patch("src.transient.time.sleep"),
                    patch("src.transient.time.monotonic", side_effect=[0, 1]),
                    self.assertRaises(RuntimeError),
                ):
                    main.main(self.config)
                self.assertEqual(capture.commands.count("SOUR1:TRig:INT"), 1)

    def test_missed_pulse_is_followed_by_one_new_armed_attempt(self):
        missed = FakeSocket("16777216\n4096\nWAIT\nWAIT\nOFF\n0\n")
        good = self.successful_capture()
        self.config["averaging"]["N"] = 2
        with (
            patch("socket.create_connection", side_effect=[FakeSocket(), missed, FakeSocket(), good]),
            patch("src.transient.time.sleep"),
            patch("src.transient.time.monotonic", side_effect=[0, 1, 2, 3]),
            patch("main.analyse", return_value={}) as analyse,
        ):
            main.main(self.config)
        self.assertEqual(list(analyse.call_args.args[0]), [2])
        for connection in (missed, good):
            self.assertEqual(connection.commands.count("SOUR1:TRig:INT"), 1)
            self.assertLess(connection.commands.index("ACQ:TRIG:STAT?"),
                            connection.commands.index("SOUR1:TRig:INT"))

    def test_disk_failure_stops_before_next_attempt(self):
        self.config["averaging"]["N"] = 2
        with TemporaryDirectory() as directory:
            self.config["I/O"].update(save_data=True, write_directory=directory)
            with (
                patch.object(RecordTransient, "run", return_value=([0, 1], [1, 0])) as acquire,
                patch("main.save_raw_capture", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                main.main(self.config)
            acquire.assert_called_once()

    def test_partial_run_uses_only_valid_attempts_and_resets_streak(self):
        t = np.arange(1024) / 1e6
        valid = (t, np.sin(2 * np.pi * 105000 * t))
        miss = TriggerMissed("no edge")
        self.config["averaging"].update(N=7, M=[1, 2, 7], snr_sweep=True)
        self.config["experimental"]["max_consecutive_timeouts"] = 2
        with TemporaryDirectory() as directory:
            self.config["I/O"].update(save_data=True, write_directory=directory)
            self.config["plot"]["enabled"] = True
            with (
                patch.object(RecordTransient, "run", side_effect=[miss, valid, miss, valid, miss, miss]) as acquire,
                patch("main.plot_results") as plot,
            ):
                results = main.main(self.config)
            self.assertEqual(acquire.call_count, 6)
            self.assertEqual(set(plot.call_args.kwargs["snr_n"]), {1, 2})
            np.testing.assert_allclose(results["time"].voltage_v, valid[1])
            run = Path(directory) / "Exp_1"
            self.assertEqual(sorted(p.name for p in (run / "captures").iterdir()),
                             ["capture_2.csv", "capture_4.csv"])
            attempts = [json.loads(line) for line in (run / "attempts.jsonl").read_text().splitlines()]
            self.assertEqual([row["attempt"] for row in attempts], list(range(1, 7)))
            self.assertEqual([row["status"] for row in attempts],
                             ["trigger_timeout", "captured", "trigger_timeout", "captured",
                              "trigger_timeout", "trigger_timeout"])
            with np.load(run / "analysis.npz") as archive:
                self.assertEqual(json.loads(archive["metadata_json"].item())["capture_keys"], [2, 4])

    def test_no_valid_captures_stops_without_analysis(self):
        self.config["averaging"]["N"] = 6
        with patch.object(RecordTransient, "run", side_effect=TriggerMissed("no edge")) as acquire:
            with self.assertRaisesRegex(RuntimeError, "No valid experimental captures"):
                main.main(self.config)
        self.assertEqual(acquire.call_count, 3)

    def test_post_trigger_timeout_is_separate_from_waiting_for_trigger(self):
        capture = FakeSocket("16777216\n4096\nWAIT\nTD\n0\n")
        with (
            patch("socket.create_connection", return_value=capture),
            patch("src.transient.time.sleep"),
            patch("src.transient.time.monotonic", side_effect=[0, 0, 10]),
        ):
            with self.assertRaisesRegex(TimeoutError, "IN1 post-trigger samples"):
                RecordTransient(self.config).capture_signal()
        self.assertEqual(capture.commands[-1], "OUTPUT1:STATE OFF")

    def test_arming_failure_prevents_emitting_the_pulse(self):
        capture = FakeSocket("16777216\n4096\nTD\n")
        with patch("socket.create_connection", return_value=capture), patch("src.transient.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "did not arm on CH1_PE"):
                RecordTransient(self.config).capture_signal()
        self.assertNotIn("SOUR1:TRig:INT", capture.commands)
        self.assertEqual(capture.commands[-1], "OUTPUT1:STATE OFF")

    def test_config_rejects_bad_pulse_settings_before_hardware(self):
        cases = (
            {"pulse_width_s": 0}, {"pulse_width_s": 1e-20},
            {"pulse_delay_s": -1}, {"pulse_period_s": 0},
            {"pulse_delay_s": 7e-6, "pulse_width_s": 2e-6},
            {"pulse_low_v": -1.1}, {"pulse_high_v": 1.1},
            {"trigger_level_v": 0.8}, {"trigger_level_v": 0.595},
            {"trigger_hysteresis_v": -0.1}, {"trigger_timeout_s": 0},
            {"capture_duration_s": float("nan")}, {"max_consecutive_timeouts": 0},
        )
        for overrides in cases:
            config = deepcopy(self.config)
            config["experimental"].update(overrides)
            with self.subTest(settings=overrides), patch("main.RecordTransient") as experiment:
                with self.assertRaisesRegex(ValueError, "experimental"):
                    main.main(config)
                experiment.assert_not_called()
        self.config["experimental"]["trigger_hysteresis_v"] = 0
        validate_config(self.config)

    def test_main_routes_experimental_capture_through_the_existing_processing_pipeline(self):
        with (
            patch("socket.create_connection", side_effect=[FakeSocket(), self.successful_capture()]),
            patch("src.transient.time.sleep"),
            patch("main.analyse", return_value={"test": "processed"}) as analyse,
        ):
            self.assertEqual(main.main(self.config), {"test": "processed"})
        capture = analyse.call_args.args[0][1]
        np.testing.assert_array_equal(capture.voltage_v, np.arange(16))
        self.assertIsNotNone(capture.spectrum)
