import io
import unittest
from unittest.mock import patch

import numpy as np

from copy import deepcopy
from src import transient as receive_signal
from src.config import DEFAULTS


CAPTURE_SETTINGS = dict(port=5000, adc_rate_hz=64_000_000, decimation=64,
                        pre_trigger_s=4e-6, post_trigger_s=4e-6,
                        socket_timeout_s=5, arm_delay_s=0.02, capture_timeout_s=3,
                        poll_interval_s=0.01, read_block_samples=8192)


class FakeSocket:
    def __init__(self, replies):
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


class ReceiveSignalTests(unittest.TestCase):
    def capture(self, sock, duration_s=8e-6):
        config = deepcopy(DEFAULTS)
        config["waveform"].update(duration_s=duration_s, min_duration_s=1e-6)
        config["connection"]["host"] = "test-board"
        for key in ("port", "socket_timeout_s"):
            config["connection"][key] = CAPTURE_SETTINGS[key]
        for key, value in CAPTURE_SETTINGS.items():
            if key not in ("port", "socket_timeout_s"):
                config["acquisition"][key] = value
        with (
            patch.object(receive_signal.socket, "create_connection", return_value=sock),
            patch.object(receive_signal.time, "sleep"),
        ):
            return receive_signal.RecordTransient(config).capture_signal()

    def test_capture_wraps_in_time_order_and_preserves_uploaded_waveform(self):
        # Final write at 29 in a 32-sample ring: oldest sample is at 30.
        sock = FakeSocket("16777216\n4096\nWAIT\n0\n1\n29\n{0,1}\n"
                          "{2,3,4,5,6,7,8,9,10,11,12,13,14,15}\n")
        time_s, volts = self.capture(sock)
        np.testing.assert_allclose(time_s, np.arange(-4, 12) * 1e-6)
        np.testing.assert_array_equal(volts, np.arange(16))
        # SCPI buffer allocation is in bytes, unlike delay/read commands in samples.
        self.assertIn("ACQ:AXI:SOUR1:SET:Buffer 16777216,64", sock.commands)
        self.assertIn("ACQ:AXI:SOUR1:TRIG:DLY 28", sock.commands)
        self.assertIn("ACQ:AXI:SOUR1:DATA:START:N? 30,2", sock.commands)
        self.assertIn("ACQ:AXI:SOUR1:DATA:START:N? 0,14", sock.commands)
        self.assertLess(sock.commands.index("ACQ:START"),
                        sock.commands.index("ACQ:TRIG AWG_PE"))
        self.assertLess(sock.commands.index("ACQ:TRIG AWG_PE"),
                        sock.commands.index("SOUR1:TRig:INT"))
        self.assertEqual([c for c in sock.commands if c.startswith("SOUR")],
                         ["SOUR1:TRig:INT"])
        self.assertNotIn("GEN:RST", sock.commands)
        self.assert_cleanup(sock)

    def assert_cleanup(self, sock):
        self.assertEqual(sock.commands[-3:], [
            "ACQ:STOP", "ACQ:AXI:SOUR1:ENable OFF", "OUTPUT1:STATE OFF",
        ])

    def test_timeout_stops_acquisition_and_output(self):
        sock = FakeSocket("16777216\n4096\nWAIT\n0\n")
        with patch.object(receive_signal.time, "monotonic", side_effect=[0, 4]):
            with self.assertRaises(TimeoutError):
                self.capture(sock)
        self.assert_cleanup(sock)

    def test_failed_arming_does_not_trigger_playback(self):
        sock = FakeSocket("16777216\n4096\nTD\n")
        with self.assertRaisesRegex(RuntimeError, "did not arm"):
            self.capture(sock)
        self.assertNotIn("SOUR1:TRig:INT", sock.commands)
        self.assertNotIn("OUTPUT1:STATE ON", sock.commands)
        self.assert_cleanup(sock)

    def test_incomplete_download_stops_acquisition_and_output(self):
        sock = FakeSocket("16777216\n4096\nWAIT\n1\n31\n{0,1}\n")
        with self.assertRaisesRegex(RuntimeError, "invalid data block"):
            self.capture(sock)
        self.assert_cleanup(sock)

    def test_insufficient_memory_does_not_trigger_playback(self):
        sock = FakeSocket("16777216\n63\n")
        with self.assertRaisesRegex(RuntimeError, "Insufficient Deep Memory"):
            self.capture(sock)
        self.assertNotIn("SOUR1:TRig:INT", sock.commands)
        self.assert_cleanup(sock)

    def test_invalid_duration_does_not_connect(self):
        for duration in (0, -1, float("nan"), float("inf")):
            with self.subTest(duration=duration), patch.object(
                receive_signal.socket, "create_connection"
            ) as connect:
                with self.assertRaises(ValueError):
                    self.capture(FakeSocket(""), duration_s=duration)
                connect.assert_not_called()
