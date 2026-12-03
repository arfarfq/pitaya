"""Capture-to-processing checks migrated from the retired start_signal API."""

from copy import deepcopy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.config import DEFAULTS
from src.data_processor import Capture, DataProcessor
from src.transient import RecordTransient
from tests.test_receive_signal import FakeSocket


class CaptureProcessingTests(unittest.TestCase):
    def test_scpi_capture_csv_reload_and_normalized_fft(self):
        config = deepcopy(DEFAULTS)
        config['mode'] = 'Experimental'
        config['waveform'].update(duration_s=16e-6, min_duration_s=1e-6)
        config['acquisition'].update(adc_rate_hz=64_000_000, decimation=64,
                                      pre_trigger_s=0, post_trigger_s=0)
        config['fft'].update(window='boxcar', padding_factor=1, cutoff_khz=None)
        volts = 0.2 * np.sin(2 * np.pi * np.arange(16) / 8)
        data = '{' + ','.join(map(str, volts)) + '}'
        sock = FakeSocket(f'16777216\n4096\nWAIT\n1\n31\n{data}\n')
        recorder = RecordTransient(config)
        with patch('src.transient.socket.create_connection', return_value=sock), patch('src.transient.time.sleep'):
            time_s, voltage_v = recorder.capture_signal()
        with tempfile.TemporaryDirectory() as folder:
            path = recorder.save_signal(time_s, voltage_v, Path(folder)/'capture.csv')
            frame = pd.read_csv(path)
            capture = Capture(frame.time_s.to_numpy(), frame.voltage_v.to_numpy())
        frequency, spectrum = DataProcessor(capture, config).dft()
        np.testing.assert_allclose(capture.time_s, np.arange(16) * 1e-6)
        np.testing.assert_allclose(capture.voltage_v, volts)
        self.assertAlmostEqual(frequency[np.argmax(abs(spectrum))], 125)
        self.assertAlmostEqual(abs(spectrum).max(), 0.2)
        self.assertEqual(sock.commands[-3:], ['ACQ:STOP', 'ACQ:AXI:SOUR1:ENable OFF', 'OUTPUT1:STATE OFF'])
