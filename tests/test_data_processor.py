from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from src.config import DEFAULTS
from src.data_processor import DataProcessor
from src.transient import RecordTransient


class DataProcessorTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.config["fft"].update(padding_factor=1, cutoff_khz=None, window="boxcar",
                                  detrend="constant", fft_length=None)
        self.x = np.arange(128) * 1e-6
        self.y = 0.4 + 0.3 * np.sin(2 * np.pi * 125000 * self.x)

    def test_config_controls_fft_and_input_arrays_are_preserved(self):
        self.config["fft"].update(padding_factor=3, detrend="none", fft_length=256)
        processor = DataProcessor(self.x, self.y, self.config)
        self.config["fft"]["padding_factor"] = 16
        self.y[:] = 9
        frequencies, amplitude = processor.dft()
        self.assertEqual(len(frequencies), 129)
        self.assertEqual(processor.padding_factor, 3)
        self.assertIsNone(processor.cutoff_khz)
        self.assertEqual(processor.config["fft"]["padding_factor"], 3)
        self.assertAlmostEqual(amplitude[0], 0.4)
        index = np.argmin(abs(frequencies - 125))
        self.assertAlmostEqual(amplitude[index], 0.3)
        self.assertIs(processor.dft()[1], amplitude)
        self.assertFalse(processor.x.flags.writeable)
        self.assertFalse(processor.y.flags.writeable)

    def test_instances_use_their_own_frequency_cutoff(self):
        first = DataProcessor(self.x, self.y, self.config)
        self.config["fft"]["cutoff_khz"] = 100
        second = DataProcessor(self.x, self.y, self.config)
        self.assertEqual(first.dft()[0][-1], 500)
        self.assertLessEqual(second.dft()[0][-1], 100)

    def test_input_from_dummy_transient_is_in_seconds_and_volts(self):
        self.config["mode"]["dummy"] = True
        self.config["noise"]["enabled"] = False
        experiment = RecordTransient(self.config)
        with patch("socket.create_connection", side_effect=AssertionError("Unexpected network")):
            times, volts = experiment.run()
            processor = DataProcessor(times, volts, experiment.config)
        np.testing.assert_array_equal(processor.x, times)
        np.testing.assert_array_equal(processor.y, volts)
        self.assertAlmostEqual(processor.dt_seconds, experiment.duration_s / 16384)
        self.assertIsNone(processor.dft_freq)

    def test_input_from_mocked_hardware_retains_pretrigger_time_and_amplitude(self):
        self.config["mode"]["dummy"] = False
        self.config["waveform"].update(duration_s=8e-6, min_duration_s=1e-6)
        self.config["acquisition"].update(adc_rate_hz=64_000_000, decimation=64,
                                          pre_trigger_s=4e-6, post_trigger_s=4e-6)
        samples = 0.3 * np.sin(2 * np.pi * 125000 * np.arange(16) * 1e-6)
        data = "{" + ",".join(map(str, samples)) + "}"
        with patch("socket.create_connection") as connect, patch("src.transient.time.sleep"):
            replies = connect.return_value.__enter__.return_value.makefile.return_value.__enter__.return_value
            replies.readline.side_effect = [r.encode() for r in
                ["16777216\n", "4096\n", "WAIT\n", "1\n", "31\n", data + "\n"]]
            times, volts = RecordTransient(self.config).run()
        processor = DataProcessor(times, volts, self.config)
        np.testing.assert_allclose(processor.x, np.arange(-4, 12) * 1e-6)
        self.assertAlmostEqual(processor.dt_seconds, 1e-6)
        frequencies, amplitudes = processor.dft()
        index = np.argmax(amplitudes)
        self.assertAlmostEqual(frequencies[index], 125)
        self.assertAlmostEqual(amplitudes[index], 0.3)

    def test_constructor_does_not_prepare_window_or_calculate_fft(self):
        with patch("src.data_processor.get_window", side_effect=AssertionError("Window created too early")), \
             patch("numpy.fft.rfft", side_effect=AssertionError("FFT called too early")):
            processor = DataProcessor(self.x, self.y, self.config)
            self.assertIsNone(processor.dft_freq)
            self.assertIsNone(processor.dft_mag)

    def test_config_property_cannot_change_cached_processing_settings(self):
        processor = DataProcessor(self.x, self.y, self.config)
        processor.config["fft"]["detrend"] = "none"
        processor.config["fft"]["padding_factor"] = 16
        processor.dft()
        self.assertEqual(processor.padding_factor, 1)
        self.assertAlmostEqual(processor.dft_mag[0], 0, delta=1e-14)
        self.assertEqual(len(processor.dft_freq), 65)

    def test_invalid_input_arrays_are_rejected(self):
        for x, y in (([], []), ([0], [1]), ([0, 1], [1]), ([[0, 1]], [[1, 2]]),
                     ([0, float("nan")], [1, 2]), ([0, 1], [1, float("inf")]),
                     ([0, 0], [1, 2]), ([1, 0], [1, 2])):
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                DataProcessor(x, y, self.config)

    def test_input_copy_and_mean_interval_preserve_original_timestamps(self):
        x = np.array([-1e-6, 0, 1.1e-6])
        y = np.array([0.1, 0.2, 0.3])
        processor = DataProcessor(x, y, self.config)
        x[:] = 9
        y[:] = 9
        np.testing.assert_array_equal(processor.x, [-1e-6, 0, 1.1e-6])
        np.testing.assert_array_equal(processor.y, [0.1, 0.2, 0.3])
        self.assertAlmostEqual(processor.dt_seconds, 1.05e-6)

    def test_fft_settings_are_validated_only_when_fft_is_requested(self):
        for key, value in (("padding_factor", 0), ("padding_factor", 1.5),
                           ("padding_factor", True), ("fft_length", 127),
                           ("fft_length", 0), ("fft_length", 129.5),
                           ("cutoff_khz", -1), ("cutoff_khz", float("inf")),
                           ("detrend", "invalid")):
            config = deepcopy(self.config)
            config["fft"][key] = value
            with self.subTest(key=key, value=value):
                processor = DataProcessor(self.x, self.y, config)
                self.assertIsNone(processor.dft_freq)
                with self.assertRaises(ValueError):
                    processor.dft()
                self.assertIsNone(processor.dft_freq)
                self.assertIsNone(processor.dft_mag)

    def test_dft_reuses_transform_and_window(self):
        from scipy.signal.windows import get_window
        original_rfft = np.fft.rfft
        with patch("src.data_processor.get_window", wraps=get_window) as window, \
             patch("numpy.fft.rfft", wraps=original_rfft) as transform:
            processor = DataProcessor(self.x, self.y, self.config)
            first = processor.dft()
            second = processor.dft()
        window.assert_called_once()
        transform.assert_called_once()
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])

    def test_dc_and_nyquist_amplitudes_are_not_doubled(self):
        self.config["fft"]["detrend"] = "none"
        y = 0.4 + 0.2 * (-1.0) ** np.arange(128)
        frequencies, amplitudes = DataProcessor(self.x, y, self.config).dft()
        self.assertEqual(frequencies[-1], 500)
        self.assertAlmostEqual(amplitudes[0], 0.4)
        self.assertAlmostEqual(amplitudes[-1], 0.2)

    def test_linear_detrending_and_window_parameters(self):
        self.config["fft"].update(detrend="linear", window="kaiser", window_parameter=8.6,
                                  window_symmetric=False)
        processor = DataProcessor(self.x, 0.2 + 50 * self.x, self.config)
        self.assertLess(processor.dft()[1].max(), 1e-14)

    def test_frequency_axis_uses_capture_timestamps(self):
        processor = DataProcessor(self.x * 2, self.y, self.config)
        frequencies, amplitude = processor.dft()
        self.assertAlmostEqual(frequencies[np.argmax(amplitude)], 62.5)

    def test_odd_length_highest_bin_is_not_treated_as_nyquist(self):
        self.config["fft"].update(detrend="none", fft_length=129)
        x = np.arange(129) * 1e-6
        y = 0.4 + 0.2 * np.sin(2 * np.pi * 64 * np.arange(129) / 129)
        _, amplitude = DataProcessor(x, y, self.config).dft()
        self.assertAlmostEqual(amplitude[0], 0.4)
        self.assertAlmostEqual(amplitude[-1], 0.2)

    def test_zero_gain_window_fails_without_caching_results(self):
        self.config["fft"]["window"] = "hann"
        processor = DataProcessor([0, 1e-6], [0.1, -0.1], self.config)
        with self.assertRaisesRegex(ValueError, "nonzero gain"):
            processor.dft()
        self.assertIsNone(processor.dft_freq)
        self.assertIsNone(processor.dft_mag)
