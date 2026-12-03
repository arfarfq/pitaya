from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from src.config import DEFAULTS
from src.data_processor import Capture, DataProcessor


class DataProcessorTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.config["fft"].update(window="boxcar", padding_factor=1, cutoff_khz=None)
        self.x = np.arange(128) * 1e-6
        self.y = 0.4 + 0.3 * np.sin(2 * np.pi * 125000 * self.x)

    def test_frequency_amplitude_dc_removal_and_raw_data(self):
        processor = DataProcessor(Capture(self.x - 0.001, self.y), self.config)
        frequency, spectrum = processor.dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(frequency[np.argmax(amplitude)], 125)
        self.assertAlmostEqual(amplitude.max(), 0.3)
        self.assertAlmostEqual(amplitude[0], 0)
        np.testing.assert_array_equal(processor.data.time_s, self.x - 0.001)
        np.testing.assert_array_equal(processor.data.voltage_v, self.y)

    def test_each_call_recalculates_using_current_data_and_settings(self):
        processor = DataProcessor(Capture(self.x, self.y), self.config)
        with patch("numpy.fft.rfft", wraps=np.fft.rfft) as transform:
            first = processor.dft()[1]
            processor.data.voltage_v *= 2
            second = processor.dft()[1]
        self.assertEqual(transform.call_count, 2)
        np.testing.assert_allclose(second, 2 * first)
        processor.config["fft"]["cutoff_khz"] = 100
        self.assertLessEqual(processor.dft()[0][-1], 100)

    def test_complex_fft_preserves_phase_and_matches_selected_bins(self):
        phase = 0.7
        y = 0.3 * np.cos(2 * np.pi * 125000 * self.x + phase)
        processor = DataProcessor(Capture(self.x, y), self.config)
        frequency, spectrum = processor.dft()
        amplitude = np.abs(spectrum)
        index = np.argmax(amplitude)
        self.assertAlmostEqual(np.angle(spectrum[index]), phase)
        self.config["fft"]["cutoff_khz"] = 200
        frequency, spectrum = processor.dft()
        self.assertEqual(frequency.size, spectrum.size)

    def test_dc_and_even_fft_nyquist_are_not_doubled(self):
        y = 0.4 + 0.2 * (-1.0) ** np.arange(128)
        _, spectrum = DataProcessor(Capture(self.x, y), self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(amplitude[0], 0)
        self.assertAlmostEqual(amplitude[-1], 0.2)

    def test_odd_fft_highest_bin_is_doubled(self):
        x = np.arange(129) * 1e-6
        y = 0.2 * np.cos(2 * np.pi * 64 * np.arange(129) / 129)
        _, spectrum = DataProcessor(Capture(x, y), self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(amplitude[-1], 0.2)

    def test_padding_and_window_gain_preserve_sinusoidal_amplitude(self):
        self.config["fft"].update(window="hann", padding_factor=8)
        frequency, spectrum = DataProcessor(Capture(self.x, self.y), self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertEqual(frequency.size, 513)
        self.assertAlmostEqual(amplitude[np.argmin(abs(frequency - 125))], 0.3)

    def test_bad_data_and_irregular_timestamps_are_rejected(self):
        for x, y in (([], []), ([0], [1]), ([0, 1], [1]),
                     ([0, 0], [1, 2]), ([1, 0], [1, 2]),
                     ([0, 1, 3], [1, 2, 3]), ([0, np.nan], [1, 2]),
                     ([0, 1], [1, np.inf])):
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                DataProcessor(Capture(x, y), self.config).dft()

    def test_default_cutoff_retains_fifth_harmonic(self):
        x = np.arange(2000) / 2e6
        y = 0.2 * np.cos(2 * np.pi * 525000 * x)
        self.config["fft"].update(padding_factor=2,
                                  cutoff_khz=DEFAULTS["fft"]["cutoff_khz"])
        frequency, spectrum = DataProcessor(Capture(x, y), self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(frequency[np.argmax(amplitude)], 525)
        self.assertAlmostEqual(amplitude.max(), 0.2)

    def test_normalized_complex_dc_and_nyquist_with_window(self):
        self.config["fft"]["window"] = "hann"
        x = np.arange(4) * 1e-6
        _, spectrum = DataProcessor(Capture(x, [1, -1, 0, 0]), self.config).dft()
        self.assertAlmostEqual(spectrum[0], -0.25)
        self.assertAlmostEqual(spectrum[-1], 0.25)
        self.assertAlmostEqual(abs(spectrum[1]), 0.5)

    def test_normalized_complex_spectra_average_coherently(self):
        self.config["fft"].update(window="hann", padding_factor=8)
        rng = np.random.default_rng(42)
        records = [self.y + rng.normal(0, 0.1, self.y.size) for _ in range(4)]
        spectra = [DataProcessor(Capture(self.x, y), self.config).dft()[1] for y in records]
        _, spectrum_time = DataProcessor(Capture(self.x, np.mean(records, axis=0)), self.config).dft()
        np.testing.assert_allclose(spectrum_time, np.mean(spectra, axis=0), atol=1e-12)

    def test_dataclass_stores_the_latest_fft_without_reusing_it(self):
        capture = Capture(self.x, self.y)
        processor = DataProcessor(capture, self.config)
        self.assertIs(processor.data, capture)
        self.assertIsNone(processor.data.spectrum)
        frequency, spectrum = processor.dft()
        self.assertIs(processor.data.frequency_khz, frequency)
        self.assertIs(processor.data.spectrum, spectrum)
        capture.voltage_v = capture.voltage_v * 2
        processor.dft()
        np.testing.assert_allclose(capture.spectrum, 2 * spectrum)

    def test_averaging_dataclass_captures_with_opposite_phases(self):
        captures = {}
        for i, voltage in enumerate((self.y, -self.y)):
            processor = DataProcessor(Capture(self.x, voltage), self.config)
            processor.dft()
            captures[i] = processor.data
        averaged = processor.average_time_domain(captures)
        _, spectrum_a = DataProcessor(Capture(self.x, averaged), self.config).dft()
        spectrum_b, amplitude_b = processor.average_complex_spectra(captures)
        amplitude_c = processor.average_amplitude_spectra(captures)
        power_d, rms_d = processor.average_power_spectra(captures)
        np.testing.assert_allclose(spectrum_a, spectrum_b, atol=1e-12)
        self.assertAlmostEqual(amplitude_b[16], 0)
        self.assertAlmostEqual(amplitude_c[16], 0.3)
        self.assertAlmostEqual(power_d[16], 0.09)
        self.assertAlmostEqual(rms_d[16], 0.3)
