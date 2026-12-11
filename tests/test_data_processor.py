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
        processor = DataProcessor(Capture(self.x - 0.001, self.y), config=self.config)
        frequency, spectrum = processor.dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(frequency[np.argmax(amplitude)], 125)
        self.assertAlmostEqual(amplitude.max(), 0.3)
        self.assertAlmostEqual(amplitude[0], 0)
        np.testing.assert_array_equal(processor.data.time_s, self.x - 0.001)
        np.testing.assert_array_equal(processor.data.voltage_v, self.y)

    def test_each_call_recalculates_using_current_data_and_settings(self):
        processor = DataProcessor(Capture(self.x, self.y), config=self.config)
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
        processor = DataProcessor(Capture(self.x, y), config=self.config)
        frequency, spectrum = processor.dft()
        amplitude = np.abs(spectrum)
        index = np.argmax(amplitude)
        self.assertAlmostEqual(np.angle(spectrum[index]), phase)
        self.config["fft"]["cutoff_khz"] = 200
        frequency, spectrum = processor.dft()
        self.assertEqual(frequency.size, spectrum.size)

    def test_dc_and_even_fft_nyquist_are_not_doubled(self):
        y = 0.4 + 0.2 * (-1.0) ** np.arange(128)
        _, spectrum = DataProcessor(Capture(self.x, y), config=self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(amplitude[0], 0)
        self.assertAlmostEqual(amplitude[-1], 0.2)

    def test_odd_fft_highest_bin_is_doubled(self):
        x = np.arange(129) * 1e-6
        y = 0.2 * np.cos(2 * np.pi * 64 * np.arange(129) / 129)
        _, spectrum = DataProcessor(Capture(x, y), config=self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(amplitude[-1], 0.2)

    def test_padding_and_window_gain_preserve_sinusoidal_amplitude(self):
        self.config["fft"].update(window="hann", padding_factor=8)
        frequency, spectrum = DataProcessor(Capture(self.x, self.y), config=self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertEqual(frequency.size, 513)
        self.assertAlmostEqual(amplitude[np.argmin(abs(frequency - 125))], 0.3)

    def test_bad_data_and_irregular_timestamps_are_rejected(self):
        for x, y in (([], []), ([0], [1]), ([0, 1], [1]),
                     ([0, 0], [1, 2]), ([1, 0], [1, 2]),
                     ([0, 1, 3], [1, 2, 3]), ([0, np.nan], [1, 2]),
                     ([0, 1], [1, np.inf])):
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                DataProcessor(Capture(x, y), config=self.config).dft()

    def test_default_cutoff_retains_fifth_harmonic(self):
        x = np.arange(2000) / 2e6
        y = 0.2 * np.cos(2 * np.pi * 525000 * x)
        self.config["fft"].update(padding_factor=2,
                                  cutoff_khz=DEFAULTS["fft"]["cutoff_khz"])
        frequency, spectrum = DataProcessor(Capture(x, y), config=self.config).dft()
        amplitude = np.abs(spectrum)
        self.assertAlmostEqual(frequency[np.argmax(amplitude)], 525)
        self.assertAlmostEqual(amplitude.max(), 0.2)

    def test_normalized_complex_dc_and_nyquist_with_window(self):
        self.config["fft"]["window"] = "hann"
        x = np.arange(4) * 1e-6
        _, spectrum = DataProcessor(Capture(x, [1, -1, 0, 0]), config=self.config).dft()
        self.assertAlmostEqual(spectrum[0], -0.25)
        self.assertAlmostEqual(spectrum[-1], 0.25)
        self.assertAlmostEqual(abs(spectrum[1]), 0.5)

    def test_normalized_complex_spectra_average_coherently(self):
        self.config["fft"].update(window="hann", padding_factor=8)
        rng = np.random.default_rng(42)
        records = [self.y + rng.normal(0, 0.1, self.y.size) for _ in range(4)]
        spectra = [DataProcessor(Capture(self.x, y), config=self.config).dft()[1] for y in records]
        _, spectrum_time = DataProcessor(Capture(self.x, np.mean(records, axis=0)), config=self.config).dft()
        np.testing.assert_allclose(spectrum_time, np.mean(spectra, axis=0), atol=1e-12)

    def test_dataclass_stores_the_latest_fft_without_reusing_it(self):
        capture = Capture(self.x, self.y)
        processor = DataProcessor(capture, config=self.config)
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
            processor = DataProcessor(Capture(self.x, voltage), config=self.config)
            processor.dft()
            captures[i] = processor.data
        averaged = processor.average_time_domain(captures)
        _, spectrum_a = DataProcessor(Capture(self.x, averaged), config=self.config).dft()
        spectrum_b, amplitude_b = processor.average_complex_spectra(captures)
        amplitude_c = processor.average_amplitude_spectra(captures)
        power_d, rms_d = processor.average_power_spectra(captures)
        np.testing.assert_allclose(spectrum_a, spectrum_b, atol=1e-12)
        self.assertAlmostEqual(amplitude_b[16], 0)
        self.assertAlmostEqual(amplitude_c[16], 0.3)
        self.assertAlmostEqual(power_d[16], 0.09)
        self.assertAlmostEqual(rms_d[16], 0.3)

    def test_snr_uses_selected_peak_and_noise_rms(self):
        capture = Capture(self.x, self.y)
        capture.frequency_khz = np.array([100, 105, 110, 200, 210, 315])
        # A stronger harmonic outside the signal band must not become the peak.
        capture.spectrum = np.array([1, 10j, 1, 1j, 3, 100], dtype=complex)
        processor = DataProcessor(capture, config=self.config)
        self.assertAlmostEqual(processor.snr_calc(),
                               20 * np.log10(10 / np.sqrt(5)))
        self.assertAlmostEqual(capture.noise_floor_v, np.sqrt(5))

    def test_snr_requires_fft_and_valid_separate_populated_bands(self):
        processor = DataProcessor(Capture(self.x, self.y), config=self.config)
        with self.assertRaisesRegex(ValueError, "Call dft"):
            processor.snr_calc()
        processor.dft()
        for signal_band, noise_band in (
            ((130, 120), (200, 250)), ((-1, 130), (200, 250)),
            ((120, np.nan), (200, 250)), ((120,), (200, 250)),
            ((120, 130), (125, 250)), ((120, 130), (600, 700)),
            ((120, 121), (200, 250)),
        ):
            with self.subTest(signal=signal_band, noise=noise_band):
                with self.assertRaises(ValueError):
                    self.config["snr"].update(signal_band_khz=signal_band, noise_band_khz=noise_band)
                    processor.snr_calc()

    def test_snr_handles_zero_signal_and_noise(self):
        capture = Capture(self.x, self.y)
        capture.frequency_khz = np.array([105, 200, 210])
        processor = DataProcessor(capture, config=self.config)
        for spectrum, expected in (([1, 0, 0], np.inf), ([0, 1, 1], -np.inf)):
            capture.spectrum = np.array(spectrum, dtype=complex)
            self.assertEqual(processor.snr_calc(), expected)
            self.assertEqual(capture.noise_floor_v, 0 if expected == np.inf else 1)
        capture.spectrum = np.zeros(3, dtype=complex)
        with self.assertRaisesRegex(ValueError, "undefined"):
            processor.snr_calc()
        self.assertIsNone(capture.noise_floor_v)

    def test_snr_accepts_explicit_spectra_without_modifying_capture(self):
        capture = Capture(self.x, self.y)
        capture.snr_db = 42.0
        capture.noise_floor_v = 7.0
        frequency = np.array([105, 200, 210])
        spectrum = np.array([10j, 1, 3])
        processor = DataProcessor(capture, config=self.config)
        expected = 20 * np.log10(10 / np.sqrt(5))
        for values in (spectrum, np.abs(spectrum)):
            self.assertAlmostEqual(
                processor.snr_calc(frequency_khz=frequency, spectrum=values), expected)
            self.assertEqual(capture.snr_db, 42.0)
            self.assertEqual(capture.noise_floor_v, 7.0)
        processor = DataProcessor(config=self.config)
        self.assertAlmostEqual(
            processor.snr_calc(frequency_khz=frequency, spectrum=spectrum), expected)
        for kwargs in ({}, {"frequency_khz": frequency}, {"spectrum": spectrum}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                processor.snr_calc(**kwargs)

    def test_snr_stores_infinities_and_dft_clears_previous_result(self):
        capture = Capture(self.x, self.y)
        capture.frequency_khz = np.array([105, 200, 210])
        processor = DataProcessor(capture, config=self.config)
        for values, expected in (([1, 0, 0], np.inf), ([0, 1, 1], -np.inf)):
            capture.spectrum = np.array(values)
            self.assertEqual(processor.snr_calc(), expected)
            self.assertEqual(capture.snr_db, expected)
        processor.dft()
        self.assertIsNone(capture.snr_db)
        self.assertIsNone(capture.noise_floor_v)


class PeakAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(DEFAULTS)
        self.capture = Capture([0, 1], [0, 0])
        self.processor = DataProcessor(self.capture, config=self.config)

    def spectrum(self, frequencies, amplitudes, phases=None):
        self.capture.frequency_khz = np.asarray(frequencies, dtype=float)
        amplitude = np.asarray(amplitudes, dtype=float)
        self.capture.spectrum = amplitude.astype(complex)
        if phases is not None:
            self.capture.spectrum *= np.exp(1j * np.asarray(phases))

    def test_interpolated_width_is_phase_independent_and_stored(self):
        self.spectrum([100, 102, 105, 109, 110], [0, 2, 8, 2, 0],
                      [0, 2, np.pi, -1, 0])
        self.assertAlmostEqual(self.processor.peak_fwhm(), 14 / 3)
        self.assertAlmostEqual(self.capture.fwhm, 14 / 3)

    def test_width_can_select_peak_in_band(self):
        self.spectrum([0, 1, 2, 3, 4, 5, 6], [0, 2, 0, 0, 10, 10, 0])
        self.assertAlmostEqual(self.processor.peak_fwhm(), 2)
        self.assertAlmostEqual(self.processor.peak_fwhm(band_khz=(0, 2)), 1)
        with self.assertRaisesRegex(ValueError, 'no frequency bins'):
            self.processor.peak_fwhm(band_khz=(10, 20))

    def test_width_rejects_missing_crossings_and_clears_previous_result(self):
        for amplitudes in ([1, 0.5, 0], [0, 0.5, 1], [0.8, 1, 0.8], [0, 0, 0]):
            with self.subTest(amplitudes=amplitudes):
                self.spectrum([0, 1, 2], amplitudes)
                self.capture.fwhm = 42
                with self.assertRaises(ValueError):
                    self.processor.peak_fwhm()
                self.assertIsNone(self.capture.fwhm)

    def test_width_is_a_dataclass_field_and_fft_invalidates_it(self):
        from dataclasses import fields
        self.assertIn('fwhm', [field.name for field in fields(Capture)])
        self.capture.fwhm = 42
        self.processor.dft()
        self.assertIsNone(self.capture.fwhm)

    def test_harmonics_use_signal_band_and_magnitudes(self):
        self.spectrum([0, 10, 20, 100, 105, 110, 200, 210, 220, 310, 315, 320],
                      [0, 0.2, 0, 0, 1, 0, 0, 0.5, 0, 0, 0.25, 0],
                      np.linspace(0, 2 * np.pi, 12))
        fundamental, harmonics = self.processor.harmonic_detection()
        self.assertEqual(fundamental, 105)
        self.assertEqual([h['order'] for h in harmonics], [2, 3])
        np.testing.assert_allclose([h['amplitude'] for h in harmonics], [0.5, 0.25])

    def test_explicit_harmonic_settings_override_config_and_missing_section_works(self):
        self.spectrum([100, 105, 110, 200, 210.4, 220], [0, 1, 0, 0, 0.2, 0])
        self.config['harmonic_detection'] = {'prominence': 0.5, 'tolerance_khz': 0.1}
        self.assertEqual(self.processor.harmonic_detection(), (105, []))
        self.assertEqual(len(self.processor.harmonic_detection(0.1, 0.5)[1]), 1)
        self.assertEqual(self.processor.harmonic_detection(0.1, 0.1), (105, []))
        del self.config['harmonic_detection']
        self.assertEqual(len(self.processor.harmonic_detection()[1]), 1)

    def test_harmonics_require_a_significant_fundamental_in_band(self):
        for amplitudes in ([0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0]):
            self.spectrum([100, 105, 110, 200, 210, 220], amplitudes)
            self.assertEqual(self.processor.harmonic_detection(), (None, []))

    def test_analysis_requires_valid_fft(self):
        for method in (self.processor.peak_fwhm, self.processor.harmonic_detection):
            with self.assertRaisesRegex(ValueError, 'Call dft'):
                method()
            for frequency, amplitude in (([], []), ([1, 0], [0, 1]),
                                         ([0, 1], [1]), ([0, np.nan], [0, 1]),
                                         ([0, 1], [0, np.inf])):
                with self.subTest(method=method.__name__, frequency=frequency):
                    self.spectrum(frequency, amplitude)
                    with self.assertRaises(ValueError):
                        method()
            self.capture.frequency_khz = None
            self.capture.spectrum = None

    def test_invalid_settings_are_rejected(self):
        self.spectrum([100, 105, 110], [0, 1, 0])
        for kwargs in ({'prominence': -1}, {'prominence': np.nan},
                       {'prominence': 2}, {'tolerance_khz': -1},
                       {'tolerance_khz': np.inf}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.processor.harmonic_detection(**kwargs)
        for band in ((110, 100), (-1, 100), (100,), (100, np.nan)):
            with self.subTest(band=band), self.assertRaises(ValueError):
                self.processor.peak_fwhm(band_khz=band)

    def test_detection_fields_follow_the_spectrum_lifecycle(self):
        self.assertIsNone(self.capture.fundamental_khz)
        self.assertIsNone(self.capture.harmonics)
        self.spectrum([100, 105, 110, 200, 210, 220], [0, 1, 0, 0, 0.5, 0])
        fundamental, harmonics = self.processor.harmonic_detection()
        self.assertEqual(self.capture.fundamental_khz, fundamental)
        self.assertEqual(self.capture.harmonics, harmonics)
        self.assertEqual(harmonics[0]['order'], 2)

        self.spectrum([100, 105, 110], [0, 1, 0])
        self.processor.harmonic_detection()
        self.assertEqual(self.capture.fundamental_khz, 105)
        self.assertEqual(self.capture.harmonics, [])

        self.spectrum([100, 105, 110], [0, 0, 0])
        self.assertEqual(self.processor.harmonic_detection(), (None, []))
        self.assertIsNone(self.capture.fundamental_khz)
        self.assertEqual(self.capture.harmonics, [])

        self.processor.dft()
        self.assertIsNone(self.capture.fundamental_khz)
        self.assertIsNone(self.capture.harmonics)

    def test_failed_detection_clears_previous_result(self):
        self.spectrum([100, 105, 110], [0, 1, 0])
        self.processor.harmonic_detection()
        with self.assertRaises(ValueError):
            self.processor.harmonic_detection(prominence=-1)
        self.assertIsNone(self.capture.fundamental_khz)
        self.assertIsNone(self.capture.harmonics)
