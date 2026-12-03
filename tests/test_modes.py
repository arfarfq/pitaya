from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import main
from src.data_processor import Capture, DataProcessor
from src.results import load_results
from src.transient import RecordTransient


class ModeTests(unittest.TestCase):
    def setUp(self):
        self.config = deepcopy(main.DEFAULTS)
        self.config['mode'] = 'Dummy'
        self.config['plot']['enabled'] = False
        self.config['output']['save_data'] = False
        self.config['averaging'].update(N=4, counts=[1, 4])
        self.config['noise'].update(enabled=True, seed=42, snr_db=10)

    def test_dummy_fresh_reproducible_noise_and_coherent_gain(self):
        with patch('socket.create_connection', side_effect=AssertionError('Unexpected hardware')):
            first = main.main(self.config)
            second = main.main(self.config)
        np.testing.assert_array_equal(first['captures'][0].voltage_v, second['captures'][0].voltage_v)
        self.assertFalse(np.array_equal(first['captures'][0].voltage_v, first['captures'][1].voltage_v))
        coherent = first['summary'].query("method == 'A'")
        gain = coherent.iloc[-1].snr_db - coherent.iloc[0].snr_db
        self.assertAlmostEqual(gain, 10 * np.log10(4), delta=2)
        np.testing.assert_allclose(first['average_capture'].spectrum, first['spectrum_complex'], atol=1e-12)
        self.assertIsNone(first['acquisition_time_s'])

    def test_experimental_uploads_then_captures_every_record_on_one_instance(self):
        self.config['mode'] = 'Experimental'
        time_s = np.arange(16384) * (0.01 / 16384)
        voltage = 0.1 * np.sin(2 * np.pi * 105000 * time_s)
        order = []
        uploaded = []
        instances = []
        def upload(recorder, samples):
            order.append('upload')
            uploaded.append(samples.copy())
            instances.append(recorder)
        def capture(recorder):
            order.append('capture')
            return time_s, voltage
        with patch.object(RecordTransient, 'upload_signal', upload), patch.object(RecordTransient, 'capture_signal', capture):
            result = main.main(self.config)
        self.assertEqual(order, ['upload', 'capture'] * 4)
        self.assertTrue(all(recorder is instances[0] for recorder in instances))
        self.assertFalse(np.array_equal(uploaded[0], uploaded[1]))
        self.assertGreater(result['acquisition_time_s'], 0)

    def test_noise_sweep_and_debug_sine(self):
        self.config['study'].update(enabled=True, snr_db=[None, 20, 10, 0])
        self.config['averaging'].update(N=1, counts=[1])
        self.config['waveform'].update(type='sine', one_second=True)
        with patch('socket.create_connection', side_effect=AssertionError('Unexpected hardware')):
            result = main.main(self.config)
        self.assertEqual(len(result['runs']), 4)
        self.assertFalse(result['runs'][0]['config']['noise']['enabled'])
        self.assertEqual([run['config']['noise']['snr_db'] for run in result['runs'][1:]], [20, 10, 0])
        fundamental = result['measurements']['A']['fundamental']
        self.assertAlmostEqual(fundamental['frequency_khz'], 1.05, delta=0.005)
        self.assertGreater(result['captures'][0].time_s[-1], 0.99)

    def test_save_reload_complex_arrays_settings_and_figures(self):
        with tempfile.TemporaryDirectory() as folder:
            self.config['output'].update(save_data=True, directory=folder)
            result = main.main(self.config)
            directory = result['result_directory']
            loaded = load_results(directory)
            for name in ['config.yaml', 'metadata.json', 'data.npz', 'measurements.csv',
                         'measurements.json', 'harmonics.csv', 'spectrum.csv', 'report.md',
                         'averaging.png', 'snr_study.png', 'generated_reference.png']:
                self.assertTrue((directory / name).is_file(), name)
            np.testing.assert_array_equal(result['average_capture'].spectrum, loaded['average_capture'].spectrum)
            np.testing.assert_array_equal(result['captures'][0].voltage_v, loaded['captures'][0].voltage_v)
            self.assertEqual(loaded['config'], self.config)
            self.assertEqual(loaded['metadata']['reference']['normalization_factor'], result['reference']['normalization_factor'])
            self.assertIn('rng_state_before', loaded['reference'])
            pd.testing.assert_frame_equal(result['summary'], loaded['summary'], check_dtype=False, atol=1e-12)

    def test_saved_data_does_not_instantiate_recorder_and_resolves_paths(self):
        self.config['mode'] = 'Saved_Data_Mode'
        self.config['averaging'].update(N=1, counts=[1, 4])
        with tempfile.TemporaryDirectory() as folder:
            self.config['saved_data']['directory'] = folder
            time_s = np.arange(16384) * (0.01 / 16384)
            pd.DataFrame({'time_s': time_s, 'voltage_v': np.sin(2 * np.pi * 105000 * time_s)}).to_csv(Path(folder)/'capture_1.csv',index=False)
            with patch('main.RecordTransient', side_effect=AssertionError('Unexpected generation')):
                result = main.main(self.config)
            self.assertEqual(result['skipped_counts'], [4])
            self.assertIsNone(result['reference'])
        self.config['study']['enabled'] = True
        with self.assertRaisesRegex(ValueError, 'separately labeled'):
            main.main(self.config)

    def test_invalid_mode_counts_and_noise_band(self):
        self.config['mode'] = 'invalid'
        with self.assertRaises(ValueError):
            main.main(self.config)
        self.config['mode'] = 'Dummy'
        for count in (0, -1, True, 1.5):
            self.config['averaging']['N'] = count
            with self.subTest(count=count), self.assertRaises(ValueError):
                main.main(self.config)
        self.config['averaging']['N'] = 1
        self.config['analysis']['noise_band_khz'] = [900, 1000]
        with self.assertRaisesRegex(ValueError, 'FFT range'):
            main.main(self.config)


class MeasurementTests(unittest.TestCase):
    def test_known_peak_noise_and_fwhm(self):
        config = deepcopy(main.DEFAULTS)
        config['waveform']['fundamental_hz'] = 100000
        config['analysis'].update(noise_band_khz=[200, 220], peak_search_khz=5, harmonic_orders=[1, 3])
        capture = Capture([0, 1], [0, 0])
        capture.frequency_khz = np.arange(0, 401, 0.1)
        # A triangular spectral peak with a known 2 kHz FWHM above a flat floor.
        amplitude = 0.01 + np.maximum(0, 1 - abs(capture.frequency_khz - 100) / 2)
        measurement = DataProcessor(capture, config).measure_spectrum(amplitude)
        fundamental = measurement['fundamental']
        self.assertAlmostEqual(measurement['noise_floor_v'], 0.01)
        self.assertAlmostEqual(fundamental['frequency_khz'], 100)
        self.assertAlmostEqual(fundamental['amplitude_v'], 1.01)
        self.assertAlmostEqual(fundamental['fwhm_khz'], 2)
        self.assertAlmostEqual(fundamental['snr_db'], 20 * np.log10(101))
        self.assertIsNone(measurement['harmonics'][1]['amplitude_v'])
