"""Single-record FFT and the four protocol averaging methods."""

from curses import wrapper

import numpy as np
from scipy.signal.windows import get_window
from dataclasses import dataclass
import time
from functools import wraps


@dataclass
class Capture:
    """One measurement: time (s), voltage (V), and its normalized complex FFT."""
    time_s: np.ndarray
    voltage_v: np.ndarray
    frequency_khz: np.ndarray = None
    spectrum: np.ndarray = None
    snr_db: float = None

    def __post_init__(self):
        self.time_s = np.array(self.time_s, dtype=float, copy=True)
        self.voltage_v = np.array(self.voltage_v, dtype=float, copy=True)


class DataProcessor:
    def __init__(self, data=None, *, config):
        """Process a Capture directly; all record arrays live in data."""
        self.data = data
        self.config = config

    def timer(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - start
                print(f"{func.__name__} took {elapsed:.4f} seconds")
        return wrapper

    def dft(self):
        """Return (frequency_khz, normalized_complex_spectrum) on every call.

        np.abs(spectrum) gives one-sided peak amplitude in volts; phase is kept.
        No previous result is reused. Raw time and voltage arrays are unchanged.
        """
        if self.data is None:
            raise ValueError("Assign a Capture before calling dft()")
        self.data.snr_db = None
        settings = self.config["fft"]
        time_s = self.data.time_s
        voltage_v = self.data.voltage_v
        n = voltage_v.size
        if time_s.ndim != 1 or voltage_v.ndim != 1 or time_s.size != n or n < 2:
            raise ValueError("Time and voltage must be matching 1D arrays with at least two samples")
        if not np.isfinite(time_s).all() or not np.isfinite(voltage_v).all():
            raise ValueError("Time and voltage must contain finite values")

        # 1. Find the sample interval and check that samples are evenly spaced.
        intervals = np.diff(time_s)
        dt = intervals.mean()

        if np.any(intervals <= 0) or not np.allclose(
            intervals, dt, rtol=0.001, atol=0):
            raise ValueError("FFT requires increasing, evenly spaced timestamps")

        # 2. Remove the DC offset and apply the window.
        signal = voltage_v - voltage_v.mean()
        window = get_window(settings.get("window"), n)

        # 3. Calculate the complex FFT. Padding only refines the displayed bins.
        padding = settings.get("padding_factor", 1)
        n_fft = padding * n
        spectrum = np.fft.rfft(signal * window, n=n_fft)
        frequency_khz = np.fft.rfftfreq(n_fft, d=dt) / 1000

        # 4. Normalize while keeping phase; do not double DC or Nyquist.
        spectrum = 2 * spectrum / window.sum()
        spectrum[0] /= 2
        if n_fft % 2 == 0:
            spectrum[-1] /= 2

        # 5. Select the requested frequency range.
        cutoff = settings.get("cutoff_khz")
        if cutoff is not None:

            keep = frequency_khz <= cutoff
            frequency_khz = frequency_khz[keep]
            spectrum = spectrum[keep]

        self.data.frequency_khz = frequency_khz
        self.data.spectrum = spectrum
        return frequency_khz, spectrum

    def snr_calc(self, *, frequency_khz=None, spectrum=None):
        """Return spectral SNR in dB following protocol.

        Both bands are inclusive (low, high) frequency pairs in kHz. Choose
        the signal band around the fundamental and a separate noise band free
        of signal peaks, harmonics, and leakage. The noise statistic is RMS
        spectral amplitude: SNR = 20*log10(peak amplitude / noise RMS).
        Use the same bands and FFT settings when comparing captures.

        With no arguments, use the attached Capture and update its snr_db.
        Alternatively, provide both frequency_khz and spectrum to measure an
        averaged complex or amplitude spectrum without modifying a Capture.
        For method D, supply RMS amplitude in V, not squared amplitude in V².

        Zero noise gives +inf for a nonzero peak; a zero peak with nonzero
        noise gives -inf. Two zero amplitudes make SNR undefined and raise.
        """
        signal_band_khz = self.config["snr"]["signal_band_khz"]
        noise_band_khz = self.config["snr"]["noise_band_khz"]

        use_capture = frequency_khz is None and spectrum is None
        if use_capture:
            if self.data is None:
                raise ValueError("Provide a Capture or both frequency_khz and spectrum")
            self.data.snr_db = None
            frequency_khz = self.data.frequency_khz
            spectrum = self.data.spectrum
            if frequency_khz is None or spectrum is None:
                raise ValueError("Call dft() before snr_calc()")
        elif frequency_khz is None or spectrum is None:
            raise ValueError("Provide both frequency_khz and spectrum")
        frequency = np.asarray(frequency_khz)
        amplitude = np.abs(spectrum)
        if (frequency.ndim != 1 or amplitude.ndim != 1
                or frequency.shape != amplitude.shape
                or not np.isfinite(frequency).all()
                or not np.isfinite(amplitude).all()):
            raise ValueError("Frequency and spectrum must be matching finite 1D arrays")

        bands = []
        masks = []
        for name, band in (("signal", signal_band_khz), ("noise", noise_band_khz)):
            bounds = np.asarray(band, dtype=float)
            if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                    or not 0 <= bounds[0] < bounds[1]):
                raise ValueError(f"{name} band must contain finite bounds 0 <= low < high in kHz")
            mask = (frequency >= bounds[0]) & (frequency <= bounds[1])
            if not mask.any():
                raise ValueError(f"{name} band contains no frequency bins")
            bands.append(bounds)
            masks.append(mask)
        if max(bands[0][0], bands[1][0]) <= min(bands[0][1], bands[1][1]):
            raise ValueError("Signal and noise bands must not overlap")

        a_peak = amplitude[masks[0]].max()
        noise = amplitude[masks[1]]
        # Scale the RMS calculation to avoid overflow/underflow from squaring.
        noise_scale = noise.max()
        if noise_scale == 0:
            if a_peak == 0:
                raise ValueError("SNR is undefined when signal and noise amplitudes are zero")
            snr_db = np.inf
        elif a_peak == 0:
            snr_db = -np.inf
        else:
            a_noise = noise_scale * np.sqrt(np.mean((noise / noise_scale) ** 2))
            snr_db = 20 * (np.log10(a_peak) - np.log10(a_noise))
        if use_capture:
            self.data.snr_db = snr_db
        return snr_db

    @timer
    def average_time_domain(self, captures):
        """A: average capture voltages; call dft() on the result next."""

        voltage_matrix = np.stack([
            capture.voltage_v for capture in captures.values()
        ])
        return voltage_matrix.mean(axis=0)

    @timer
    def average_complex_spectra(self, captures):
        """B: average normalized complex FFTs, then take the magnitude."""

        spectra_matrix = np.stack([
            capture.spectrum for capture in captures.values()
        ])

        spectrum_mean = spectra_matrix.mean(axis=0)
        amplitude_mean = np.abs(spectrum_mean)
        return spectrum_mean, amplitude_mean

    @timer
    def average_amplitude_spectra(self, captures):
        """C: take each spectrum's magnitude, then average."""
        spectra_matrix = np.stack([
            capture.spectrum for capture in captures.values()
        ])
        return np.abs(spectra_matrix).mean(axis=0)

    @timer
    def average_power_spectra(self, captures):
        """D: average squared amplitudes (V²) and return RMS amplitude (V)."""
        spectra_matrix = np.stack([
            capture.spectrum for capture in captures.values()
        ])
        power_mean = (np.abs(spectra_matrix) ** 2).mean(axis=0)
        amplitude_rms = np.sqrt(power_mean)
        return power_mean, amplitude_rms
