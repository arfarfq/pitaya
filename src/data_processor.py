"""Single-record FFT and the four protocol averaging methods."""

from curses import wrapper

import numpy as np
from scipy.signal.windows import get_window
from dataclasses import dataclass
from scipy.signal import find_peaks

@dataclass
class Capture:
    """One measurement: time (s), voltage (V), and its normalized complex FFT."""
    time_s: np.ndarray
    voltage_v: np.ndarray
    frequency_khz: np.ndarray = None
    spectrum: np.ndarray = None
    snr_db: float = None
    fwhm: float | None = None
    fundamental_khz: float | None = None
    harmonics: list[dict] | None = None
    noise_floor_v: float | None = None

    def __post_init__(self):
        self.time_s = np.array(self.time_s, dtype=float, copy=True)
        self.voltage_v = np.array(self.voltage_v, dtype=float, copy=True)


class DataProcessor:
    def __init__(self, data=None, *, config):
        """Process a Capture directly; all record arrays live in data."""
        self.data = data
        self.config = config

    def dft(self):
        """Return (frequency_khz, normalized_complex_spectrum) on every call.

        np.abs(spectrum) gives one-sided peak amplitude in volts; phase is kept.
        No previous result is reused. Raw time and voltage arrays are unchanged.
        """
        if self.data is None:
            raise ValueError("Assign a Capture before calling dft()")
        self.data.snr_db = None
        self.data.noise_floor_v = None
        self.data.fwhm = None
        self.data.fundamental_khz = None
        self.data.harmonics = None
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

        With no arguments, update the attached Capture's snr_db and
        noise_floor_v (RMS spectral amplitude in the configured noise band).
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
            self.data.noise_floor_v = None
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
        a_noise = (0.0 if noise_scale == 0 else
                   float(noise_scale * np.sqrt(np.mean((noise / noise_scale) ** 2))))
        if noise_scale == 0:
            if a_peak == 0:
                raise ValueError("SNR is undefined when signal and noise amplitudes are zero")
            snr_db = np.inf
        elif a_peak == 0:
            snr_db = -np.inf
        else:
            snr_db = 20 * (np.log10(a_peak) - np.log10(a_noise))
        if use_capture:
            self.data.snr_db = snr_db
            self.data.noise_floor_v = a_noise
        return snr_db


    def _amplitude_spectrum(self):
        """Validate the attached FFT and return its frequency and magnitude."""
        if self.data is None:
            raise ValueError("Assign a Capture and call dft() first")
        if self.data.frequency_khz is None or self.data.spectrum is None:
            raise ValueError("Call dft() first")
        frequency = np.asarray(self.data.frequency_khz)
        amplitude = np.abs(self.data.spectrum)
        if (frequency.ndim != 1 or amplitude.ndim != 1
                or frequency.shape != amplitude.shape or frequency.size < 2
                or not np.isfinite(frequency).all()
                or not np.isfinite(amplitude).all()
                or np.any(np.diff(frequency) <= 0)):
            raise ValueError("FFT requires matching finite 1D arrays with increasing frequencies")
        return frequency, amplitude

    @staticmethod
    def _frequency_band_mask(frequency, band_khz):
        bounds = np.asarray(band_khz, dtype=float)
        if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                or not 0 <= bounds[0] < bounds[1]):
            raise ValueError("Frequency band must contain finite bounds 0 <= low < high in kHz")
        return (frequency >= bounds[0]) & (frequency <= bounds[1])

    def peak_fwhm(self, *, band_khz=None):
        """Return and store amplitude FWHM in kHz for the strongest peak.

        Optionally select the peak within an inclusive frequency band; crossings
        use the full spectrum. Half maximum is relative to zero, so subtract any
        background first. Missing crossings or a zero spectrum raise ValueError.
        """
        if self.data is not None:
            self.data.fwhm = None
        x, y = self._amplitude_spectrum()
        candidates = np.arange(x.size)
        if band_khz is not None:
            candidates = candidates[self._frequency_band_mask(x, band_khz)]
        if candidates.size == 0:
            raise ValueError("Peak band contains no frequency bins")
        peak = candidates[np.argmax(y[candidates])]
        if y[peak] == 0:
            raise ValueError("FWHM is undefined for a zero peak")
        half_max = y[peak] / 2
        left = np.flatnonzero(y[:peak] <= half_max)
        right = np.flatnonzero(y[peak + 1:] <= half_max)
        if not left.size or not right.size:
            raise ValueError("FWHM requires half-maximum crossings on both sides of the peak")
        i = left[-1]
        j = peak + 1 + right[0]

        def crossing(a, b):
            return x[a] + (half_max - y[a]) * (x[b] - x[a]) / (y[b] - y[a])

        width = float(crossing(j - 1, j) - crossing(i, i + 1))
        self.data.fwhm = width
        return width

    def harmonic_detection(self, prominence=None, tolerance_khz=None):
        """Return and store (fundamental_khz, harmonics) from FFT magnitudes.

        Choose the strongest significant peak in snr.signal_band_khz as the
        fundamental. No qualifying peak returns (None, []). Arguments override
        harmonic_detection settings; absent settings default to 0.1 and 0.5 kHz.
        Prominence is a fraction of the largest magnitude in the full spectrum.
        """
        if self.data is not None:
            self.data.fundamental_khz = None
            self.data.harmonics = None
        settings = self.config.get("harmonic_detection", {})
        if prominence is None:
            prominence = settings.get("prominence", 0.1)
        if tolerance_khz is None:
            tolerance_khz = settings.get("tolerance_khz", 0.5)
        if not np.isfinite(prominence) or not 0 <= prominence <= 1:
            raise ValueError("prominence must be a finite fraction between 0 and 1")
        if not np.isfinite(tolerance_khz) or tolerance_khz < 0:
            raise ValueError("tolerance_khz must be finite and nonnegative")
        frequencies, amplitude = self._amplitude_spectrum()
        band = self._frequency_band_mask(
            frequencies, self.config["snr"]["signal_band_khz"])
        peaks, _ = find_peaks(amplitude, prominence=prominence * amplitude.max())
        peaks = peaks[frequencies[peaks] > 0]
        candidates = peaks[band[peaks]]
        if candidates.size == 0:
            self.data.harmonics = []
            return None, self.data.harmonics
        fundamental_index = candidates[np.argmax(amplitude[candidates])]
        fundamental_freq = frequencies[fundamental_index]
        harmonics = []
        for index in peaks:
            freq = frequencies[index]
            order = int(round(freq / fundamental_freq))
            if order >= 2 and abs(freq - order * fundamental_freq) <= tolerance_khz:
                harmonics.append({
                    "order": order,
                    "frequency_khz": float(freq),
                    "amplitude": float(amplitude[index]),
                })
        self.data.fundamental_khz = float(fundamental_freq)
        self.data.harmonics = harmonics
        return self.data.fundamental_khz, self.data.harmonics

    def average_time_domain(self, captures):
        """A: average capture voltages; call dft() on the result next."""

        voltage_matrix = np.stack([
            capture.voltage_v for capture in captures.values()
        ])
        return voltage_matrix.mean(axis=0)

    def average_complex_spectra(self, captures):
        """B: average normalized complex FFTs, then take the magnitude."""

        spectra_matrix = np.stack([
            capture.spectrum for capture in captures.values()
        ])

        spectrum_mean = spectra_matrix.mean(axis=0)
        amplitude_mean = np.abs(spectrum_mean)
        return spectrum_mean, amplitude_mean

    def average_amplitude_spectra(self, captures):
        """C: take each spectrum's magnitude, then average."""
        spectra_matrix = np.stack([
            capture.spectrum for capture in captures.values()
        ])
        return np.abs(spectra_matrix).mean(axis=0)

    def average_power_spectra(self, captures):
        """D: average squared amplitudes (V²) and return RMS amplitude (V)."""
        spectra_matrix = np.stack([
            capture.spectrum for capture in captures.values()
        ])
        power_mean = (np.abs(spectra_matrix) ** 2).mean(axis=0)
        amplitude_rms = np.sqrt(power_mean)
        return power_mean, amplitude_rms
