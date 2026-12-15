"""Single-record FFT and the four protocol averaging methods."""

from curses import wrapper

import numpy as np
from scipy.signal.windows import get_window
from dataclasses import dataclass
from scipy.signal import find_peaks

@dataclass
class Capture:
    """A waveform or averaged spectrum, with time in s and amplitudes in V."""
    time_s: np.ndarray | None = None
    voltage_v: np.ndarray | None = None
    frequency_khz: np.ndarray = None
    spectrum: np.ndarray = None
    snr_db: float = None
    fwhm: float | None = None
    fundamental_khz: float | None = None
    harmonics: list[dict] | None = None
    noise_floor_v: float | None = None
    amplitude_v: np.ndarray | None = None
    power_v2: np.ndarray | None = None

    def __post_init__(self):
        if self.time_s is not None:
            self.time_s = np.array(self.time_s, dtype=float, copy=True)
        if self.voltage_v is not None:
            self.voltage_v = np.array(self.voltage_v, dtype=float, copy=True)


class DataProcessor:
    def __init__(self, data=None, *, config):
        """Process a Capture with an already validated config; arrays live in data."""
        self.data = data if data is not None else Capture()
        self.config = config

    def dft(self):
        """Return (frequency_khz, normalized_complex_spectrum) on every call.

        np.abs(spectrum) gives one-sided peak amplitude in volts; phase is kept.
        No previous result is reused. Raw time and voltage arrays are unchanged.
        """
        if self.data is None or self.data.time_s is None or self.data.voltage_v is None:
            raise ValueError("Assign a Capture before calling dft()")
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
        self.data.amplitude_v = np.abs(spectrum)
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

        masks = []
        for name, band in (("signal", signal_band_khz), ("noise", noise_band_khz)):
            low, high = band
            mask = (frequency >= low) & (frequency <= high)
            if not mask.any():
                raise ValueError(f"{name} band contains no frequency bins")
            masks.append(mask)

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


    def peak_fwhm(self, *, band_khz=None):
        """Measure the strongest in-band peak at half its absolute amplitude.

        Interpolate crossings on the full frequency grid. Return the width
        in kHz, or None if either crossing is absent.
        """
        self.data.fwhm = None
        if self.data.frequency_khz is None or self.data.spectrum is None:
            raise ValueError("Call dft() before peak_fwhm()")
        x = np.asarray(self.data.frequency_khz)
        y = np.abs(self.data.spectrum)
        if (x.ndim != 1 or x.shape != y.shape or x.size == 0
                or not np.isfinite(x).all() or not np.isfinite(y).all()
                or np.any(x[1:] <= x[:-1])):
            raise ValueError("FWHM requires matching finite 1D arrays with increasing frequencies")

        candidates = np.arange(x.size)
        if band_khz is not None:
            low, high = band_khz
            if not (np.isfinite(low) and np.isfinite(high) and 0 <= low <= high):
                raise ValueError("Invalid FWHM search band")
            candidates = candidates[(x >= low) & (x <= high)]
            if not candidates.size:
                raise ValueError("FWHM band contains no frequency bins")

        peak = candidates[np.argmax(y[candidates])]
        half_max = y[peak] / 2

        left_bins = np.flatnonzero(y[:peak] <= half_max)
        right_bins = np.flatnonzero(y[peak + 1:] <= half_max)
        if y[peak] == 0 or not left_bins.size or not right_bins.size:
            return None

        def crossing(i):
            return x[i] + (
                (half_max - y[i])
                * (x[i + 1] - x[i])
                / (y[i + 1] - y[i])
            )

        # crossing() takes the lower-frequency bin of each bracketing pair.
        self.data.fwhm = float(crossing(peak + right_bins[0]) - crossing(left_bins[-1]))

        return self.data.fwhm


    def harmonic_detection(self, prominence=None, tolerance_khz=None):
        """Return and store the fundamental frequency and detected harmonics."""
        self.data.fundamental_khz = None
        self.data.harmonics = []

        settings = self.config.get("harmonic_detection", {})
        if prominence is None:
            prominence = settings.get("prominence", 0.1)
        if tolerance_khz is None:
            tolerance_khz = settings.get("tolerance_khz", 0.5)

        x = np.asarray(self.data.frequency_khz)
        y = np.abs(self.data.spectrum)
        low, high = self.config["snr"]["signal_band_khz"]

        peaks, _ = find_peaks(y, prominence=prominence * y.max())
        peaks = peaks[x[peaks] > 0]
        candidates = peaks[(x[peaks] >= low) & (x[peaks] <= high)]

        if candidates.size == 0:
            return None, self.data.harmonics

        fundamental = float(x[candidates[np.argmax(y[candidates])]])

        for index in peaks:
            frequency = float(x[index])
            order = int(round(frequency / fundamental))
            if order >= 2 and abs(frequency - order * fundamental) <= tolerance_khz:
                self.data.harmonics.append({
                    "order": order,
                    "frequency_khz": frequency,
                    "amplitude": float(y[index]),
                })

        self.data.fundamental_khz = fundamental
        return fundamental, self.data.harmonics

    @staticmethod
    def _mean_arrays(arrays):
        """Average one array at a time, including disk-backed capture arrays."""
        first = next(arrays)
        total = np.array(first, dtype=np.result_type(first, np.float64), copy=True)
        count = 1
        for values in arrays:
            if values.shape != total.shape:
                raise ValueError("Averaging requires matching array shapes")
            total += values
            count += 1
        return total / count

    def average_time_domain(self, captures):
        """A: store mean voltages and timestamps in data; call dft() next."""
        self.data.voltage_v = self._mean_arrays(capture.voltage_v for capture in captures.values())
        self.data.time_s = next(iter(captures.values())).time_s.copy()

    def average_complex_spectra(self, captures):
        """B: store the mean complex spectrum and its magnitude in data."""
        frequency = next(iter(captures.values())).frequency_khz.copy()
        self.data.frequency_khz = frequency
        self.data.spectrum = self._mean_arrays(capture.spectrum for capture in captures.values())
        self.data.amplitude_v = np.abs(self.data.spectrum)

    def average_amplitude_spectra(self, captures):
        """C: store mean spectral amplitudes in data.spectrum and amplitude_v."""
        frequency = next(iter(captures.values())).frequency_khz.copy()
        self.data.frequency_khz = frequency
        self.data.spectrum = self._mean_arrays(np.abs(capture.spectrum) for capture in captures.values())
        self.data.amplitude_v = self.data.spectrum

    def average_power_spectra(self, captures):
        """D: store mean squared amplitudes in power_v2 and RMS amplitudes in V."""
        frequency = next(iter(captures.values())).frequency_khz.copy()
        self.data.frequency_khz = frequency
        self.data.power_v2 = self._mean_arrays(
            np.abs(capture.spectrum) ** 2 for capture in captures.values()
        )
        self.data.spectrum = np.sqrt(self.data.power_v2)
        self.data.amplitude_v = self.data.spectrum
