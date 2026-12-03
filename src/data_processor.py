"""Single-record FFT and the four protocol averaging methods."""

import numpy as np
from scipy.signal.windows import get_window
from scipy.signal import find_peaks
from dataclasses import dataclass

@dataclass
class Capture:
    """One measurement: time (s), voltage (V), and its normalized complex FFT."""
    time_s: np.ndarray
    voltage_v: np.ndarray
    frequency_khz: np.ndarray = None
    spectrum: np.ndarray = None

    def __post_init__(self):
        self.time_s = np.array(self.time_s, dtype=float, copy=True)
        self.voltage_v = np.array(self.voltage_v, dtype=float, copy=True)


class DataProcessor:
    def __init__(self, data, config):
        """Process a Capture directly; all record arrays live in data."""
        self.data = data
        self.config = config

    def dft(self):
        """Return (frequency_khz, normalized_complex_spectrum) on every call.

        np.abs(spectrum) gives one-sided peak amplitude in volts; phase is kept.
        No previous result is reused. Raw time and voltage arrays are unchanged.
        """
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
        if isinstance(padding, bool) or not isinstance(padding, (int, np.integer)) or padding < 1:
            raise ValueError("fft.padding_factor must be a positive integer")
        if not np.isfinite(window).all() or window.sum() <= 0:
            raise ValueError("FFT window must have a finite positive sum")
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
            if not np.isfinite(cutoff) or cutoff < 0:
                raise ValueError("fft.cutoff_khz must be finite and nonnegative")
            keep = frequency_khz <= cutoff
            frequency_khz = frequency_khz[keep]
            spectrum = spectrum[keep]

        self.data.frequency_khz = frequency_khz
        self.data.spectrum = spectrum
        return frequency_khz, spectrum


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

    def measure_spectrum(self, amplitude_v):
        """Measure peaks, RMS spectral noise and amplitude SNR in a chosen band.

        FWHM is measured in the amplitude spectrum above the RMS noise baseline.
        Missing peaks/crossings are reported as None, not invented widths.
        These frequency settings follow the waveform's debug time scaling.
        """
        frequency = self.data.frequency_khz
        settings = self.config["analysis"]
        waveform = self.config["waveform"]
        factor = waveform["debug_time_factor"] if waveform["one_second"] else 1
        expected_khz = waveform["fundamental_hz"] / factor / 1000
        search_khz = settings["peak_search_khz"] / factor
        low, high = np.asarray(settings["noise_band_khz"], dtype=float) / factor
        if not 0 <= low < high or search_khz <= 0:
            raise ValueError("Choose an increasing noise band and positive peak search width")
        if low < frequency[0] or high > frequency[-1]:
            raise ValueError("analysis.noise_band_khz must lie within the retained FFT range")
        noise_mask = (frequency >= low) & (frequency <= high)
        # Exclude the expected fundamental and harmonic neighborhoods.
        orders = [1] + list(settings["harmonic_orders"])
        if any(isinstance(order, bool) or not isinstance(order, int) or order < 1 for order in orders):
            raise ValueError("analysis.harmonic_orders must contain positive integers")
        orders = sorted(set(orders))
        for order in orders:
            noise_mask &= np.abs(frequency - order * expected_khz) > search_khz
        if not noise_mask.any():
            raise ValueError("Noise band contains no usable FFT bins; choose a signal-free band")
        noise = float(np.sqrt(np.mean(amplitude_v[noise_mask] ** 2)))
        peaks = []
        maxima, _ = find_peaks(amplitude_v)
        for order in orders:
            target = order * expected_khz
            candidates = maxima[np.abs(frequency[maxima] - target) <= search_khz]
            peak = {"order": order, "expected_khz": target, "frequency_khz": None,
                    "amplitude_v": None, "fwhm_khz": None, "snr_db": None,
                    "status": "not_observed"}
            if candidates.size:
                index = candidates[np.argmax(amplitude_v[candidates])]
                height = float(amplitude_v[index])
                # Avoid reporting a noise-only maximum as a measured harmonic.
                if height > 3 * noise:
                    peak.update(frequency_khz=float(frequency[index]), amplitude_v=height,
                                status="observed")
                    if noise > 0:
                        peak["snr_db"] = float(20 * np.log10(height / noise))
                    level = noise + (height - noise) / 2
                    left = index
                    right = index
                    while left > 0 and amplitude_v[left] > level:
                        left -= 1
                    while right < len(frequency) - 1 and amplitude_v[right] > level:
                        right += 1
                    if amplitude_v[left] <= level and amplitude_v[right] <= level:
                        f_left = np.interp(level, amplitude_v[left:left + 2], frequency[left:left + 2])
                        f_right = np.interp(level, amplitude_v[right - 1:right + 1][::-1],
                                            frequency[right - 1:right + 1][::-1])
                        peak["fwhm_khz"] = float(f_right - f_left)
            peaks.append(peak)
        fundamental = next(peak for peak in peaks if peak["order"] == 1)
        return {"noise_floor_v": noise, "noise_std_v": float(np.std(amplitude_v[noise_mask])),
                "noise_band_khz": [float(low), float(high)],
                "noise_bins": int(noise_mask.sum()), "fundamental": fundamental,
                "harmonics": peaks, "noise_statistic": "RMS spectral amplitude",
                "fwhm_convention": "amplitude half-height above RMS noise baseline",
                "peak_threshold": "greater than 3 times RMS spectral noise"}
