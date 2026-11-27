"""FFT analysis of captured time (seconds) and voltage (volts) arrays."""

from copy import deepcopy
from numbers import Integral, Real

import numpy as np
from scipy.signal import detrend as detrend_signal
from scipy.signal.windows import get_window


class DataProcessor:
    """Process one capture using a fixed copy of its configuration.

    Construction copies the input only. The first dft() call reads config['fft'],
    prepares the signal/window and calculates the spectrum. Later calls return
    the cached frequency (kHz) and one-sided peak amplitude (V) arrays.
    """

    def __init__(self, x, y, config):
        self._config = deepcopy(config)
        self.x, self.y = self._prepare_capture(x, y)
        self.dft_freq = None
        self.dft_mag = None

    @staticmethod
    def _prepare_capture(x, y):
        x = np.array(x, dtype=float, copy=True)
        y = np.array(y, dtype=float, copy=True)
        if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2:
            raise ValueError("x and y must be matching one-dimensional arrays with at least two samples")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("x and y must contain only finite samples")
        intervals = np.diff(x)
        if not np.isfinite(intervals).all() or np.any(intervals <= 0) or not np.isfinite(intervals.mean()):
            raise ValueError("timestamps must be strictly increasing with finite sampling intervals")
        # Keep cached results consistent even if the caller later edits its arrays.
        x.setflags(write=False)
        y.setflags(write=False)
        return x, y

    @property
    def config(self):
        """Return a copy: changing FFT settings requires a new processor."""
        return deepcopy(self._config)

    @property
    def dt_seconds(self):
        """Assume uniform sampling; retain timestamps without resampling."""
        return float(np.diff(self.x).mean())

    @property
    def padding_factor(self):
        return self._config["fft"]["padding_factor"]

    @property
    def cutoff_khz(self):
        return self._config["fft"]["cutoff_khz"]

    def dft(self):
        """Return cached (frequency_khz, amplitude_v), using config['fft'].

        FFT length overrides padding_factor when supplied. Padding refines bin
        spacing without improving physical resolution. A null cutoff retains
        the full spectrum. Windowing/detrending never modify the raw input.
        """
        if self.dft_freq is not None:
            return self.dft_freq, self.dft_mag

        fft = self._config["fft"]
        n = self.y.size
        n_fft = fft.get("fft_length")
        if n_fft is None:
            padding = self.padding_factor
            if isinstance(padding, bool) or not isinstance(padding, Integral) or padding < 1:
                raise ValueError("fft.padding_factor must be a positive integer")
            n_fft = int(padding) * n
        if isinstance(n_fft, bool) or not isinstance(n_fft, Integral) or n_fft < n:
            raise ValueError("fft.fft_length must be an integer at least as large as the capture")
        n_fft = int(n_fft)

        cutoff = self.cutoff_khz
        if cutoff is not None and (isinstance(cutoff, bool) or not isinstance(cutoff, Real)
                                   or not np.isfinite(cutoff) or cutoff < 0):
            raise ValueError("fft.cutoff_khz must be finite and nonnegative, or None")

        # Prepare a local analysis signal so the stored voltage stays unchanged.
        mode = fft.get("detrend", "constant")
        if mode == "none":
            signal = self.y
        elif mode == "constant":
            signal = self.y - self.y.mean()
        elif mode == "linear":
            signal = detrend_signal(self.y, type="linear")
        else:
            raise ValueError("fft.detrend must be 'none', 'constant', or 'linear'")

        name = fft.get("window", "blackmanharris")
        parameter = fft.get("window_parameter")
        specification = name if parameter is None else (name, parameter)
        window = get_window(specification, n, fftbins=not fft.get("window_symmetric", True))
        gain = window.sum()
        if not np.isfinite(window).all() or not np.isfinite(gain) or gain == 0:
            raise ValueError("FFT window must be finite and have nonzero gain")

        spectrum = np.fft.rfft(signal * window, n=n_fft)
        # Recover peak amplitude; DC and even-length Nyquist are not doubled.
        amplitude = 2 * np.abs(spectrum) / gain
        amplitude[0] /= 2
        if n_fft % 2 == 0:
            amplitude[-1] /= 2
        frequencies = np.fft.rfftfreq(n_fft, d=self.dt_seconds) / 1e3
        keep = np.ones(frequencies.size, dtype=bool) if cutoff is None else frequencies <= cutoff

        # Publish complete results only after all validation/calculation succeeds.
        self.dft_freq, self.dft_mag = frequencies[keep], amplitude[keep]
        return self.dft_freq, self.dft_mag
