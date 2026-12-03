"""Class interface for preparing, uploading and capturing a transient.

Time is in seconds, voltage in volts, and frequency in Hz. Generated samples
are normalized to [-1, 1]; returned waveform/capture data is in physical volts.
Waveform generation, SCPI communication, CSV saving and plotting live here.
"""

from copy import deepcopy
import math
from pathlib import Path
import socket
import time

import numpy as np
import matplotlib.pyplot as plt


class RecordTransient:
    """Manage preparation, upload and capture of one transient experiment."""

    def __init__(self, config, rng=None):
        """Keep an independent configuration and random generator; perform no I/O."""
        # Later edits to the caller's dictionary must not change this experiment.
        self.config = deepcopy(config)
        # Reuse this generator so successive runs get fresh, reproducible noise.
        self.rng = rng if rng is not None else np.random.default_rng(config["noise"]["seed"])
        waveform = self.config["waveform"]
        self.factor = waveform["debug_time_factor"] if waveform["one_second"] else 1
        if not math.isfinite(self.factor) or self.factor <= 0:
            raise ValueError("debug_time_factor must be finite and positive")
        self.duration_s = waveform["duration_s"] * self.factor
        # Keep normalized generator samples separate from physical voltages.
        self.generated_time_s = None
        self.generated_samples = None
        self.time_s = None
        self.voltage_v = None
        self.normalization_factor = 1.0
        self.noise_sigma = 0.0

    # Waveform preparation.

    def validate_duration(self, duration_s):
        """Check the duration against configured protocol/debug limits."""
        if not math.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("duration_s must be finite and positive")
        waveform = self.config["waveform"]
        lower = waveform["min_duration_s"] * self.factor
        upper = waveform["max_duration_s"] * self.factor
        if not lower <= duration_s <= upper:
            raise ValueError(f"duration_s must be between {lower:g} and {upper:g}")

    def generate_triangle(self):
        """Return time samples and a normalized exponentially decaying triangle."""
        waveform = self.config["waveform"]
        duration_s = self.duration_s
        tau_s = waveform["decay_time_s"] * self.factor
        phase_rad = waveform["phase_rad"]

        # Stretching time and reducing frequency together preserves cycle count.
        fundamental_hz = waveform["fundamental_hz"] / self.factor
        waveform_samples = waveform["samples"]
        self.validate_duration(duration_s)
        if not math.isfinite(tau_s) or tau_s <= 0:
            raise ValueError("tau_s must be finite and positive")
        if not math.isfinite(phase_rad):
            raise ValueError("phase_rad must be finite")
        if not math.isfinite(fundamental_hz) or fundamental_hz <= 0:
            raise ValueError("fundamental_hz must be finite and positive")
        # Exclude the endpoint: the uploaded buffer represents exactly one period.
        time_s = np.arange(waveform_samples) * (duration_s / waveform_samples)
        # arcsin(sin(...)) produces a triangle; 2/pi gives unit peak amplitude.
        triangle = (2 / np.pi) * np.arcsin(
            np.sin(2 * np.pi * fundamental_hz * time_s + phase_rad)
        )
        # Apply the decaying envelope here; the DAC amplitude is applied later.
        return time_s, np.exp(-time_s / tau_s) * triangle

    def generate_sine(self):
        """Return the decaying sinusoidal control on the same generator grid."""
        time_s, _ = self.generate_triangle()  # reuse time-grid and parameter checks
        waveform = self.config["waveform"]
        frequency = waveform["fundamental_hz"] / self.factor
        tau = waveform["decay_time_s"] * self.factor
        samples = np.exp(-time_s / tau) * np.sin(
            2 * np.pi * frequency * time_s + waveform["phase_rad"])
        return time_s, samples

    def generate_square(self, start_s, width_s, high, low):
        """Return a control pulse with explicit timing (seconds) and normalized levels."""
        self.validate_duration(self.duration_s)
        duration_s = self.duration_s
        waveform_samples = self.config["waveform"]["samples"]
        if not math.isfinite(start_s) or not 0 <= start_s < duration_s:
            raise ValueError("start_s must be within the waveform duration")
        if not math.isfinite(width_s) or not 0 < width_s <= duration_s - start_s:
            raise ValueError("width_s must be positive and fit within the waveform")
        if not all(math.isfinite(level) and -1 <= level <= 1 for level in (high, low)):
            raise ValueError("high and low must be finite normalized levels in [-1, 1]")

        time_s = np.arange(waveform_samples) * (duration_s / waveform_samples)
        active = (time_s >= start_s) & (time_s < start_s + width_s)
        square = np.where(active, high, low)
        return time_s, square

    def add_white_noise(self, samples):
        """Add independent Gaussian noise, scaling signal and noise together to preserve SNR."""
        noise = self.config["noise"]
        snr_db = noise["snr_db"]
        headroom_sigma = noise["headroom_sigma"]
        rng = self.rng
        samples = np.asarray(samples, dtype=float)

        if samples.ndim != 1 or samples.size == 0 or not np.all(np.isfinite(samples)):
            raise ValueError("samples must be a nonempty, finite one-dimensional array")
        if np.any(np.abs(samples) > 1):
            raise ValueError("noiseless samples must be within [-1, 1]")
        if not math.isfinite(snr_db):
            raise ValueError("snr_db must be finite")
        
        # SNR = 20*log10(signal_RMS/noise_RMS); zero-mean noise has RMS = sigma.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            sigma = np.sqrt(np.mean(samples ** 2)) * np.power(10.0, -snr_db / 20)

        if not math.isfinite(headroom_sigma) or headroom_sigma <= 0:
            raise ValueError("headroom_sigma must be finite and positive")
        
        # Use a fixed scale for this waveform/SNR, not each realization's maximum.
        scale = 1.0 + headroom_sigma * sigma

        if not math.isfinite(scale) or (sigma == 0 and np.any(samples)):
            raise ValueError("snr_db is outside the supported numerical range")

        # Scale both components equally to preserve their requested SNR.
        noisy = (samples + rng.normal(0.0, sigma, samples.shape)) / scale

        # Gaussian noise is unbounded: reject rare overflows instead of clipping.
        if not np.all(np.isfinite(noisy)) or np.any(np.abs(noisy) > 1):
            raise ValueError("noisy waveform exceeds DAC range; use a higher SNR")

        self.normalization_factor = float(scale)
        self.noise_sigma = float(sigma)
        return noisy

    def prepare_signal(self):
        """Store and return (generated_time_s, normalized_samples), without I/O."""
        if self.config["waveform"]["samples"] != 16_384:
            raise ValueError("The standard hardware waveform buffer requires 16384 samples")
        # A new preparation invalidates data from the previous run.
        self.generated_time_s = self.generated_samples = None
        self.time_s = self.voltage_v = None
        self.normalization_factor = 1.0
        self.noise_sigma = 0.0
        waveform_type = self.config["waveform"].get("type", "triangle")
        if waveform_type == "triangle":
            times, samples = self.generate_triangle()
        elif waveform_type == "sine":
            times, samples = self.generate_sine()
        else:
            raise ValueError("waveform.type must be triangle or sine")
        if self.config["noise"]["enabled"]:
            samples = self.add_white_noise(samples)
        self.generated_time_s, self.generated_samples = times, samples
        return times, samples

    # Hardware: upload first, then arm before triggering playback.

    def upload_signal(self, samples):
        """Upload/configure one OUT1 burst; leave the output off until capture."""
        connection = self.config["connection"]
        host, port = connection["host"], connection["port"]
        socket_timeout_s = connection["socket_timeout_s"]
        duration_s = self.duration_s
        amplitude_v = self.config["waveform"]["amplitude_v"]
        self.validate_duration(duration_s)

        samples = np.asarray(samples, dtype=float)
        if not math.isfinite(amplitude_v) or not 0 < amplitude_v <= 1:
            raise ValueError("amplitude_v must be greater than 0 and at most 1 V")
        # The standard arbitrary waveform buffer has a fixed hardware length.
        if samples.shape != (16_384,) or not np.isfinite(samples).all():
            raise ValueError("samples must contain 16384 finite values")
        if np.any(np.abs(samples) > 1):
            raise ValueError("samples must be within [-1, 1]")

        waveform = ",".join(f"{sample:.9g}" for sample in samples)

        with socket.create_connection((host, port), timeout=socket_timeout_s) as sock:
            def send(command):
                # Each SCPI command is an ASCII line terminated by CRLF.
                sock.sendall((command + "\r\n").encode("ascii"))

            try:
                send("OUTPUT1:STATE OFF")

                send("SOUR1:FUNC ARBITRARY")
                send(f"SOUR1:TRAC:DATA:DATA {waveform}")
                # The buffer contains all f0*T oscillations; it plays at 1/T Hz.
                send(f"SOUR1:FREQ:FIX {1 / duration_s:.12f}")
                send(f"SOUR1:VOLT {amplitude_v:g}")
                send("SOUR1:VOLT:OFFS 0")
                send("SOUR1:PHAS 0")

                # One burst cycle plays the entire uploaded buffer, including
                # all of its triangle oscillations. NOR=1 prevents repeated bursts.
                send("SOUR1:BURS:STAT BURST")
                send("SOUR1:BURS:NCYC 1")
                send("SOUR1:BURS:NOR 1")
                send("SOUR1:INITValue 0")
                send("SOUR1:BURS:LASTValue 0")
                send("SOUR1:TRig:SOUR INT")

            finally:
                # Uploading must never start playback before the ADC is armed.
                send("OUTPUT1:STATE OFF")

    def capture_signal(self):
        """Arm IN1, trigger OUT1, wait and read; disable acquisition/output even on failure."""
        self.time_s = self.voltage_v = None
        self.validate_duration(self.duration_s)
        connection = self.config["connection"]
        capture = self.config["acquisition"]
        host, port = connection["host"], connection["port"]
        socket_timeout_s = connection["socket_timeout_s"]
        duration_s = self.duration_s
        adc_rate_hz = capture["adc_rate_hz"]
        decimation = capture["decimation"]
        pre_trigger_s = capture["pre_trigger_s"]
        post_trigger_s = capture["post_trigger_s"]
        arm_delay_s = capture["arm_delay_s"]
        capture_timeout_s = capture["capture_timeout_s"]
        poll_interval_s = capture["poll_interval_s"]
        read_block_samples = capture["read_block_samples"]
        if not host:
            raise ValueError("host is required for hardware acquisition")

        if not all(math.isfinite(value) and value >= 0 for value in (pre_trigger_s, post_trigger_s)):
            raise ValueError("trigger margins must be finite and nonnegative")
        if adc_rate_hz <= 0 or decimation <= 0 or read_block_samples <= 0:
            raise ValueError("sampling rate, decimation and read block size must be positive")
        fs_hz = adc_rate_hz / decimation

        # Round up so requested margins are covered on the actual ADC sample grid.
        pre_samples = math.ceil(pre_trigger_s * fs_hz)
        sample_count = pre_samples + math.ceil((duration_s + post_trigger_s) * fs_hz)

        # Samples before the generator trigger have negative timestamps.
        time_s = (np.arange(sample_count) - pre_samples) / fs_hz

        # Align the DMA buffer to 64 bytes, with extra samples trimmed after reading.
        buffer_samples = 32 * math.ceil(sample_count / 32)
        buffer_bytes = 2 * buffer_samples  # DMA stores each ADC sample as int16.

        with socket.create_connection((host, port), timeout=socket_timeout_s) as sock:
            with sock.makefile("rb") as replies:
                def send(command):
                    sock.sendall((command + "\r\n").encode("ascii"))

                def query(command):
                    send(command)
                    reply = replies.readline()
                    if not reply:
                        raise ConnectionError("Red Pitaya closed the connection")
                    return reply.decode("ascii").strip()

                try:
                    send("OUTPUT1:STATE OFF")
                    send("ACQ:RST")
                    address = int(query("ACQ:AXI:START?"))
                    available_bytes = int(query("ACQ:AXI:SIZE?"))
                    if buffer_bytes > available_bytes:
                        raise RuntimeError("Insufficient Deep Memory for this capture")
                    send(f"ACQ:AXI:DEC {decimation}")
                    send("ACQ:DATA:FORMAT ASCII")
                    send("ACQ:AXI:DATA:UNITS VOLTS")
                    # SET:Buffer takes bytes; trigger delay and read positions use samples.
                    send(f"ACQ:AXI:SOUR1:SET:Buffer {address},{buffer_bytes}")
                    # Stop after enough post-trigger samples to retain the
                    # pre-trigger history in the circular buffer.
                    send(f"ACQ:AXI:SOUR1:TRIG:DLY {buffer_samples - pre_samples}")
                    send("ACQ:AXI:SOUR1:ENable ON")

                    # Start sampling and fill the pre-trigger history.
                    send("ACQ:START")
                    time.sleep(max(arm_delay_s, pre_samples / fs_hz))
                    # Arm IN1 to wait for the generator's internal trigger.
                    send("ACQ:TRIG AWG_PE")
                    if query("ACQ:TRIG:STAT?") != "WAIT":
                        raise RuntimeError("Acquisition did not arm on AWG_PE")
                    send("OUTPUT1:STATE ON")
                    # Play the uploaded transient; this also triggers IN1 acquisition.
                    send("SOUR1:TRig:INT")

                    # Allow the physical recording duration plus a timeout margin.
                    deadline = time.monotonic() + buffer_samples / fs_hz + capture_timeout_s
                    while query("ACQ:AXI:SOUR1:TRIG:FILL?") != "1":
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Capture timed out waiting for AWG playback")
                        time.sleep(poll_interval_s)
                    send("ACQ:STOP")

                    # The sample after the final write is the oldest in the ring.
                    write_pos = int(query("ACQ:AXI:SOUR1:WRITE:POS?"))
                    position = (write_pos + 1) % buffer_samples
                    voltage_v = np.empty(sample_count)
                    offset = 0
                    while offset < sample_count:
                        # Limit each transfer to the next buffer boundary; modulo
                        # then wraps the next read to zero, preserving time order.
                        count = min(read_block_samples, sample_count - offset, buffer_samples - position)
                        reply = query(f"ACQ:AXI:SOUR1:DATA:START:N? {position},{count}")
                        values = np.fromstring(reply.strip("{}"), sep=",")
                        if values.size != count or not np.isfinite(values).all():
                            raise RuntimeError("Red Pitaya returned an invalid data block")
                        voltage_v[offset:offset + count] = values
                        offset += count
                        position = (position + count) % buffer_samples
                finally:
                    # Release acquisition and turn off OUT1 even if a read fails.
                    send("ACQ:STOP")
                    send("ACQ:AXI:SOUR1:ENable OFF")
                    send("OUTPUT1:STATE OFF")

        # Publish results only after the complete capture has been downloaded.
        self.time_s, self.voltage_v = time_s, voltage_v
        return self.time_s, self.voltage_v

    # Optional actions on data.

    def process_signal(self, time_s, voltage_v):
        """Placeholder: signal-processing steps have not yet been defined."""
        pass

    def plot_signal(self, time_s, voltage_v, *, show=True):
        """Plot voltage against time in milliseconds; return the figure and axes."""
        plot = self.config["plot"]
        figsize = tuple(plot["figsize"])
        linewidth = plot["linewidth"]
        grid_alpha = plot["grid_alpha"]
        title = "Generated waveform (dummy)" if self.config["mode"] == "Dummy" else "Hardware capture"
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        # Convert only the display axis; stored timestamps stay in seconds.
        ax.plot(np.asarray(time_s) * 1000, voltage_v, linewidth=linewidth)
        ax.set(title=title, xlabel="Time (ms)", ylabel="Voltage (V)")
        ax.grid(True, alpha=grid_alpha)
        if show:
            plt.show()
        return fig, ax

    def save_signal(self, time_s, voltage_v, path):
        """Save samples as CSV with time_s and voltage_v columns; return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, np.column_stack((time_s, voltage_v)), delimiter=",",
                   header="time_s,voltage_v", comments="")
        return path

    # Orchestration, separate from individual waveform/hardware operations.

    def run(self):
        """Prepare and return a dummy waveform, or upload and capture hardware data.

        Saving and plotting are separate explicit actions. Repeated calls use
        fresh noise from the same random generator.
        """
        amplitude_v = self.config["waveform"]["amplitude_v"]
        if not math.isfinite(amplitude_v) or not 0 < amplitude_v <= 1:
            raise ValueError("amplitude_v must be greater than 0 and at most 1 V")
        
        if self.config["mode"] not in ("Dummy", "Experimental"):
            raise ValueError("RecordTransient.run() requires Dummy or Experimental mode")
        times, samples = self.prepare_signal()

        if self.config["mode"] == "Dummy":
            # Return the generated voltage directly, without opening any sockets.
            self.time_s, self.voltage_v = times, amplitude_v * samples
            return self.time_s, self.voltage_v
        
        # Upload leaves OUT1 off; capture arms IN1 before triggering playback.
        self.upload_signal(samples)
        return self.capture_signal()
