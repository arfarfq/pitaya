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


class TriggerMissed(TimeoutError):
    """IN1 stayed below the trigger condition through the experimental deadline."""


class RecordTransient:
    """Manage preparation, upload and capture of one transient experiment."""

    def __init__(self, config, rng=None):
        """Copy an already validated config and create a generator without I/O."""
        # Later edits to the caller's dictionary must not change this experiment.
        self.config = deepcopy(config)
        # Reuse this generator so successive runs get fresh, reproducible noise.
        self.rng = rng if rng is not None else np.random.default_rng(config["noise"]["seed"])
        waveform = self.config["waveform"]
        if config["mode"] == "experimental":
            self.factor = 1
            self.duration_s = config["experimental"]["capture_duration_s"]
        else:
            self.factor = waveform["debug_time_factor"] if waveform["one_second"] else 1
            self.duration_s = waveform["duration_s"] * self.factor
        # Keep normalized generator samples separate from physical voltages.
        self.generated_time_s = None
        self.generated_samples = None
        self.time_s = None
        self.voltage_v = None

    # Waveform preparation.

    def generate_triangle(self):
        """Return time samples and a normalized exponentially decaying triangle."""
        waveform = self.config["waveform"]
        duration_s = self.duration_s
        tau_s = waveform["decay_time_s"] * self.factor
        phase_rad = waveform["phase_rad"]

        # Stretching time and reducing frequency together preserves cycle count.
        fundamental_hz = waveform["fundamental_hz"] / self.factor
        waveform_samples = waveform["samples"]
        # Exclude the endpoint: the uploaded buffer represents exactly one period.
        time_s = np.arange(waveform_samples) * (duration_s / waveform_samples)
        # arcsin(sin(...)) produces a triangle; 2/pi gives unit peak amplitude.
        triangle = (2 / np.pi) * np.arcsin(
            np.sin(2 * np.pi * fundamental_hz * time_s + phase_rad)
        )
        # Apply the decaying envelope here; the DAC amplitude is applied later.
        return time_s, np.exp(-time_s / tau_s) * triangle

    def generate_square(self, start_s, width_s, high, low, *, duration_s=None):
        """Return a control pulse with explicit timing (seconds) and normalized levels."""
        duration_s = self.duration_s if duration_s is None else duration_s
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

    def generate_sine(self):
        """Return a normalized sine wave with explicit frequency (Hz) and phase (radians)."""
        duration_s = self.duration_s
        waveform_samples = self.config["waveform"]["samples"]
        frequency_hz = self.config["waveform"]["sine_frequency_hz"]
        phase_rad = self.config["waveform"]["phase_rad"]

        time_s = np.arange(waveform_samples) * (duration_s / waveform_samples)
        sine = np.sin(2 * np.pi * frequency_hz * time_s + phase_rad)
        return time_s, sine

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
        # SNR = 20*log10(signal_RMS/noise_RMS); zero-mean noise has RMS = sigma.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            sigma = np.sqrt(np.mean(samples ** 2)) * np.power(10.0, -snr_db / 20)

        # Use a fixed scale for this waveform/SNR, not each realization's maximum.
        scale = 1.0 + headroom_sigma * sigma

        if not math.isfinite(scale) or (sigma == 0 and np.any(samples)):
            raise ValueError("snr_db is outside the supported numerical range")

        # Scale both components equally to preserve their requested SNR.
        noisy = (samples + rng.normal(0.0, sigma, samples.shape)) / scale

        # Gaussian noise is unbounded: reject rare overflows instead of clipping.
        if not np.all(np.isfinite(noisy)) or np.any(np.abs(noisy) > 1):
            raise ValueError("noisy waveform exceeds DAC range; use a higher SNR")

        return noisy

    def prepare_signal(self):
        """Store and return (generated_time_s, normalized_samples), without I/O."""
        # A new preparation invalidates data from the previous run.
        self.generated_time_s = self.generated_samples = None
        self.time_s = self.voltage_v = None

        if self.config["waveform"]["type"] == "triangle":
            times, samples = self.generate_triangle()

        elif self.config["waveform"]["type"] == "sine":
            times, samples = self.generate_sine()
        if self.config["noise"]["enabled"]:
            samples = self.add_white_noise(samples)
        self.generated_time_s, self.generated_samples = times, samples
        return times, samples

    # Hardware: upload first, then arm before triggering playback.

    def upload_signal(self, samples, *, duration_s=None, amplitude_v=None, idle_v=0.0):
        """Upload/configure one OUT1 burst; leave the output off until capture."""
        connection = self.config["connection"]
        host, port = connection["host"], connection["port"]
        socket_timeout_s = connection["socket_timeout_s"]
        duration_s = self.duration_s if duration_s is None else duration_s
        amplitude_v = self.config["waveform"]["amplitude_v"] if amplitude_v is None else amplitude_v

        samples = np.asarray(samples, dtype=float)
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
                send(f"SOUR1:INITValue {idle_v:g}")
                send(f"SOUR1:BURS:LASTValue {idle_v:g}")
                send("SOUR1:TRig:SOUR INT")

            finally:
                # Uploading must never start playback before the ADC is armed.
                send("OUTPUT1:STATE OFF")

    def capture_signal(self):
        """Arm IN1, trigger OUT1, wait and read; disable acquisition/output even on failure."""
        self.time_s = self.voltage_v = None
        connection = self.config["connection"]
        capture = self.config["acquisition"]
        experimental = self.config["mode"] == "experimental"
        experiment = self.config["experimental"] if experimental else None
        trigger_source = "CH1_PE" if experimental else "AWG_PE"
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
        fs_hz = adc_rate_hz / decimation

        # Round up so requested margins are covered on the actual ADC sample grid.
        pre_samples = math.ceil(pre_trigger_s * fs_hz)
        sample_count = pre_samples + math.ceil((duration_s + post_trigger_s) * fs_hz)

        # Samples before the selected trigger have negative timestamps.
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

                missed_trigger = False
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

                    if experimental:
                        send(f"ACQ:TRIG:LEV {experiment['trigger_level_v']:g}")
                        send(f"ACQ:TRIG:HYST {experiment['trigger_hysteresis_v']:g}")
                        # The uploaded burst holds pulse_low_v until playback is triggered.
                        send("OUTPUT1:STATE ON")

                    # Start sampling and fill the pre-trigger history.
                    send("ACQ:START")
                    time.sleep(max(arm_delay_s, pre_samples / fs_hz))
                    # The pulse itself must cross IN1's threshold in experimental mode.
                    send(f"ACQ:TRIG {trigger_source}")
                    if query("ACQ:TRIG:STAT?") != "WAIT":
                        raise RuntimeError(f"Acquisition did not arm on {trigger_source}")
                    if not experimental:
                        send("OUTPUT1:STATE ON")
                    # Only start the one-shot generator after acquisition is armed.
                    send("SOUR1:TRig:INT")

                    if experimental:
                        trigger_deadline = time.monotonic() + experiment["trigger_timeout_s"]
                        while True:
                            status = query("ACQ:TRIG:STAT?")
                            if status == "TD":
                                break
                            if status != "WAIT":
                                raise RuntimeError(f"Unexpected IN1 trigger status: {status}")
                            if time.monotonic() >= trigger_deadline:
                                missed_trigger = True
                                raise TriggerMissed("Capture timed out waiting for the IN1 threshold crossing")
                            time.sleep(poll_interval_s)

                    # Allow the physical recording duration plus a timeout margin.
                    deadline = time.monotonic() + buffer_samples / fs_hz + capture_timeout_s
                    while query("ACQ:AXI:SOUR1:TRIG:FILL?") != "1":
                        if time.monotonic() >= deadline:
                            reason = "IN1 post-trigger samples" if experimental else "AWG playback"
                            raise TimeoutError(f"Capture timed out waiting for {reason}")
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
                    if missed_trigger:
                        if query("OUTPUT1:STATE?").upper() not in ("0", "OFF"):
                            raise RuntimeError("Could not confirm OUT1 disabled after trigger timeout")
                        if int(query("SYST:ERR:COUN?")) != 0:
                            raise RuntimeError("Board reported a SCPI error after trigger timeout")

        # Publish results only after the complete capture has been downloaded.
        self.time_s, self.voltage_v = time_s, voltage_v
        return self.time_s, self.voltage_v


    def plot_signal(self, time_s, voltage_v, *, show=True):
        """Plot voltage against time in milliseconds; return the figure and axes."""
        plot = self.config["plot"]
        figsize = tuple(plot["figsize"])
        linewidth = plot["linewidth"]
        grid_alpha = plot["grid_alpha"]
        title = "Generated waveform (dummy)" if self.config["mode"] == "dummy" else "Hardware capture"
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
        """Simulate, record a generated transient, or pulse and capture an experiment.

        Saving and plotting are separate explicit actions. Repeated calls use
        fresh noise from the same random generator.
        """
        mode = self.config["mode"]
        if mode == "read":
            raise ValueError("RecordTransient.run() requires 'record', 'dummy', or 'experimental'; use main() to read files")

        if mode == "experimental":
            pulse = self.config["experimental"]
            self.generated_time_s = self.generated_samples = None
            self.time_s = self.voltage_v = None
            self.generated_time_s, self.generated_samples = self.generate_square(
                pulse["pulse_delay_s"], pulse["pulse_width_s"],
                pulse["pulse_high_v"], pulse["pulse_low_v"], duration_s=pulse["pulse_period_s"])
            # At 1 V generator amplitude and zero offset, buffer values equal volts.
            self.upload_signal(self.generated_samples, duration_s=pulse["pulse_period_s"],
                               amplitude_v=1.0, idle_v=pulse["pulse_low_v"])
            return self.capture_signal()

        amplitude_v = self.config["waveform"]["amplitude_v"]
        times, samples = self.prepare_signal()

        if mode == "dummy":
            # Return the generated voltage directly, without opening any sockets.
            self.time_s, self.voltage_v = times, amplitude_v * samples
            return self.time_s, self.voltage_v

        # Upload leaves OUT1 off; capture arms IN1 before triggering playback.
        self.upload_signal(samples)
        return self.capture_signal()
