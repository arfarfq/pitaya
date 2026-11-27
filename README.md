# Pitaya / Racetrap signal processing

Configure the experiment in `config.yaml`, then run:

```sh
uv run python main.py
```

`main.py` loads `config.yaml` at startup, using a path relative to the source
file rather than the working directory. Settings are grouped under `mode`,
`connection`, `waveform`, `noise`, `acquisition`, `output`, and `plot`.
Output paths are resolved against the YAML file's directory. For example:

```yaml
mode:
  dummy: false
connection:
  host: rp-f0f7aa.local
```

`main.py` creates one `RecordTransient` instance and uses it to run the
experiment, save its samples and plot the result.

`src/transient.py` implements waveform generation, noise, SCPI upload and
capture, CSV saving and plotting directly in `RecordTransient`. It does not
import `start_test.py` or `receive_signal.py`. Those older scripts are retained
for reference. `main.py` is the sole experiment entry point.
Settings are read from local config sections; debug scaling and the random
generator are managed by `RecordTransient`. `main.py` passes the capture arrays directly to `DataProcessor(time_s, voltage_v, config)`;
constructing the processor does not start analysis.
Restart the script after
editing the YAML file. `config_old.yaml` is retained as the previous configuration.

The default waveform is a 105 kHz triangular transient lasting 10 ms, with a
3 ms exponential decay and 20 dB added white noise. `waveform.amplitude_v: 0.8` sets the
DAC amplitude. Signal and noise share a fixed scaling factor
`1 + noise.headroom_sigma * sigma` to avoid DAC overflow while preserving SNR.
Use `noise.enabled: false` for a noiseless waveform. A fixed noise seed
reproduces the sequence between program launches; repeated calls within one
process use fresh noise from the same random generator.

`waveform.one_second: true` scales the default duration and decay by `waveform.debug_time_factor` and divides
frequency by the same factor, giving a 1 s transient at 1,050 Hz. `FACTOR` is derived from
that flag. The standard arbitrary waveform buffer requires 16,384 samples.

With `mode.dummy: true`, `RecordTransient.run()` returns the generated timestamps and
voltage samples without uploading or calling acquisition.

With `mode.dummy: false`, connect OUT1 to IN1 and start the board's SCPI server.
Check that `connection.host` matches the board and `acquisition.adc_rate_hz` matches its ADC clock.
The workflow uploads without playback, starts sampling, arms IN1 on `AWG_PE`,
triggers the generator, waits for capture completion and downloads the samples.
The default capture includes 1 ms before and after the transient. DMA allocation
uses bytes; trigger delays and read positions use samples. OUT1 and acquisition
are disabled after capture, including on failure.

Both modes return `(time_s, voltage_v)` from `RecordTransient.run()`. `main.main()` also saves
samples to a timestamped CSV in `outputs/` when `output.save_data: true`, with columns
`time_s` and `voltage_v`. Files start with `capture_` for hardware or `generated_`
for dummy mode. `plot.enabled: true` displays voltage against time in milliseconds.
The processing helper remains a placeholder.

To process returned time/voltage samples separately, pass the same configuration:

```python
from src.data_processor import DataProcessor

processor = DataProcessor(time_s, voltage_v, config)
frequencies_khz, amplitude_v = processor.dft()
```

`DataProcessor` accepts arrays only. It copies the input and configuration,
validates timestamps, and keeps its stored arrays read-only. Constructing it
does not calculate an FFT. Call `processor.dft()` explicitly when needed.

The first call reads the `fft` configuration and creates the detrended signal,
window and FFT locally. Results are cached in `dft_freq` and `dft_mag`; later
calls return those arrays. Use a new processor for different input or settings.
FFT settings support padding, explicit length, window parameters, detrending,
and a frequency cutoff. Inputs remain in seconds and volts; outputs are in kHz
and peak-amplitude volts. The mean timestamp interval determines the sampling
rate, including for dummy-mode data. Negative pre-trigger timestamps are retained.

The simplified processor currently performs FFT analysis only. The earlier
peak-detection, calibration, decay-fitting and plotting methods remain in the
archived processor file rather than this active class.

The `RecordTransient` class can also be used directly:

```python
from src.config import DEFAULTS
from src.transient import RecordTransient

experiment = RecordTransient(DEFAULTS)
time_s, voltage_v = experiment.run()
experiment.plot_signal(time_s, voltage_v)
experiment.save_signal(time_s, voltage_v, "outputs/capture.csv")
```

`run()` follows `mode.dummy` from the supplied configuration. The instance keeps
the generated normalized samples separately from the returned waveform/capture
in volts. Constructing it performs no I/O. Saving and plotting are explicit
actions; signal processing remains a placeholder.
