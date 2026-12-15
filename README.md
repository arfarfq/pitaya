# Pitaya signal processing

Acquire or load voltage captures, compare four averaging methods, and export spectral results and plots. All pipeline settings live in [config.yaml](config.yaml).

## Run the pipeline

From the project directory, install the environment once:

```sh
uv sync --locked
```

Edit `config.yaml`, then run:

```sh
uv run python main.py
```

Start with `mode: dummy` to run without hardware. For environment details, see the [setup guide](pitaya-environment-guide.md).

Choose one mode:

| `mode`         | Input                                                                                                        |
| -------------- | ------------------------------------------------------------------------------------------------------------ |
| `dummy`        | Generate simulated waveforms locally, with optional noise.                                                   |
| `record`       | Upload a generated transient to OUT1 and record IN1, triggered by generator playback.                        |
| `experimental` | Arm IN1 on a voltage threshold, then send one square pulse from OUT1.                                        |
| `read`         | Load `capture_*.csv` files from `I/O.read`, sorted numerically. Each needs `time_s` and `voltage_v` columns. |

Set `averaging.N` to the number of captures. In `read` mode, `N: null` uses all available files; other modes require a positive integer. Use captures with matching settings, time grids, and aligned triggers.

## Sequence of events

1. **Validate configuration.** Check the entire config before reading files or contacting hardware.
2. **Collect captures.** Generate, record, or load `N` waveforms into `Capture` objects.
3. **Check alignment.** Require matching time grids across captures.
4. **Calculate individual FFTs.** Remove each waveform's mean, apply the configured window, and compute its normalized spectrum once.
5. **Average and analyse.** Run each selected averaging method, then calculate spectral SNR, peak FWHM, fundamental frequency, and harmonics.
6. **Optionally sweep capture counts.** Repeat analysis on the first `n` captures for each count in `averaging.M`, reusing the individual FFTs.
7. **Export and plot.** Save requested files into a new run directory, then display enabled figures. `main()` returns the selected result captures.

## Configure analysis

Edit these entries in the existing config; the examples below are partial settings.

```yaml
averaging:
  N: 128
  methods:
    - time
    - complex_spectra
    - amplitude_spectra
    - power_spectra
  snr_sweep: false
  M: [1, 4, 16, 64, 128]
```

Comment out a method to skip it.

| Method                  | Calculation                                                | Plot switches              |
| ----------------------- | ---------------------------------------------------------- | -------------------------- |
| `time` (A)              | Average waveforms, then calculate the FFT.                 | `method_a`, `method_a_log` |
| `complex_spectra` (B)   | Average complex FFTs, retaining phase.                     | `method_b`, `method_b_log` |
| `amplitude_spectra` (C) | Average FFT magnitudes.                                    | `method_c`, `method_c_log` |
| `power_spectra` (D)     | Average squared FFT magnitudes; also store RMS amplitudes. | `method_d`, `method_d_log` |

Set `fft.window`, `fft.padding_factor`, and optional `fft.cutoff_khz` for spectral processing. Set `snr.signal_band_khz` around the signal and `snr.noise_band_khz` in a region free of peaks. SNR compares peak signal amplitude with RMS spectral noise amplitude. `harmonic_detection` controls harmonic selection.

For an SNR comparison on one axis, enable both `averaging.snr_sweep` and `plot.snr_plot`. Each count in `M` must fit within the available captures. The sweep uses cumulative subsets of the same acquisition, without recording additional captures.

## Experimental acquisition

Set `mode: experimental`, configure `connection` for the board, and wire OUT1 to the experiment and IN1.

For **each capture**, the pipeline:

1. Uploads a single square-pulse burst and holds OUT1 at `pulse_low_v`.
2. Starts acquisition and fills the pre-trigger history.
3. Arms IN1 on a rising edge and verifies it is waiting.
4. Starts the OUT1 pulse. IN1 crossing `trigger_level_v` triggers capture and defines time zero.
5. Waits for the recording to finish, downloads it, and disables acquisition and OUT1.

The `experimental` section controls:

- **Pulse:** `pulse_low_v`, `pulse_high_v`, `pulse_delay_s`, `pulse_width_s`, and `pulse_period_s` (the complete burst duration, including low time).
- **Trigger:** `trigger_level_v`, `trigger_hysteresis_v` (a margin against noise near the threshold), and `trigger_timeout_s`.
- **Recording:** `capture_duration_s`, with additional margins from `acquisition.pre_trigger_s` and `post_trigger_s`.

For example, the default 0–0.8 V pulse triggers when IN1 rises through 0.4 V. Pulse timing uses the 16,384-point generator buffer. Experimental mode uses its own pulse and duration settings independently of `waveform` and generated noise.

**`averaging.N` counts planned pulse attempts.** A missed IN1 rising edge uses one attempt. After cleanup the software checks that OUT1 is disabled and the board reports zero SCPI errors. The next attempt must arm successfully before firing. A successful capture resets the consecutive timeout count. Acquisition stops at `experimental.max_consecutive_timeouts` (default 3), and any valid captures proceed to analysis. Connection, cleanup, post-trigger acquisition, and disk-write errors stop the run immediately.

With data saving enabled, `attempts.jsonl` records attempt outcomes and raw CSV filenames retain their original attempt numbers. The summary uses the valid capture count, and the sweep skips counts above it. If all attempts miss, the run reports an error and preserves the log.

For a single experiment, use `averaging.N: 1` and `averaging.snr_sweep: false`.

## Plots and saved results

```yaml
I/O:
  save_data: true
  read: outputs/noise
  write_directory: outputs/build

plot:
  enabled: true
  show: true
  save: true
```

Relative paths resolve from the directory where you run the command. `plot.enabled` is the master switch; `show` opens figures and `save` writes PNGs. Each averaged plot also requires its method to be selected and its individual plot switch to be enabled.

`single_signal`, `average_signal`, and `single_vs_average` control waveform plots; the latter two require `time` averaging. Spectrum `_log` plots show dB relative to 1 V peak: `20*log10(amplitude / 1 V)` for A–C and `10*log10(squared amplitude / 1 V²)` for D. Linear D plots show V², not a power spectral density.

When either data or plot saving is enabled, each run creates a new directory. Each mode is numbered independently starting at 1, using `Record_i`, `Dummy_i`, `Exp_i`, or `Read_i`:

```text
outputs/build/Dummy_1/
  captures/          # individual CSVs for record, experimental, or dummy with data saving enabled
  analysis.npz       # if I/O.save_data is true
  results.csv
  config.yaml
  ... selected PNGs # if plot.enabled and plot.save are true
```

With `I/O.save_data: true`, acquisition modes write the effective config first and publish each completed `captures/capture_<n>.csv` before starting the next repetition. If acquisition or analysis stops, set `mode: read` and point `I/O.read` at that run’s `captures/` directory to process the completed captures. Set `averaging.N: null` to use them all and disable the sweep if its counts exceed the available captures. During final processing, allow space in the run directory for temporary disk-backed FFT arrays as well as the raw CSVs and final archive.

- **NPZ:** Original captures, their FFTs, selected averaged results, metrics, and metadata including the config. Keys use `captures/<index>/<field>` and `results/<method>/<field>`, plus `metadata_json`. Load with `np.load(path, allow_pickle=False)`.
- **CSV:** One row per selected method, containing capture count, SNR, noise floor, FWHM, fundamental frequency, and harmonics. It duplicates summary information from the NPZ and excludes waveform/spectrum arrays.
- **Config:** Effective run settings, including programmatic overrides, saved without the original YAML comments.

No run directory is created when both saving options are off. The SNR sweep is used for plotting; its per-count results are not included in the NPZ or CSV.

To inspect an archive, open [investigate_analysis_1.ipynb](notebooks/investigate_analysis_1.ipynb) and set `ARCHIVE_PATH` to the desired run's `analysis.npz`.

For programmatic use, `results = main(config)` returns a dictionary keyed by selected method names. Each value is a `Capture`; for example, `results["time"].snr_db` gives the time-average SNR.
