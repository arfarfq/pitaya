# Pitaya / Racetrap signal processing

Select one mode in `config.yaml`, then run:

```sh
uv run python main.py
```

```yaml
mode: read
```

| Mode | Behavior |
| --- | --- |
| `record` | Generate and upload fresh waveforms, acquire from the board, and process the captures. |
| `dummy` | Generate fresh simulated captures locally without hardware and process them. |
| `read` | Load saved `capture_*.csv` files and process them without hardware. |

The default is `read`. Replace the previous `mode.record`/`mode.dummy` flags
with this single value; unknown values are rejected before experiment I/O.
`averaging.N` selects the number of captures. It must be a positive integer
for `record` and `dummy`; in `read`, null loads all available files.
`averaging.methods` selects which averages to compute. Comment out individual
entries to omit them, or set `methods: []` for no averaging:

```yaml
averaging:
  N: 128
  methods:
    - time
    - complex_spectra
    - amplitude_spectra
    - power_spectra
```

`main(config)` validates the entire config once, after your overrides and before
reading captures or contacting hardware. Invalid settings are reported together
in one `ValueError`, with paths such as `fft.padding_factor`. Validation covers
required sections and values, types, numeric limits, waveform duration limits,
and disjoint SNR bands. Processing methods assume these settings are valid;
checks on actual data and hardware replies still run when that data is available.
When using `DataProcessor` or `RecordTransient` directly, validate once before
constructing them, and validate again if you change configuration values:

```python
from src.config import validate_config

validate_config(config)
processor = DataProcessor(capture, config=config)
```

The `I/O` section separates the input directory from the archive destination:

```yaml
I/O:
  save_data: true # save captures, analysis results, and config in a compressed NPZ
  read: outputs/noise
  write_directory: outputs/build
```

Relative paths resolve from the process working directory. In `read` mode,
`I/O.read` supplies the `capture_*.csv` files, which must contain `time_s` and
`voltage_v`. `I/O.save_data` saves a compressed NPZ under `I/O.write_directory`
in any mode. Input CSVs remain unchanged. `plot.enabled` is the master switch
for the result plots described below.

Use saved captures recorded with the same experiment settings and aligned
triggers. Matching time axes alone do not prove physical alignment or
independent noise.

## DataProcessor and Capture

`Capture` holds one capture's `time_s`, `voltage_v`, `frequency_khz`, and
normalized complex `spectrum`. Pass it to `DataProcessor(capture, config=config)`;
the processor keeps that same object as `.data` and fills its FFT fields.
There are no separate `x` and `y` arrays on the processor.
Every `dft()` call recalculates and updates the container; no FFT is reused.

```python
import numpy as np
from src.data_processor import Capture, DataProcessor

capture = Capture(time_s, voltage_v)
processor = DataProcessor(capture, config=config)
frequency_khz, spectrum = processor.dft()
amplitude_v = np.abs(capture.spectrum)
```

`dft()` removes the mean, applies the configured window and calculates a
one-sided normalized complex FFT. Its magnitude is peak amplitude in volts;
phase is retained. DC and Nyquist are not doubled. Time is in seconds and
frequency in kHz. The `fft` settings are `window`, `padding_factor`, and
`cutoff_khz`. A null cutoff keeps all frequencies. Padding refines displayed bin
spacing without improving physical resolution.

The four methods accept a dictionary of `Capture` captures and store their result
in `processor.data`, creating a `Capture` if needed. They return `None`.
Use a separate output processor for each method to keep all four results.
The methods directly stack arrays without validating alignment. Calculate each
input capture's FFT first and use matching time/frequency grids and FFT settings.

```python
# captures = {0: first_processor.data, 1: second_processor.data, ...}
processors = {method: DataProcessor(config=config) for method in "ABCD"}
processors["A"].average_time_domain(captures)
processors["A"].dft()
processors["B"].average_complex_spectra(captures)
processors["C"].average_amplitude_spectra(captures)
processors["D"].average_power_spectra(captures)

voltage_mean = processors["A"].data.voltage_v
spectrum_mean = processors["B"].data.spectrum
amplitude_b = processors["B"].data.amplitude_v
amplitude_c = processors["C"].data.amplitude_v
power_d = processors["D"].data.power_v2
amplitude_rms_d = processors["D"].data.amplitude_v
```

`Capture.spectrum` holds the complex mean for B, the mean amplitudes for C,
and the RMS amplitudes for D, all in V. `amplitude_v` stores the magnitude
of that spectrum, including after `dft()` for A. Method D also stores mean
squared peak amplitude in `power_v2` (V²); this is not a PSD in V²/Hz.
Spectral averaging stores a copy of the input frequency grid. A spectrum-only
output has no time-domain arrays unless you supplied a reference waveform.
Use a fresh processor and output capture for each method. The constructor creates
an empty `Capture` when none is supplied. Methods overwrite the fields they
compute; they do not automatically clear previous spectral results or metrics.
Keep output captures separate from the input captures.

`analyse(captures, config)` and `main(config)` return a dictionary of the selected
processed `Capture` objects. Keys are present only for selected methods:

| Key | Stored result |
| --- | --- |
| `time` | Averaged voltages and their complex FFT (A). |
| `complex_spectra` | Mean complex FFT and its magnitude (B). |
| `amplitude_spectra` | Mean spectral amplitudes (C). |
| `power_spectra` | Mean squared amplitudes in `power_v2` and RMS amplitudes in `spectrum` and `amplitude_v` (D). |

Each result also holds `frequency_khz`, `snr_db`, `noise_floor_v`, `fwhm`,
`fundamental_khz`, and `harmonics`. Access these directly on the capture,
for example `results["time"].snr_db`. The dictionary keeps references to the
processor's captures, so the results remain available after analysis returns.

SNR uses the inclusive `snr.signal_band_khz` and `snr.noise_band_khz` bands,
with peak signal amplitude divided by RMS spectral noise amplitude. Method D
uses RMS amplitude in V for spectral metrics. Harmonic detection selects the
fundamental within the configured signal band. `analyse()` measures FWHM on
the strongest peak globally; call `peak_fwhm(band_khz=(100, 110))` to restrict
peak selection explicitly. Spectral metrics must be measurable for analysis
to complete.

Time-domain arrays are stored on `results["time"]`. The other three results
contain their averaged spectra and metrics. Plotting also takes the original
captures: `plot_results(results, captures, write_directory, config)`. Returning results keeps them in
memory; `main()` also exports them when `I/O.save_data` is enabled.

## Choose result plots

Each of the eleven plots in `src/plot.py` has its own boolean switch in `config.yaml`:

```yaml
plot:
  enabled: true
  show: true
  save: true
  figsize: [10, 4]
  linewidth: 0.7
  grid_alpha: 0.3
  single_signal: true
  average_signal: true
  single_vs_average: true
  method_a: true
  method_b: true
  method_c: true
  method_d: true
  method_a_log: true
  method_b_log: true
  method_c_log: true
  method_d_log: true
```

Set an individual switch to `false` to omit that figure. `single_signal` uses the
first capture; `average_signal` uses the time-domain average; `single_vs_average`
overlays the two. These plots show time in milliseconds and voltage in V.

Averaged plots require both the entry in `averaging.methods` and their own plot
switch. They are also skipped if that result is absent from `results`:

| Entry in `averaging.methods` | Available plot switches |
| --- | --- |
| `time` | `average_signal`, `single_vs_average`, `method_a`, `method_a_log` |
| `complex_spectra` | `method_b`, `method_b_log` |
| `amplitude_spectra` | `method_c`, `method_c_log` |
| `power_spectra` | `method_d`, `method_d_log` |

`single_signal` remains available independently of averaging. For example,
selecting only `complex_spectra` skips all time-average and A/C/D plots, even
when their plot switches are `true`.

The A–C plots show spectral amplitudes in V. D shows the mean squared amplitude
from `power_v2` in V². The `_log` plots use logarithmic y-axes and linear frequency
axes in kHz; they retain the same physical units. Nonpositive values are masked,
and an entirely zero spectrum is labelled as having no positive values to display.

`plot.show` opens the enabled figures in one call. `plot.save` writes each enabled
figure as a PNG under `I/O.write_directory/plots_1/`, then `plots_2/`, etc., preserving
previous plots. Saving happens before displaying the windows. Use `show: false`
and `save: true` to save without opening windows. PNG saving is independent of
the NPZ switch `I/O.save_data`. `enabled: false` disables all plot creation, saving,
and display; selecting no individual plots also produces no files or windows.

`plot_results()` returns a dictionary of the generated Matplotlib figures, keyed
by their switch names. When `show` is false, figures are closed after saving and
remain available through the returned figure objects.

## Save captures and results

Set `I/O.save_data: true` to write `analysis_1.npz`, `analysis_2.npz`, etc.
under `I/O.write_directory`. Each run uses the next available filename and saves
before opening the plot. A single compressed NPZ contains:

- Every original capture's waveform, FFT, amplitudes, and any stored metrics.
- The selected averaged result captures, including complex spectra, SNR, noise
  floor, FWHM, fundamental frequency, harmonics, and squared amplitudes.
- `metadata_json`: the config, UTC timestamp, units, original capture keys,
  result names, and a list of fields whose value was `None`.

The archive uses `captures/<index>/<field>` and `results/<method>/<field>` keys.
Capture indices follow dictionary insertion order; `metadata_json.capture_keys`
records the corresponding original keys. Fields that are `None` are omitted
and listed in `none_fields`. An empty harmonic list is saved as an empty
structured array, with `order`, `frequency_khz`, and `amplitude` columns.
Complex arrays, NaN, and infinite metrics retain their NumPy values.

You can also call the save function directly; it returns the archive path:

```python
from src.save_data import save_data
import json
import numpy as np

path = save_data(results, captures, config["I/O"]["write_directory"], config=config)
with np.load(path, allow_pickle=False) as saved:
    voltage_v = saved["captures/0/voltage_v"]
    spectrum_b = saved["results/complex_spectra/spectrum"]
    snr_a_db = saved["results/time/snr_db"].item()
    power_d_v2 = saved["results/power_spectra/power_v2"]
    harmonics_a = saved["results/time/harmonics"]
    metadata = json.loads(saved["metadata_json"].item())
```

The NPZ format uses NumPy's existing dependency and loads without pickle.
No additional per-capture CSVs are written by `main()`.

Open [notebooks/investigate_analysis_1.ipynb](notebooks/investigate_analysis_1.ipynb)
to explore `outputs/build/analysis_1.npz`. It includes metadata and dataset
inventories, waveform and spectrum plots, spectral metrics, harmonic candidates,
and a capture-by-capture reconstruction of the four averaging results. Run the
cells in order with the project's Python environment; edit `ARCHIVE_PATH` or
`CAPTURE_INDEX` to inspect another archive or capture.

## Run a selected number of captures

```python
from main import main

from copy import deepcopy
from src.config import DEFAULTS

config = deepcopy(DEFAULTS)
config["mode"] = "read"
config["averaging"]["N"] = 4  # first four sorted captures; null in YAML uses all
results = main(config)
average_capture = results["time"]
snr_a_db = average_capture.snr_db
amplitude_c = results["amplitude_spectra"].amplitude_v
power_d_v2 = results["power_spectra"].power_v2
```

`main()` loads each capture, calculates its FFT, runs the selected averaging
methods and returns their result captures. Only the applicable enabled plots
are created.

[notebooks/average.ipynb](notebooks/average.ipynb) contains the original step-by-step
implementation. [docs/protocol-gap-analysis.md](docs/protocol-gap-analysis.md)
records the protocol requirements and remaining work. `RecordTransient` remains
available in `src/transient.py` for separate hardware work.

For environment setup, see [pitaya-environment-guide.md](pitaya-environment-guide.md).

## Plot SNR versus number of captures

```sh
uv run python snr_sweep.py
```

This reads the first 128 `capture_*.csv` files from `I/O.read`, sorted
numerically by filename, and compares cumulative subsets of **1, 4, 16, 64,
and 128** captures. It always reads saved data, regardless of `mode` and
`averaging.N`, and fails if fewer than 128 captures are available. Captures
are loaded and their individual FFTs calculated once. Use files from one
experiment with matching settings and aligned triggers.

The plot contains SNR for A-D and improvement relative to N = 1, with the
expected coherent trend `SNR(1) + 10*log10(N)`. A and B should overlap.
All comparisons use the configured FFT settings and SNR bands; D uses RMS
spectral amplitude. These cumulative points share captures and are not
independent batches.

The command saves `snr_vs_n.png`, `snr_vs_n.svg`, `snr_vs_n.csv`, and
`snr_vs_n_metadata.json` under `I/O.write_directory/snr_sweep/`. The metadata
records the ordered source files and effective analysis configuration.
Existing sweep exports are replaced when rerun; source captures are unchanged.
`plot.enabled` controls opening the figure; saving always occurs, independently
of `I/O.save_data`, which controls NPZ exports in `main()`.

The sweep also exports `timing_vs_n.csv`, `timing_vs_n.png`, and
`timing_vs_n.svg` with a breakdown for every N and method:

| Method | DFT processing time | Averaging time |
| --- | --- | --- |
| A | One DFT of the averaged waveform | Time-domain stacking and averaging |
| B | Sum of all N individual DFT times | Complex-spectrum averaging and magnitude |
| C | Sum of all N individual DFT times | Magnitude-spectrum averaging |
| D | Sum of all N individual DFT times | Squared-amplitude averaging and RMS conversion |

`total_s = dft_s + averaging_s`. `main()` returns these values in
`results["timing_s"][method]` and individual DFT times in
`results["capture_dft_times_s"]`. The SNR table also contains timing columns.
DFT processing includes DC removal, windowing, FFT, normalization and cutoff.
File reading, acquisition, spectral metric calculation, validation, printing and plotting
are excluded from the method totals. Individual DFTs are measured once and
reused, but their full cost is included in each B-D total to compare the cost
of running each method independently. Do not sum B-D totals to estimate this
program's elapsed runtime, because those totals share DFT work. Cumulative N
values sum the timings of the corresponding first N captures. These are single
measurements on the current machine and can vary with warm-up and system load.
