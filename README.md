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

`output.directory` is currently `outputs/noise`; relative paths resolve from
the process working directory. CSVs must contain `time_s` and `voltage_v`.
`output.save_data` controls individual CSV saving in `record` and `dummy`;
`read` does not write new captures. `plot.enabled` controls the comparison figure.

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

The four methods accept a dictionary of `Capture` captures. They directly stack the arrays without validating alignment. Calculate each
capture's FFT first and use matching time/frequency grids and FFT settings.

```python
# captures = {0: first_processor.data, 1: second_processor.data, ...}
voltage_mean = processor.average_time_domain(captures)  # A: then FFT this waveform
spectrum_mean, amplitude_b = processor.average_complex_spectra(captures)  # B
amplitude_c = processor.average_amplitude_spectra(captures)  # C
power_d, amplitude_rms_d = processor.average_power_spectra(captures)  # D
```

Method D returns squared peak amplitude in V² and its square root in V,
following the protocol; it is not a PSD in V²/Hz.

`main()` prints spectral SNR for A-D and returns it in
`results["snr_db"]`, keyed by `"A"`, `"B"`, `"C"`, and `"D"`. All methods
use the inclusive `snr.signal_band_khz` and `snr.noise_band_khz` config bands,
with peak signal amplitude divided by RMS spectral noise amplitude. Check
that the noise band is free of peaks and leakage in measured data. Method D
uses RMS spectral amplitude, rather than passing squared amplitude to SNR.

`processor.snr_calc()` stores SNR in the attached `Capture.snr_db`;
`dft()` clears that value when recalculating the FFT. For a spectrum without
a time-domain capture, use
`processor.snr_calc(frequency_khz=frequency, spectrum=spectrum)` to return
SNR without changing an attached capture. Individual captures and the method A
averaged capture retain their own SNR values.

## Run a selected number of captures

```python
from main import main

from copy import deepcopy
from src.config import DEFAULTS

config = deepcopy(DEFAULTS)
config["mode"] = "read"
config["averaging"]["N"] = 4  # first four sorted captures; null in YAML uses all
results = main(config)
average_capture = results["average_capture"]
amplitude_c = results["mean_amplitude_v"]
```

`main()` loads each capture, calculates its FFT, runs A–D and checks that A/B
complex spectra agree within floating-point tolerance. It returns the individual
captures, the averaged time capture and all averaged spectra. The figure shows
single/averaged time signals, a single spectrum, A/B, C, D power and D RMS.

[notebooks/average.ipynb](notebooks/average.ipynb) contains the original step-by-step
implementation. [docs/protocol-gap-analysis.md](docs/protocol-gap-analysis.md)
records the protocol requirements and remaining work. `RecordTransient` remains
available in `src/transient.py` for separate hardware work.

For environment setup, see [pitaya-environment-guide.md](pitaya-environment-guide.md).

## Plot SNR versus number of captures

```sh
uv run python snr_sweep.py
```

This reads the first 128 `capture_*.csv` files from `output.directory`, sorted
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
`snr_vs_n_metadata.json` under `output.directory/snr_sweep/`. The metadata
records the ordered source files and effective analysis configuration.
Existing sweep exports are replaced when rerun; source captures are unchanged.
`plot.enabled` controls opening the figure; saving always occurs, independently
of `output.save_data`, which controls capture recording only.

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
File reading, acquisition, SNR calculation, validation, printing and plotting
are excluded from the method totals. Individual DFTs are measured once and
reused, but their full cost is included in each B-D total to compare the cost
of running each method independently. Do not sum B-D totals to estimate this
program's elapsed runtime, because those totals share DFT work. Cumulative N
values sum the timings of the corresponding first N captures. These are single
measurements on the current machine and can vary with warm-up and system load.
