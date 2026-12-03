# Pitaya / Racetrap signal processing

Edit `config.yaml`, then run:

```sh
uv run python main.py
```

## Choose the data source

There is one mode setting, with three mutually exclusive values:

```yaml
mode: Saved_Data_Mode # Dummy, Saved_Data_Mode, or Experimental
```

| Mode | Behavior |
| --- | --- |
| `Dummy` | Uses `RecordTransient` to generate local waveform records, including optional fresh Gaussian noise. Does not connect to hardware. |
| `Saved_Data_Mode` | Loads time/voltage CSVs from `saved_data.directory`. Does not instantiate `RecordTransient` or connect to hardware. |
| `Experimental` | Reuses one `RecordTransient` instance to generate fresh noise, upload, arm, trigger and download each hardware record. |

The default is `Saved_Data_Mode`. Experimental operation requires the board's
SCPI server, matching connection/ADC settings, and OUT1 connected to IN1.
Physical board validation remains necessary; automated hardware tests use mocks.

Input and output directories are separate, and relative paths are resolved
against `config.yaml`:

```yaml
saved_data:
  directory: outputs
  pattern: "capture_*.csv"
output:
  save_data: true
  directory: outputs/results
```

Saved CSVs need `time_s` and `voltage_v` columns. Select files from one consistent
experiment, with matching sample grids and aligned triggers. These two-column
files do not encode original noise or hardware settings; the saved report marks
those settings as unknown rather than treating the current YAML as historical metadata.

## Repetition counts and noise conditions

```yaml
averaging:
  N: null
  counts: [1, 4, 16, 64, 256]
```

`N` controls how many records to load/generate/acquire. With `null`, saved mode
uses all matched files; Dummy/Experimental use the largest requested count.
An explicit N must be positive, and cannot exceed the available saved files.

Counts are analyzed as cumulative prefixes of the same sequence. If there are
only eight saved files, the workflow analyzes 1, 4 and 8, and reports that 16,
64 and 256 require more captures. It never silently claims those larger studies
were performed. The final available count is always analyzed.

For a reproducible local noise study, choose `Dummy`, enable noise and set a seed:

```yaml
noise:
  enabled: true
  snr_db: 10
  seed: 42
  headroom_sigma: 6
```

One generator instance is reused within each noise condition, so repeated
records have independent noise sequences. The normalization factor stays fixed
within the batch. Restarting a seeded run reproduces that run. With noise
disabled, do not expect an artificial 1/sqrt(N) improvement in an identical
noiseless waveform.

To run the suggested noiseless, 20, 10 and 0 dB input conditions:

```yaml
study:
  enabled: true
  snr_db: [null, 20, 10, 0]
```

`null` means no deliberately added noise. This sweep applies to Dummy and
Experimental modes. Saved data cannot be relabeled as different input-noise
conditions; supply and analyze separate datasets instead. A configured seed is
restarted for each condition, giving comparable noise realizations across
conditions while keeping repetitions within a condition independent.

`waveform.type` selects `triangle` or `sine`. Both have the same decaying envelope
and sample grid. `waveform.one_second` retains the existing debug behavior:
scale duration/decay by `debug_time_factor` and divide frequency by that factor.
The configured analysis frequency band/search width are divided by the same
factor in debug mode.

## Processing and measurements

`Capture` owns `time_s`, `voltage_v`, `frequency_khz` and `spectrum`.
`DataProcessor` operates directly on that object. FFT results are recalculated
on every call; there is no cache or separate stored amplitude array.

```python
import numpy as np
from src.data_processor import Capture, DataProcessor

capture = Capture(time_s, voltage_v)
processor = DataProcessor(capture, config)
frequency_khz, spectrum = processor.dft()
amplitude_v = np.abs(capture.spectrum)
```

The DFT removes DC, applies the configured window and returns a normalized
one-sided complex spectrum. Its magnitude is peak amplitude in V; phase is
retained. DC and Nyquist are not doubled. Padding refines displayed bin spacing
without improving physical resolution. `cutoff_khz: null` keeps all bins.

The four methods remain simple array operations on dictionaries of captures:

```python
voltage_mean = processor.average_time_domain(captures)  # A: then FFT the mean
spectrum_b, amplitude_b = processor.average_complex_spectra(captures)  # B
amplitude_c = processor.average_amplitude_spectra(captures)  # C
power_d, amplitude_rms_d = processor.average_power_spectra(captures)  # D
```

D returns squared peak amplitude in V² and its square root in V, following the
protocol; it is not a PSD in V²/Hz. Main verifies complex A/B agreement for every
analyzed count. Agreement checks the mathematics, not physical trigger alignment
or independent acquired noise.

```yaml
analysis:
  noise_band_khz: [600, 650]
  peak_search_khz: 5
  harmonic_orders: [1, 3, 5, 7]
```

Choose a signal-free band within the retained FFT range. Measurements include
RMS spectral noise, its standard deviation across selected bins, fundamental and
harmonic frequency/amplitude, measured spectral SNR, and amplitude FWHM above the
RMS noise baseline. SNR is `20*log10(peak_amplitude/noise_floor)`. Peaks must exceed
three times the RMS spectral noise; undetected/out-of-band peaks or unavailable
half-height crossings have null metrics. Frequency searches use the configured
fundamental, so set it to match the source data. Window normalization does not
make a transient's spectral peak equal to its initial envelope amplitude.

Each count produces an A–D measurement table, measured SNR gain, and the expected
coherent `10*log10(N/N0)` comparison. Timings distinguish source work (generation,
file loading, or generation/upload/acquisition/download) from FFT/analysis.
Experimental acquisition time is wall time including upload/download. Plotting
and saving are excluded from the processing time.

## Figures and saved results

`plot.enabled` controls whether figures are displayed. `output.save_data` writes
a unique run folder, including figures even when interactive display is off:

- `data.npz`: time/voltage records, individual complex FFTs, each count's averaged
  waveform and A–D spectra, generated references when available, and timings.
- `config.yaml`, `metadata.json`: effective processing configuration, source
  files, actual/skipped counts, normalization and initial generator state where
  known, sample rate/resolution, and timing definitions.
- `measurements.csv`, `measurements.json`, `harmonics.csv`: metrics by count,
  method and harmonic, including missing-peak status.
- `spectrum.csv`: final A–D spectra with explicit units.
- `averaging.png`, `snr_study.png`, and, for generated runs,
  `generated_reference.png`.
- `report.md`: experiment summary and interpretation limits.

Source CSVs are never overwritten. SNR/noise plots show measured values alongside
the expected independent-noise trend; saved files alone cannot prove that trend's
assumptions hold.

```python
from main import main
from src.results import load_results

results = main()  # final condition's result, plus results["runs"] for all conditions
summary = results["summary"]
reloaded = load_results(results["result_directory"])
```

The loader restores complex arrays and metrics without pickle or recalculating
FFTs. Data for all batch sizes is in `results["batches"]`. The standalone
[notebook](notebooks/average.ipynb) remains a basic saved-data averaging example;
its processing interface is unchanged.

## Verification

```sh
MPLBACKEND=Agg .venv/bin/python -m unittest discover -s tests -v
```

The suite covers three-mode routing, fresh/reproducible noise, sine/debug mode,
SCPI ordering/cleanup with mocks, FFT normalization/phase, A–D, measured FWHM/SNR,
noise gain, saving and reloading. The former legacy tests now exercise the current
classes.

The native board-local Python API backend and computer-versus-board comparison
remain Phase II work. Run the current application with `python main.py`; the
packaged `pitaya` command is not yet wired to this workflow.
See [the gap analysis](docs/protocol-gap-analysis.md) for current status and
[the environment guide](pitaya-environment-guide.md) for setup.
