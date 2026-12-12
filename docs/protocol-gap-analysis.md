# Pipeline gaps against the Red Pitaya protocol

Reviewed: 10 December 2026.

Source: [Protocolo Red Pitaya.pdf](Protocolo%20Red%20Pitaya.pdf), all 11 pages. Section and page references below refer to that document. This review replaces the earlier snapshot and saved-capture addendum with the current implementation status.

## Overall finding

Phase I now has a connected acquisition and analysis workflow: `main.py` can record repeated transients or load saved captures, calculate each complex FFT, run all four averaging methods, verify complex A/B agreement, and optionally display their comparison. These features are no longer implementation gaps.

Phase I remains incomplete as an experiment. The sine control, requested M/SNR study, quantitative noise-reduction analysis, spectral measurement tables, separate acquisition/processing benchmarks, complete result archive, and full figure set remain outstanding. Phase II through the native Red Pitaya Python API is also missing.

This is a PDF, source-code, and local numerical review. No physical-board experiment was completed. SCPI command sequences, mocks, and dummy waveforms do not establish hardware synchronization, measured SNR improvement, or board performance.

## Current execution and configuration

The active entry point is [main.py](../main.py), using [config.yaml](../config.yaml) loaded by [src/config.py](../src/config.py).

| Setting | Current behavior |
| --- | --- |
| `mode: record` | Record `averaging.N` hardware acquisitions using one `RecordTransient` instance, optionally save each CSV, then process A-D. |
| `mode: dummy` | Prepare a fresh generated waveform for every repetition and process it locally without sockets. These are simulated generator samples, not ADC acquisitions. |
| `mode: read` | Read numerically sorted `capture_*.csv` files from `I/O.read`; select at most N, or all if N is null. This is the checked-in mode. |
| `averaging.N: 128` | Current repetition count; code uses N for the protocol's M. In the protocol, `Ng` is generator sample count and `Ns` is acquired record length. |
| `noise.enabled: true`, `noise.snr_db: 20.0`, `noise.seed: null` | Add fresh Gaussian noise per preparation. The checked-in run has no reproducible fixed seed. |
| `I/O.save_data: true`, `I/O.write_directory: outputs/build` | Save `analysis.npz`, `results.csv`, and an effective `config.yaml` snapshot under a new `run<i>/` directory. Selected PNGs share that directory. Input CSVs under `I/O.read` stay unchanged. Relative paths resolve from the process working directory, not from the YAML file location. |
| `fft.window: blackmanharris`, `fft.padding_factor: 8`, `fft.cutoff_khz: null` | All spectra share mean removal, window gain, padding, and the full positive-frequency range. Padding refines displayed bins without improving physical resolution (§6, pp. 4-5). |
| `plot.enabled: false` | Comparison figure is available but disabled by default. |

`averaging.N` selects the capture count, and `averaging.methods` selects the averaging methods to compute using normalized complex spectra. Result plots require both a selected method and its plot switch. The mode setting is a single string (`record`, `dummy`, or `read`); README and config comments describe all three paths.

## What is already implemented

| Protocol requirement | Evidence in the active code | Status and limits |
| --- | --- | --- |
| Decaying triangle at 105 kHz; duration 1-10 ms; 16,384 generator samples (§2, pp. 1-2) | `generate_triangle()`, `validate_duration()`, and `prepare_signal()` in [src/transient.py](../src/transient.py) | Implemented. Current duration is 10 ms. Debug mode changes frequency and duration. |
| Controlled Gaussian noise from active-waveform RMS and intended SNR (§3, pp. 2-3) | `add_white_noise()`; one generator reused across `RecordTransient.run()` calls | Implemented. Fresh sequences are generated for repetitions; fixed seeds reproduce the sequence across launches. |
| Fixed scaling across repetitions (§4, p. 3) | `C = 1 + headroom_sigma * sigma` in `add_white_noise()` | Implemented for unchanged waveform/noise settings. Overflow is rejected rather than clipped. C and effective physical amplitude are not saved. |
| Complete transient at `1/T`, one burst cycle and one repetition (§5, pp. 3-4) | `upload_signal()` | Implemented SCPI sequence; hardware behavior remains unverified in this review. |
| Capture longer than transient with pre/post margins (§6, pp. 4-5) | `capture_signal()` | Implemented with 1 ms margins by default and negative pre-trigger timestamps. |
| Fresh upload, arm ADC, select `AWG_PE`, trigger, wait, download for every repetition (§7, p. 5) | `main()` recording loop calls `RecordTransient.run()` repeatedly | Implemented, including timeout and cleanup. Requires physical validation with OUT1 connected to IN1. |
| DC removal, common window, complex FFT and one-sided amplitude normalization (§§8-9, pp. 5-6) | `DataProcessor.dft()` in [src/data_processor.py](../src/data_processor.py) | Implemented. Updates `Capture.frequency_khz` and `Capture.spectrum`; magnitude gives V, phase is retained, and DC/Nyquist are not doubled. |
| Four averaging methods (§§11-14, pp. 7-8) | `average_time_domain()`, `average_complex_spectra()`, `average_amplitude_spectra()`, `average_power_spectra()` | Implemented and called by `main()`. Results are returned in memory. |
| Complex A/B equivalence (§12, p. 7) | `np.testing.assert_allclose()` and `complex_error` in `main()` | Implemented with `rtol=1e-10`, `atol=1e-12`; maximum absolute complex difference is printed and returned. |
| Matching records for averaging (§12, p. 7) | Time-grid comparison in `main()`; per-record FFT input validation | Partial: main checks time grids with `rtol=1e-9`, `atol=1e-12`; processing shares one config. Direct averaging calls stack arrays without checking time/frequency grids or provenance. |
| Temporal and spectral comparisons (§18, p. 10) | `plot_results()` | Partial: six panels cover a single/averaged waveform, single spectrum, A/B overlay, C, D power and D RMS. |
| Numerical storage (§19, p. 10) | `save_signal()` and recording loop | Partial: individual `time_s,voltage_v` CSVs only; processed results and metadata are not archived. |

### Averaging calculations now in use

Let `S_i` denote the normalized complex one-sided spectrum returned by `dft()`; `A_i = abs(S_i)`. The code preserves the same normalization and endpoint treatment across all methods.

| Method | Implemented calculation | Result in `main()` |
| --- | --- | --- |
| A: time average, then FFT | Average raw voltages, then remove that average's mean, apply the common window, and calculate the normalized FFT | `average_capture.voltage_v`, `average_capture.spectrum` |
| B: complex FFT average | `mean(S_i)`; take magnitude after averaging | `spectrum_complex`, `amplitude_complex_v` |
| C: amplitude average | `mean(abs(S_i))` | `mean_amplitude_v` |
| D: power average | `mean(abs(S_i)**2)` and its square root | `power_mean_v2`, `amplitude_rms_v` |

The order used by A is equivalent to averaging the individually DC-corrected, windowed records in §11 because mean removal and a common fixed window are linear. The displayed and returned averaged time waveform is the raw voltage average, not the windowed `y_mean` defined in the protocol. Document this distinction in exported results and figure captions.

Method D is the protocol's squared peak-amplitude spectrum in V² and RMS spectral amplitude in V. It is not a power spectral density in V²/Hz.

## Remaining Phase I work

### 1. Add the sinusoidal control waveform

**Protocol:** §2, p. 2.

`prepare_signal()` always uses `generate_triangle()`. The square helper is not the required decaying-sine control.

- [ ] Add waveform selection and a decaying sine with the same frequency, decay, phase, duration, and sample grid.
- [ ] Run and compare both triangle and sine experiments.

### 2. Run the required repetition and noise conditions

**Protocol:** §3, pp. 2-3; §7, p. 5; §10, p. 7.

Repeated acquisition is implemented for one chosen count and noise condition. The checked-in `N: 128` does not provide the requested study.

- [ ] Produce results for `M = 1, 4, 16, 64, 256`.
- [ ] Run the noiseless reference and suggested 20, 10, and 0 dB input-SNR conditions.
- [ ] Record whether M values use separate batches or cumulative subsets of a larger batch.
- [ ] Validate physical trigger alignment and independent added noise on the board; preserve the existing one-generator-per-experiment behavior.
- [ ] Save experiment identity and settings with every capture so unrelated CSVs cannot silently enter the same average.
- [ ] Make offline selection explicit: lexicographic sorting places `capture_10.csv` before `capture_2.csv`, and fewer than N available files are currently accepted silently. Report requested and actual M and the selected files.
- [ ] Validate matching time/frequency grids and FFT settings when the averaging methods are used independently of `main()`.

Matching CSV time axes do not establish matching physical phase, trigger alignment, DAC amplitude, or noise settings.

### 3. Quantify coherent noise reduction

**Protocol:** §§12, 15-16, pp. 7-9; deliverables, p. 11.

The complex equivalence assertion and opposite-phase numerical tests already exist. The remaining gap is a quantitative noise study.

- [ ] Measure coherent noise amplitude against `1/sqrt(M)`.
- [ ] Compare measured SNR improvement with `10*log10(M)`: approximately 6.0, 12.0, 18.1, and 24.1 dB for M = 4, 16, 64, and 256.
- [ ] Compare C/D with A/B, distinguishing reduced spectral fluctuations from a reduced mean noise level.
- [ ] Add numerical validation of the expected trend with independent noise and appropriate statistical tolerances, then report hardware results separately.
- [ ] Save A/B complex error and tolerance with each experiment instead of retaining them only in console output and memory.

### 4. Calculate the required measurements and timings

**Protocol:** §17, pp. 9-10.

For every M and averaging comparison, produce a table containing:

- [ ] Measured fundamental frequency and amplitude.
- [ ] Main observable odd-harmonic amplitudes.
- [ ] Fundamental peak FWHM, with the half-maximum and baseline convention documented.
- [ ] Noise-floor amplitude from a frequency interval without peaks or harmonics.
- [ ] Spectral SNR, using `20*log10(A_peak/A_noise)` with the noise statistic and interval documented.
- [ ] Acquisition and processing times, with timing boundaries defined and results saved.

Timer decorators print durations for `main()`, `fft_agg()`, and averaging methods. They do not return timing data, separate hardware acquisition from upload/download, or produce the per-M benchmark table. In particular, total `main()` time includes I/O and possibly plotting; it is not processing time.

The configured input `noise.snr_db` is not measured output spectral SNR. The current null FFT cutoff retains the 105 kHz fundamental, 315 kHz third harmonic, and 525 kHz fifth harmonic when sampling permits. Both waveform sampling (`Ng/T`) and ADC sampling must support every harmonic being interpreted. At the current 10 ms waveform duration, generator sampling is 1.6384 MHz; at ADC decimation 64, acquisition sampling is 1.953125 MHz. Document the selected harmonics and common analysis range within these limits.

Archived peak/harmonic helpers in [src/data_processor_old.py](../src/data_processor_old.py) may provide a starting point. Their half-prominence widths are not automatically FWHM above a nonzero baseline, and their global median/MAD noise estimate does not replace the required signal-free interval.

### 5. Complete and save the required graphs

**Protocol:** §18, p. 10.

The existing comparison figure covers requirements 3-9 when plotting is enabled. It is not automatically saved, and those plots still need results across the study conditions.

| Required graph | Current coverage |
| --- | --- |
| 1. Noiseless generated waveform | Missing from the experiment comparison; noiseless reference is not retained alongside the noisy waveform. |
| 2. Generated waveform with added noise | Available from transient preparation and manual `plot_signal()` use, but not included by `main()` in the hardware study figure. |
| 3. Single acquired waveform | Implemented in `plot_results()` when using real captures. Dummy data is not an acquisition. |
| 4. Averaged time waveform | Implemented as raw voltage average. |
| 5. Single-acquisition amplitude spectrum | Implemented. |
| 6. FFT of time average | Implemented. |
| 7. Complex FFT average | Implemented as an amplitude overlay with A. |
| 8. Averaged amplitude spectrum | Implemented. |
| 9. Averaged power or RMS spectral amplitude | Both implemented with V²/V labels. |
| 10. SNR versus M | Missing, including the expected coherent-averaging trend. |

- [ ] Retain and plot both noiseless and noisy generated references with their scale and physical units.
- [ ] Add SNR versus M and the expected `SNR(1) + 10*log10(M)` curve.
- [ ] Save figures automatically with their condition/M and use the same frequency range, window, and normalization across comparisons.

### 6. Save a reproducible experiment result

**Protocol:** §19, p. 10.

CSV recording now saves every individual acquisition without overwriting existing numbered files. `main()` returns processed results but does not serialize them. A mutable YAML file and a directory of capture CSVs are insufficient experiment metadata.

- [ ] Save a configuration snapshot and effective waveform parameters: initial amplitude, frequency, duration, decay, phase, waveform type, generator sample count, and DAC amplitude.
- [ ] Save noise settings, intended SNR, reproducible random seed/state, fixed scaling factor C, and resulting physical signal amplitude.
- [ ] Save effective ADC sampling frequency, record sample count, trigger settings, requested/actual M, and capture membership/order.
- [ ] Save time axis and representative individual acquisitions.
- [ ] Save raw averaged waveform, identify its preprocessing state, and save the complex average, amplitude average, power average, and frequency axis.
- [ ] Save measurements, timing results, window, FFT length, normalization, and A/B validation error/tolerance.
- [ ] Provide an archive loader or documented analysis command. Existing CSV loading is only a partial loader.

NPZ or HDF5 is recommended by the protocol and can preserve complex arrays directly. CSV may additionally hold the final processed spectrum. Keep archival requirements distinct from the optional choice of container format.

## Missing Phase II work

**Protocol:** §21 and deliverables, p. 11.

The hardware backend uses remote SCPI sockets. There is no native Red Pitaya Python API backend or board-local experiment entry point.

- [ ] Implement board-local waveform loading, DAC/ADC configuration, and synchronized acquisition using the native API.
- [ ] Reuse `Capture`/`DataProcessor` processing to calculate FFTs and accumulate all four averages locally.
- [ ] Store results on the board and document transfer to the computer.
- [ ] Document board setup, compatible dependencies, and execution commands.
- [ ] Compare numerical results and acquisition/processing timings for matched computer-controlled and board-local experiments.

The processing code is separate from acquisition and plotting, which supports reuse. Board compatibility, memory requirements of stacking all captures, and physical synchronization remain to be demonstrated on the target hardware.

## Validation and delivery gaps

After the single-mode migration, **42 active tests pass** across configuration,
processing, main workflow, transient acquisition mocks, and the SNR workflow.
Mode tests cover file reading, dummy generation, mocked hardware recording,
invalid-mode rejection, and positive repetition counts for both generation modes.
The three legacy import-test modules listed below were excluded from this run.

Historical validation before the single-mode migration (10 December 2026):

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/pitaya-review-mpl .venv/bin/python -m unittest discover -s tests -v
```

Result: **37 tests run; FAILED (failures=1, errors=13)**. The error count includes failing subtests.

- The FFT/averaging, configuration, and transient tests pass. Numerical coverage includes phase retention, normalization, DC/Nyquist handling, complex linearity, and opposite-phase behavior of A-D.
- Three legacy modules fail to import: `test_receive_signal.py`, `test_start_signal.py`, and `test_start_test.py` refer to absent acquisition modules.
- `test_main.py` does not match the current configuration. Recording tests set `config["record"]["enabled"]`, which raises `KeyError: 'record'`; the code reads `config["mode"]["record"]`. Saved-capture tests inherit the checked-in recording mode, causing attempted hardware access, the mocked `Unexpected hardware` failure, or rejection of `N=None`. Consequently, this run does not validate the main workflow as intended. No physical acquisition succeeded.

A separate local smoke check explicitly set `mode.record` and `mode.dummy`, prohibited socket connections, and used a temporary directory. It passed four dummy repetitions with fresh seeded noise, four individual CSV exports, offline reload, A-D result comparison, and rejection of a shifted time grid. A/B maximum complex difference was approximately `1.55e-17` V. This is numerical workflow evidence only; it is not the protocol noise-reduction study or a complete archive round trip.

Remaining delivery work:

- [ ] Migrate or retire stale import tests while preserving useful coverage of active classes.
- [x] Update main workflow tests to select `record`, `dummy`, or `read` explicitly and prevent accidental real network access.
- [x] Update README and config comments for recording, dummy, and offline modes, current defaults, and working-directory-relative output paths.
- [ ] Document that the entry point always computes A-D; remove or implement unused averaging settings.
- [ ] Add noise-trend validation and complete saved-result round-trip validation.
- [ ] Supply a documented protocol example dataset with conditions, metadata, figures, measurements, and validation results. Existing captures do not by themselves establish the complete study.
- [ ] Extend run instructions to cover the full experiment and both phases.
- [ ] If offered as an experiment command, connect the packaged `pitaya` command to the workflow: [src/pitaya/__init__.py](../src/pitaya/__init__.py) currently prints a greeting. `python main.py` is the active route.

## Suggested implementation order

1. Make capture selection and experiment provenance explicit; workflow tests and documentation now use the single mode setting.
2. Add the sine control and orchestrate the requested M/SNR conditions using the existing recording loop and A-D processing.
3. Add spectral measurements, noise-reduction validation, and separate acquisition/processing timings.
4. Save complete experiment archives and figures, then publish a documented example dataset.
5. Implement and validate the native board backend and compare the two phases.

Frequency-instability and trigger-jitter simulations are later extensions in §3, p. 3, rather than blockers for the stable-signal experiment. Mass calibration, mass spectra, relative abundances, and decay fitting appear in older project code but are not required deliverables of this protocol.
