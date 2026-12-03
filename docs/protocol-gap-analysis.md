# Pipeline gaps against the Red Pitaya protocol

Reviewed: 3 December 2026.

Source: [Protocolo Red Pitaya.pdf](Protocolo%20Red%20Pitaya.pdf), all 11 pages. Section and page references below refer to that document.

## Update after implementing saved-capture averaging

`DataProcessor.dft()` returns frequency and a normalized complex spectrum and
updates the processor's `Capture` container. The class now implements A–D
using dictionaries of these containers. The averaging methods currently stack arrays directly without alignment validation.
`main.py` loads saved `capture_*.csv` files, computes each FFT, runs all four
methods, verifies complex A/B agreement and plots the comparison. No hardware
acquisition runs in this offline entry point. The notebook remains a step-by-step
reference, and `averaging.N: 4` selects the first four saved captures.
`DataProcessor(capture, config)` now operates directly on that capture, without
separate x/y arrays. Amplitudes are derived from the stored complex spectrum.

The initial findings below are retained as a review snapshot. New acquisition
loops, controlled noise/SNR studies, measurement tables, timing reports, complete
experiment storage and Phase II remain outstanding. Saved CSVs do not establish
matching experimental settings, trigger alignment or independent added noise.

## Overall finding

The current pipeline implements the foundation of Phase I: generate one decaying triangular transient, optionally add noise, upload it, acquire a synchronized record, save a CSV, and display a time plot. A single-record FFT is implemented separately.

The main missing work is the repeated-measurement experiment: the four averaging methods, their comparison, spectral measurements, reproducible result storage, and the required figures. Phase II, running through the native API on the Red Pitaya, is also missing.

This is a source-code and local-test review. No hardware experiment was performed, so implemented SCPI sequences are not proof of correct timing or performance on the physical board.

## What is already implemented

| Protocol requirement | Evidence in the active code | Status |
| --- | --- | --- |
| Decaying triangle at 105 kHz; adjustable duration of 1–10 ms; 16,384 generator samples (§2, pp. 1–2) | `RecordTransient.generate_triangle()` and `validate_duration()` in [src/transient.py](../src/transient.py); settings in [config.yaml](../config.yaml) | Implemented. The one-second debug mode deliberately changes the protocol frequency and duration. |
| Gaussian noise calculated from active-waveform RMS and intended SNR (§3, pp. 2–3) | `add_white_noise()` | Implemented, including fresh noise on successive calls using the instance's random generator. The default configuration currently disables noise. |
| Fixed normalization across repetitions (§4, p. 3) | `add_white_noise()` uses `C = 1 + headroom_sigma * sigma`, rather than the measured maximum of each noisy realization | Implemented for unchanged waveform/noise settings. Overflow is rejected rather than clipped. |
| Whole transient played at `1/T`, one burst cycle and one repetition (§5, pp. 3–4) | `upload_signal()` | Implemented in the command sequence. |
| Acquisition longer than the transient, with pre/post margins (§6, pp. 4–5) | `capture_signal()`; default margins are 1 ms each | Implemented, including negative pre-trigger timestamps. |
| Arm ADC, select `AWG_PE`, trigger generator, wait, download (§7, p. 5) | `capture_signal()` | Implemented for one capture, with timeout and cleanup. |
| DC removal, windowing, one-sided FFT amplitude normalization (§§8–9, pp. 5–6) | `DataProcessor.dft()` in [src/data_processor.py](../src/data_processor.py) | Implemented when called explicitly, including DC/Nyquist exceptions. |
| Basic acquisition export and time-domain display (§§18–20, pp. 10–11) | `save_signal()`, `plot_signal()`, [main.py](../main.py) | Partial: one time/voltage CSV and one time plot per run. |

## Missing Phase I work

### 1. Connect processing to the main pipeline

**Protocol:** §20, p. 11, and §§8–14, pp. 5–8.

`main.main()` constructs `DataProcessor(time_s, voltage_v, config)` but never calls `processor.dft()` or consumes any analysis result. Construction intentionally performs no analysis. `RecordTransient.process_signal()` is also an empty placeholder.

- [ ] Add explicit processing orchestration after acquisition.
- [ ] Make calculated results available to plotting and storage.
- [ ] Keep acquisition, processing, plotting, and storage callable independently so processing can be reused in Phase II.

The existing FFT implementation can be reused; the immediate gap is calling it and retaining its results.

### 2. Add the sinusoidal control waveform

**Protocol:** §2, p. 2.

`prepare_signal()` always calls `generate_triangle()`. There is a square-pulse helper, but the protocol's control experiment requires a decaying sine.

- [ ] Add a waveform selection setting and decaying sine generator using the same frequency, decay, phase, duration, and sample grid.
- [ ] Run and compare both the triangle and sine experiments.

### 3. Add repeated acquisitions and the experiment conditions

**Protocol:** §3, pp. 2–3; §7, p. 5; §10, p. 7.

The entry point acquires exactly one record. Reusing `RecordTransient.run()` already generates fresh noise, but no experiment loop or repetition setting uses this capability.

- [ ] Support `M = 1, 4, 16, 64, 256` and produce a result for each value.
- [ ] For every repetition, prepare fresh noise, upload, arm, trigger, wait, and download. Replaying a single uploaded noisy waveform would make the added noise coherent.
- [ ] Run the suggested noiseless reference and 20, 10, and 0 dB input-SNR conditions. These SNR values are supported individually but are not orchestrated as a study.
- [ ] Check that records being averaged have matching sample counts, sample intervals, trigger alignment, and processing settings.
- [ ] Preserve the random-generator sequence across repetitions; do not reconstruct an identically seeded generator for every record.

The study can use separate batches or cumulative results at the requested M values; record which approach was used.

### 4. Preserve complex FFT values

**Protocol:** §§9 and 12, pp. 6–7.

`DataProcessor.dft()` calculates a complex `rfft`, immediately takes its absolute value, and retains only frequency and amplitude arrays. Phase information is therefore unavailable to downstream code.

- [ ] Expose or accumulate the complex FFT before taking its magnitude.
- [ ] Share preprocessing, frequency bins, FFT length, window gain, and one-sided endpoint handling between the individual FFT and all averaging methods.

The current default of mean subtraction matches the protocol's DC removal. Optional linear detrending is an additional analysis choice and should not silently replace the documented protocol baseline.

### 5. Implement all four averaging methods

**Protocol:** §§11–14, pp. 7–8.

None of these methods is implemented in the active pipeline. For each record, define `y_i = w * (x_i - mean(x_i))` and `X_i = rfft(y_i)` using identical settings.

| Method | Required calculation | Missing result |
| --- | --- | --- |
| A: time average, then FFT | `y_mean = mean(y_i)`; `X_time = rfft(y_mean)` | Averaged time waveform, complex FFT, and normalized amplitude |
| B: complex FFT average | `X_complex = mean(X_i)`; take magnitude after averaging | Complex average and normalized amplitude |
| C: amplitude average | Calculate each normalized `A_i`, then `A_mean = mean(A_i)` | Averaged amplitude spectrum |
| D: power average | `P_mean = mean(A_i**2)`; `A_rms = sqrt(P_mean)` | Averaged squared-amplitude spectrum and/or RMS spectral amplitude |

- [ ] Apply the same DC/Nyquist exceptions as the current single-record FFT.
- [ ] Retain the averaged waveform needed for the time-domain graph, documenting whether it is DC-corrected or windowed.
- [ ] Label units explicitly: amplitude in V and the protocol's squared-amplitude spectrum in V². A power spectral density in V²/Hz would require a different normalization.

### 6. Verify coherent averaging and quantify noise reduction

**Protocol:** §§12, 15–16, pp. 7–9; deliverables, p. 11.

- [ ] Numerically compare `X_time` and `X_complex`, reporting an error and a floating-point tolerance. Comparing only their magnitudes would miss phase errors.
- [ ] Measure coherent noise reduction against `1/sqrt(M)`.
- [ ] Compare measured SNR improvement against `10*log10(M)`: approximately 6.0, 12.0, 18.1, and 24.1 dB at M = 4, 16, 64, and 256.
- [ ] Compare amplitude/power averaging with coherent averaging, distinguishing reduced fluctuations from reduced mean noise level.
- [ ] Include these checks in automated numerical validation and in the experimental results.

Existing noise tests verify generation statistics and fresh sequences. They do not validate averaging, because no averaging implementation exists yet.

### 7. Calculate the required measurements

**Protocol:** §17, pp. 9–10.

For every M, produce a measurement table for the averaging comparisons containing:

- [ ] Measured fundamental frequency and amplitude.
- [ ] Amplitudes of the main observable odd harmonics.
- [ ] Fundamental peak FWHM, with the measurement convention documented.
- [ ] Noise-floor amplitude from a frequency interval without signal peaks or harmonics.
- [ ] Measured spectral SNR, using `20*log10(A_peak/A_noise)` with a documented noise statistic and interval.
- [ ] Measured acquisition and processing times, with the timing boundaries defined.

The configured input `noise.snr_db` is not a measurement of output spectral SNR. Similarly, the capture timeout clock is not a reported acquisition benchmark.

The default `fft.cutoff_khz: 500` includes the 105 kHz fundamental and 315 kHz third harmonic but excludes the 525 kHz fifth harmonic. Select and document a common analysis range that includes the harmonics being measured and respects both generator and acquisition sampling limits.

Archived `detect_peaks()` and `detect_harmonics()` methods in [src/data_processor_old.py](../src/data_processor_old.py) may provide a starting point. Their widths are measured at half prominence; that is not automatically the required half-maximum width when a nonzero baseline is present. Their global median/MAD noise estimate also does not replace the required signal-free interval.

### 8. Produce the full set of required graphs

**Protocol:** §18, p. 10.

`plot_signal()` can display one generated or acquired waveform. The pipeline does not produce the complete comparison figure set or save figures automatically.

- [ ] Noiseless generated waveform.
- [ ] Generated waveform with added noise.
- [ ] Single acquired waveform.
- [ ] Averaged time-domain waveform.
- [ ] Single-acquisition amplitude spectrum.
- [ ] FFT of the time-domain average.
- [ ] Complex FFT average.
- [ ] Averaged amplitude spectrum.
- [ ] Averaged power spectrum or RMS spectral amplitude.
- [ ] SNR versus M, including the expected coherent-averaging trend.

Use the same frequency range, window, and amplitude normalization throughout the spectral comparisons. Retain the noiseless and noisy generated references together rather than relying on separate manual runs whose settings may differ.

### 9. Save a reproducible experiment result

**Protocol:** §19, p. 10.

The current output CSV contains only `time_s` and `voltage_v`. The live YAML configuration can change later, so it is not a saved description of an individual experiment.

- [ ] Save a configuration snapshot and effective waveform parameters: amplitude, frequency, duration, decay, phase, waveform type, generator sample count, and DAC amplitude.
- [ ] Save noise settings, intended SNR, random seed/state sufficient to reproduce generated sequences, and the actual normalization factor C. State the resulting physical signal amplitude after scaling.
- [ ] Save effective ADC sampling frequency, record sample count, trigger settings, and M.
- [ ] Save the time axis and representative individual acquisitions.
- [ ] Save the averaged waveform, complex FFT average, averaged amplitude and power spectra, and frequency axis.
- [ ] Save acquisition and processing times, measurement tables, and processing settings, including window and FFT length.
- [ ] Provide a loader or documented analysis command for the saved result.

NPZ or HDF5 is recommended by the protocol; CSV can additionally hold the final processed spectrum. Saving complex arrays directly in NPZ would preserve phase information without an ad hoc CSV encoding.

## Missing Phase II work

**Protocol:** §21 and deliverables, p. 11.

The implemented backend uses remote SCPI sockets. There is no native Red Pitaya Python API backend or board-local experiment entry point.

- [ ] Add board-local waveform loading, DAC/ADC configuration, and synchronized acquisition through the native API.
- [ ] Reuse the processing code to calculate FFTs and accumulate all four averages locally.
- [ ] Store results on the board and document how to transfer the result file to the computer.
- [ ] Document board setup, compatible dependencies, and execution commands.
- [ ] Run comparable computer-controlled and board-local experiments and compare numerical results and acquisition/processing timings.

The existing array-based `DataProcessor` is a useful separation to preserve. Board compatibility and physical synchronization remain to be demonstrated on the target hardware.

## Validation and delivery gaps

The review ran:

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/pitaya-review-mpl .venv/bin/python -m unittest discover -s tests -v
```

Result: **35 tests passed; three test modules failed to import**. The failing modules are `test_receive_signal.py`, `test_start_signal.py`, and `test_start_test.py`, which import missing `src.receive_signal`, `src.start_signal`, and `src.start_test` modules respectively. The passing hardware tests use mocks; they do not establish physical-board correctness.

- [ ] Migrate or retire stale tests so full discovery succeeds, preserving useful coverage in tests of the active classes.
- [ ] Correct README claims that older acquisition scripts are retained: those modules are absent from this checkout.
- [ ] Add validation for the new averaging methods, complex equivalence, noise-reduction trend, and saved-result round trips.
- [ ] Extend the existing run instructions to cover the complete experiment and both execution phases.
- [ ] Supply a documented protocol example dataset with its parameters, plots, four-method comparison, and validation results. Existing `data/` and `outputs/` CSVs provide samples, but do not contain the full repeated-measurement study or its saved metadata.
- [ ] If the packaged `pitaya` command is offered as a run command, connect it to the experiment: [src/pitaya/__init__.py](../src/pitaya/__init__.py) currently only prints a greeting. The documented `python main.py` route does execute acquisition.

## Suggested implementation order

1. Connect the FFT to orchestration and preserve complex results.
2. Add the sine control, repeated acquisitions, and suggested SNR/M conditions.
3. Implement all four averages with shared preprocessing and normalization.
4. Validate complex equivalence and noise reduction; add spectral measurements and timing.
5. Save complete results and produce all required graphs and an example dataset.
6. Implement and validate the native board backend, then compare both phases.

Frequency-instability and trigger-jitter simulation are explicitly later extensions in §3, p. 3. They are useful follow-up studies, rather than blockers for the initial stable-signal experiment. Mass calibration, mass spectra, relative abundances, and decay fitting appear in older project analysis code but are not required deliverables of this protocol.
