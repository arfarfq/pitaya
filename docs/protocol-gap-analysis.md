# Pipeline status against the Red Pitaya protocol

Updated: 3 December 2026. Reference: [Protocolo Red Pitaya.pdf](Protocolo%20Red%20Pitaya.pdf), 11 pages.

## Implemented Phase I workflow

The active application now has three configurable, mutually exclusive sources:

```yaml
mode: Saved_Data_Mode # Dummy, Saved_Data_Mode, or Experimental
```

| Mode | Source behavior |
| --- | --- |
| Dummy | Local transient generation, using the existing dummy behavior and optional fresh noise. No hardware connection. |
| Saved_Data_Mode | CSV loading only. No generator or hardware connection. |
| Experimental | Repeated remote SCPI generation/upload, synchronized acquisition and download. |

All modes feed the same `Capture`/`DataProcessor` processing. Relative input and
result paths resolve against `config.yaml`. `saved_data.directory` selects inputs;
`output.directory` holds separate run folders. The default remains saved-data mode.

| Protocol area | Current implementation |
| --- | --- |
| Test signal (§2, pp. 1–2) | Decaying triangle and sine control selected with `waveform.type`; configurable frequency/phase/decay, duration checks and standard 16,384-sample generator buffer. Existing one-second debug scaling retained. |
| Noise and normalization (§§3–4, pp. 2–3) | Gaussian noise from active-waveform RMS and intended SNR; fixed normalization within each condition; fresh RNG draws per repetition. Initial RNG state and normalization are saved for generated runs. |
| Arbitrary generation and acquisition (§§5–7, pp. 3–5) | Existing burst-at-1/T and arm-before-trigger SCPI sequence, margins, completion polling and cleanup. Experimental repeats that complete sequence using one recorder instance. |
| Single-record Fourier analysis (§§8–9, pp. 5–6) | DC removal, common window/padding/cutoff and normalized complex FFT. Phase retained, DC/Nyquist handled, timestamp grid checked. No FFT cache. Default cutoff keeps the fifth harmonic. |
| Repetition-count study (§10, p. 7) | `averaging.counts` specifies requested cumulative counts; `averaging.N` selects total records. Insufficient saved-data counts are reported as skipped, with the actual available count also analyzed. |
| A: time average, then FFT (§11, p. 7) | Average raw voltages, then apply common DC removal/window/FFT, which is equivalent to averaging those linear preprocessing operations. |
| B: complex FFT average (§12, p. 7) | Average normalized complex FFTs before taking magnitude. |
| C: amplitude average (§13, p. 8) | Average individual magnitudes. |
| D: power average (§14, p. 8) | Average squared magnitudes and return both squared-amplitude power (V²) and RMS spectral amplitude (V). |
| Complex equivalence (§12, p. 7) | A/B checked and maximum complex error recorded for every count. |
| Noise/SNR study (§§15–16, pp. 8–9) | Measured noise/SNR by count and method, expected coherent gain/noise columns, measured gain and plotted trends. Optional generated/acquired noiseless/20/10/0 dB condition sweep. |
| Measurements (§17, pp. 9–10) | Fundamental/harmonic frequencies and amplitudes, amplitude FWHM, signal-free-band RMS noise, spectral noise spread, measured SNR, source and processing times. Missing detections/crossings are recorded as null. |
| Figures (§18, p. 10) | Single/average time traces, single spectrum, A/B overlay, C, D power and RMS, SNR/noise versus count, and generated noiseless/noisy references. Saved as PNGs; optional interactive display. |
| Reproducible storage (§19, p. 10) | Per-run NPZ arrays, YAML configuration, JSON metadata/measurements, CSV metrics/harmonics/final spectrum, figures and Markdown report. Loader restores stored arrays and metrics without recalculation. |

## Configuration and interpretation

- The protocol's M is called `averaging.N` in this code; it is distinct from record sample count. `N: null` uses all saved files or the largest requested count for Dummy/Experimental.
- Batch sizes use cumulative prefixes of one sequence. They are not independent datasets at every N.
- Saved CSVs contain time/voltage only. The output explicitly marks original acquisition settings as unknown; current YAML settings are analysis assumptions for those inputs.
- No artificial noise-condition sweep is applied to saved records. Analyze separately labeled datasets instead.
- `waveform.one_second` divides fundamental, analysis noise-band frequencies and search widths by the debug factor while stretching duration and decay.
- Noise floor is RMS amplitude in the configured signal-free band after excluding expected peak neighborhoods. Standard deviation is across those spectral bins, not a replicate-to-replicate uncertainty estimate.
- Spectral peak searches use the configured fundamental and harmonic orders. A peak must exceed three times the RMS spectral noise. FWHM is amplitude half-height above that baseline, not half-prominence width or power-spectrum width.
- `noise.snr_db` specifies time-domain injected noise; it is not the measured output spectral SNR.
- D power follows the protocol's squared-peak-amplitude convention, not a PSD. Zero padding changes bin spacing, not physical resolution.
- Source timing means generation in Dummy, loading in Saved_Data_Mode, and generation/upload/acquisition/download wall time in Experimental. Acquisition time is reported only for Experimental. Processing timing excludes plotting/saving.
- When deliberate noise is disabled, repeating an identical generated record need not show a 1/sqrt(N) reduction. When noise settings change, normalization changes the effective signal amplitude; that factor is retained in the generated metadata.
- Averaging functions retain their requested basic direct-stack style. Select records with matching sample grids, FFT settings and trigger alignment. A/B mathematical agreement alone does not establish physical alignment or noise independence.

## Verification completed

Full discovery now passes: **54 tests, no failures or skipped legacy modules**.
The old test modules were migrated to current `RecordTransient` and
`Capture`/`DataProcessor` interfaces. Coverage includes mode isolation, fresh
seeded noise, experimental sequencing with mocks, failure cleanup, sine/debug
behavior, normalization, phase, all four averages, known FWHM/SNR, persistence
round trips and plotting.

A seeded Dummy test run with 10 dB injected noise and 256 records gave:

| Count | Measured coherent SNR gain | Expected gain |
| --- | --- | --- |
| 1 | 0 dB | 0 dB |
| 4 | 6.37 dB | 6.02 dB |
| 16 | 11.96 dB | 12.04 dB |
| 64 | 18.39 dB | 18.06 dB |
| 256 | 24.06 dB | 24.08 dB |

The final normalized complex A/B difference was about 8.3 × 10⁻¹⁷.
The existing eight saved files also process at counts 1, 4 and 8; larger requested
counts are explicitly reported as unavailable. Their original experimental
settings/noise conditions are not verified.

## Remaining work outside this implementation

- [ ] Validate actual board trigger timing, analog amplitude, complete record capture and measured noise behavior. This session did not acquire physical hardware data; automated Experimental tests use mocked I/O.
- [ ] Collect a controlled physical dataset for all requested counts and SNR conditions; compare triangle and sine runs on hardware. Supporting code is now present, but simulated results are not experimental evidence.
- [ ] Implement Phase II through the native Red Pitaya Python API (§21, p. 11), with local FFT/averaging/storage and file transfer instructions.
- [ ] Compare numerical results and timings between computer-controlled and board-local execution.
- [ ] Wire the packaged `pitaya` console command if it is intended as a supported entry point; use `python main.py` currently.

Frequency/trigger-jitter simulation remains an optional later extension (§3, p. 3).
Mass calibration, mass spectra, relative abundances and decay fitting are outside
this protocol's required deliverables. The earlier FFT/averaging/SNR/storage gaps
should not be treated as still-unimplemented features.
