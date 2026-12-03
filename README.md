# Pitaya / Racetrap signal processing

Run the four averaging methods on saved captures:

```sh
uv run python main.py
```

`main.py` reads `capture_*.csv` from the directory configured by
`output.directory` (default `outputs/`). Paths are resolved relative to
`config.yaml`. Each CSV must contain `time_s` and `voltage_v` columns.
Use captures recorded with the same experiment settings and aligned triggers.
Matching time axes alone do not prove physical alignment or independent noise.

The current entry point processes saved data only. It does not generate signals,
connect to the board, or write new capture files. Hardware settings and
`output.save_data` are not used in this offline workflow. `plot.enabled` controls
the comparison figure.

## DataProcessor and Capture

`Capture` holds one capture's `time_s`, `voltage_v`, `frequency_khz`, and
normalized complex `spectrum`. Pass it to `DataProcessor(capture, config)`;
the processor keeps that same object as `.data` and fills its FFT fields.
There are no separate `x` and `y` arrays on the processor.
Every `dft()` call recalculates and updates the container; no FFT is reused.

```python
import numpy as np
from src.data_processor import Capture, DataProcessor

capture = Capture(time_s, voltage_v)
processor = DataProcessor(capture, config)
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

## Run a selected number of captures

```python
from main import main

from copy import deepcopy
from src.config import DEFAULTS

config = deepcopy(DEFAULTS)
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
