"""Run a configured transient experiment, then optionally save and plot it."""

from datetime import datetime

from src.config import CONFIG_PATH, DEFAULTS
from src.transient import RecordTransient
from src.data_processor import DataProcessor

def main(config=None):
    # Use the YAML settings unless a caller supplies a configuration explicitly.
    config = DEFAULTS if config is None else config

    experiment = RecordTransient(config)
    time_s, voltage_v = experiment.run()

    processor = DataProcessor(time_s, voltage_v, config)


    dummy = config["mode"]["dummy"]
    label = "Generated waveform (dummy)" if dummy else "Hardware capture"
    print(f"{label}: {voltage_v.size:,} samples (seconds, volts).")

    if config["output"]["save_data"]:
        # A timestamped name keeps each capture in its own CSV file.
        prefix = "generated" if dummy else "capture"
        filename = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        output_dir = CONFIG_PATH.parent / config["output"]["directory"]
        path = experiment.save_signal(time_s, voltage_v, output_dir / filename)
        print(f"Saved data to {path}")

    if config["plot"]["enabled"]:
        # Save first: the plot window can block until the user closes it.
        experiment.plot_signal(time_s, voltage_v)



if __name__ == "__main__":
    main()
