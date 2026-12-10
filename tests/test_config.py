import os
from copy import deepcopy
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.config import CONFIG_PATH, DEFAULTS


class ConfigTests(unittest.TestCase):
    def test_main_imports_shared_config_without_hardware(self):
        config = deepcopy(DEFAULTS)
        config["output"]["directory"] = "custom-output"
        with (
            patch("src.config.DEFAULTS", config),
            patch("socket.create_connection", side_effect=AssertionError("Unexpected network")),
        ):
            namespace = runpy.run_path(str(CONFIG_PATH.parent / "main.py"))
        self.assertIs(namespace["DEFAULTS"], config)
        self.assertEqual(namespace["CONFIG_PATH"], CONFIG_PATH)
        self.assertIn("RecordTransient", namespace)

    def test_processor_loads_config_outside_repository(self):
        root = Path(__file__).resolve().parent.parent
        env = {**os.environ, "PYTHONPATH": str(root), "MPLBACKEND": "Agg"}
        with tempfile.TemporaryDirectory() as directory:
            env["MPLCONFIGDIR"] = directory
            result = subprocess.run(
                [sys.executable, "-c", """
import numpy as np
from src.config import CONFIG_PATH, DEFAULTS
from src.data_processor import Capture, DataProcessor

assert CONFIG_PATH.is_file()
processor = DataProcessor(Capture(np.arange(16) * 1e-6, np.ones(16)), config=DEFAULTS)
assert processor.config['fft']['padding_factor'] == DEFAULTS['fft']['padding_factor']
assert processor.config['fft']['cutoff_khz'] == DEFAULTS['fft']['cutoff_khz']
frequencies, amplitudes = processor.dft()
assert len(frequencies) > 0
assert np.all(amplitudes == 0)
"""],
                cwd=directory, env=env, capture_output=True, text=True,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
