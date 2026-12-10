"""Load processing defaults from the repository's configuration file."""

from pathlib import Path

import yaml


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def validate_mode(mode):
    """Reject unknown or legacy mode settings before any experiment I/O."""
    if not isinstance(mode, str) or mode not in ("record", "dummy", "read"):
        raise ValueError("mode must be 'record', 'dummy', or 'read'")
    return mode


with CONFIG_PATH.open(encoding="utf-8") as config_file:
    DEFAULTS = yaml.safe_load(config_file)
