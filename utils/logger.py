"""
logger.py
---------
Configures a named logger that writes to:
  - a per-experiment log file
  - runs/latest.log  (overwritten each run for quick inspection)
  - stdout (INFO level and above)
"""

import logging
import os


def get_logger(log_dir: str = "runs/", name: str = "train") -> logging.Logger:
    """
    Build and return a configured Logger instance.

    Re-uses an existing logger if handlers are already attached,
    avoiding duplicate log entries when called multiple times.

    Args:
        log_dir: Directory for the per-experiment log file.
        name:    Logger name (also used as the log filename).

    Returns:
        Configured Logger instance.
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Guard against attaching duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    # Per-experiment file handler (appends)
    file_handler = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))

    # Latest-run file handler (overwritten each run)
    latest_handler = logging.FileHandler(os.path.join("runs", "latest.log"), mode="w")

    for handler in (file_handler, latest_handler):
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    # Console handler — only INFO and above to reduce noise
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
