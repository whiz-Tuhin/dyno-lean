"""Capture KVCR key history only for the untimed engine calibration."""

import logging
import os

if destination := os.environ.get("DYNO_LEAN_KVCR_HISTORY"):
    logger = logging.getLogger("kvcr.runtime.core")
    logger.addHandler(logging.FileHandler(destination, mode="a", encoding="utf-8"))
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
