"""Capture KVCR key history only for the untimed engine calibration."""

import logging
import os

if destination := os.environ.get("DYNO_LEAN_KVCR_HISTORY"):
    logger = logging.getLogger("kvcr.runtime.core")
    logger.addHandler(logging.FileHandler(destination, mode="a", encoding="utf-8"))
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

if mode := os.environ.get("DYNO_LEAN_KVCR_FILTER"):
    from experiments.kvcr_selective_restore import install

    install(mode)

if directory := os.environ.get("DYNO_LEAN_KVCR_TRACE"):
    from experiments.kvcr_promotion_trace import install

    install(directory)

if mode := os.environ.get("DYNO_LEAN_KVCR_BUDGET"):
    from experiments.kvcr_promotion_budget import install

    install(mode)

if mode := os.environ.get("DYNO_LEAN_KVCR_G3_ADMISSION"):
    from experiments.kvcr_g3_admission import install

    install(mode)
