"""Loaders for the Welltory PPG dataset (plain text parsing only).

Files are parsed as numbers only. Nothing from the dataset is executed.
"""
from __future__ import annotations

import os

import numpy as np

EXPECTED_HEADER = ["time", "R", "G", "B"]


def load_welltory_recording(folder):
    """Return ``(t_s, rgb, rr_ms)`` for one ``subject_XX`` folder.

    ``PPG.csv`` has a header ``time,R,G,B`` with time in milliseconds since
    the start of the measurement and the per-frame mean of each colour
    channel. ``RR.txt`` holds space-separated RR intervals in milliseconds
    from the Polar H10 strap (datatypes.md of the dataset). A header that
    differs from the documented one raises ``ValueError``.
    """
    path = os.path.join(folder, "PPG.csv")
    with open(path, "r", encoding="utf-8") as fh:
        header = [h.strip() for h in fh.readline().strip().split(",")]
    if header != EXPECTED_HEADER:
        raise ValueError(f"unexpected header in {path}: {header}")
    a = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=float)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError(f"unexpected shape {a.shape} in {path}")
    with open(os.path.join(folder, "RR.txt"), "r", encoding="utf-8") as fh:
        rr = np.array(fh.read().split(), float)
    return a[:, 0] / 1000.0, a[:, 1:4], rr


def list_welltory_recordings(root):
    """Sorted list of ``subject_XX`` folders under the dataset ``data`` directory."""
    return sorted(os.path.join(root, d) for d in os.listdir(root)
                  if d.startswith("subject_") and os.path.isdir(os.path.join(root, d)))
