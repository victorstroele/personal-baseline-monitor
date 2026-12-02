#!/usr/bin/env python3
"""Export the LifeSnaps 5-minute HRV from mongo_rais_anonymized/fitbit.bson to lifesnaps_hrv_details.csv.

Thin wrapper around pbdata.lifesnaps_bson (same arguments: --bson, --out, --inspect, --type, --limit), so it
runs without PYTHONPATH.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pbdata.lifesnaps_bson import main  # noqa: E402

if __name__ == "__main__":
    main()
