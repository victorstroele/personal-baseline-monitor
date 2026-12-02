#!/usr/bin/env python3
"""Inspect every dataset folder under --data-dir: files found, columns and first rows. Loads nothing else.

Run this first after downloading the data. With --out the report is also saved to a text file (it holds column
names and five rows per file, so do not share it for data you are not allowed to share).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pbdata  # noqa: E402


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", required=True)
    p.add_argument("--datasets", nargs="+", default=None)
    p.add_argument("--out", default=None, help="also save the report to this text file")
    a = p.parse_args(argv)
    root = Path(a.data_dir)
    names = a.datasets or list(pbdata.DATASETS)
    buf = io.StringIO()
    for name in names:
        with contextlib.redirect_stdout(buf):
            print("#" * 100)
            print(f"# DATASET {name}: {root / name}")
            print("#" * 100)
            if not (root / name).is_dir():
                print(f"folder not found (expected {root / name})")
                continue
            try:
                pbdata.inspect_dataset(name, root)
            except Exception as exc:  # report and continue with the next dataset
                print(f"inspection failed: {type(exc).__name__}: {exc}")
    text = buf.getvalue()
    print(text)
    if a.out:
        Path(a.out).write_text(text)
        print(f"saved {a.out}")
    return text


if __name__ == "__main__":
    main()
