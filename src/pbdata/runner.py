"""Command-line plumbing shared by the scripts in ``scripts/``: arguments, loading, output guard, README.

Integrity rules enforced here:
* an output folder inside ``results/`` is refused when the input data is synthetic (any path or file name
  under the data folder containing "synthetic");
* every output folder receives a README.md with the command, the inputs and the date.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import pbdata
from .common import DataFormatError, person_series

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"

SIMULATION_NOTE = ("Deviations, steps and ramps added to the series are SIMULATIONS (pbdetect.inject). They are "
                   "added to real series and must be described as simulated in any text.")


def base_parser(description: str, default_datasets=None, seeds=(0, 1, 2, 3, 4)) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-dir", required=True,
                   help="root folder with one sub-folder per dataset: " + ", ".join(pbdata.DATASETS))
    p.add_argument("--out-dir", required=True, help="output folder (created; e.g. results/e2)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(seeds), help="random seeds")
    p.add_argument("--datasets", nargs="+", default=default_datasets,
                   help="datasets to use (default: %s)" % (" ".join(default_datasets) if default_datasets
                                                           else "every dataset folder found"))
    p.add_argument("--indicators", nargs="+", default=None, help="restrict to these indicators")
    p.add_argument("--min-periods", type=int, default=14,
                   help="minimum valid periods for a person-indicator series to be used")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (people)")
    p.add_argument("--loader-args", default=None,
                   help='JSON string or file with keyword arguments per dataset, e.g. '
                        '\'{"subject_a": {"dayfirst": true}, "subject_b": {"local_tz": "America/Sao_Paulo"}}\'')
    p.add_argument("--no-figures", action="store_true", help="write CSVs only")
    return p


def parse_loader_args(text):
    if not text:
        return {}
    path = Path(text)
    raw = path.read_text() if path.is_file() else text
    cfg = json.loads(raw)
    unknown = set(cfg) - set(pbdata.DATASETS)
    if unknown:
        raise SystemExit(f"--loader-args: unknown dataset(s) {sorted(unknown)}; known: {list(pbdata.DATASETS)}")
    return cfg


def data_is_synthetic(data_dir) -> bool:
    root = Path(data_dir).resolve()
    if "synthetic" in str(root).lower():
        return True
    return any("synthetic" in str(p.relative_to(root)).lower() for p in root.rglob("*"))


def guard_output(out_dir, data_dir) -> Path:
    """Create out_dir; refuse to write synthetic-data outputs inside results/."""
    out = Path(out_dir).resolve()
    inside_results = out == RESULTS_DIR or RESULTS_DIR in out.parents
    if inside_results and data_is_synthetic(data_dir):
        raise SystemExit(f"Refusing to write outputs of synthetic data ({data_dir}) into {RESULTS_DIR}. "
                         "Synthetic data only lives in tests/.")
    out.mkdir(parents=True, exist_ok=True)
    return out


def describe_folder(folder: Path, limit: int = 25) -> dict:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in files)
    shown = [{"file": str(p.relative_to(folder)), "bytes": p.stat().st_size,
              "modified_utc": dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")}
             for p in files[:limit]]
    return {"folder": folder.name, "n_files": len(files), "total_bytes": size, "files": shown}


@dataclass
class RunContext:
    script: str
    argv: list
    args: argparse.Namespace
    out_dir: Path
    started: str
    synthetic: bool
    inputs: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def warn(self, msg: str) -> None:
        print(f"[{self.script}] WARNING: {msg}", file=sys.stderr)
        self.warnings.append(msg)


def start_run(script: str, argv, args) -> RunContext:
    out = guard_output(args.out_dir, args.data_dir)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return RunContext(script, list(argv), args, out, now, data_is_synthetic(args.data_dir))


def load_all(ctx: RunContext, required=None, self_reports: bool = False):
    """Load every requested dataset. Returns {name: tidy} (and {name: reports} if self_reports)."""
    a = ctx.args
    root = Path(a.data_dir)
    if not root.is_dir():
        raise SystemExit(f"--data-dir {root} does not exist")
    loader_args = parse_loader_args(getattr(a, "loader_args", None))
    found = pbdata.available(root)
    wanted = a.datasets or found
    if self_reports:
        wanted = [w for w in wanted if w in pbdata.HAS_SELF_REPORTS]
    tidy, reports = {}, {}
    for name in wanted:
        if name not in pbdata.DATASETS:
            raise SystemExit(f"Unknown dataset '{name}'. Known: {list(pbdata.DATASETS)}")
        if name not in found:
            if a.datasets:
                raise SystemExit(f"Dataset folder {root / name} is missing or empty. Folders found: {found}")
            continue
        kw = loader_args.get(name, {})
        print(f"[{ctx.script}] loading {name} ...", file=sys.stderr)
        t = pbdata.load_dataset(name, root, **kw)
        if a.indicators:
            t = t[t["indicator"].isin(a.indicators)]
        tidy[name] = t
        ctx.inputs[name] = describe_folder(root / name)
        ctx.inputs[name]["loader_args"] = kw
        if self_reports:
            rkw = {"hrv_ids": sorted(t["person_id"].unique())} if name == "baigutanova" else {}
            reports[name] = pbdata.load_self_reports(name, root, **rkw)
    if required and not tidy:
        raise SystemExit(f"None of the datasets {required} was found under {root}. Found: {found}")
    if not tidy:
        raise SystemExit(f"No dataset found under {root}. Expected sub-folders: {list(pbdata.DATASETS)}")
    return (tidy, reports) if self_reports else tidy


def series_table(tidy: pd.DataFrame, indicator: str, min_periods: int) -> dict:
    """person -> pandas Series on the person's own daily calendar, keeping people with >= min_periods."""
    return person_series(tidy, indicator, min_periods=min_periods)


def iter_series(tidy_by_dataset: dict, min_periods: int):
    """Yield (dataset, indicator, {person: Series})."""
    for ds, tidy in tidy_by_dataset.items():
        for ind in sorted(tidy["indicator"].unique()):
            s = series_table(tidy, ind, min_periods)
            if s:
                yield ds, ind, s


def command_line(ctx: RunContext) -> str:
    return "python3 " + " ".join(shlex.quote(x) for x in [f"scripts/{ctx.script}"] + ctx.argv)


def write_readme(ctx: RunContext, title: str, description: str, outputs: dict, notes=()) -> Path:
    """README.md of an output folder: command, inputs, date, parameters, environment, outputs."""
    import matplotlib

    finished = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [f"# {title}", ""]
    if ctx.synthetic:
        lines += ["**SYNTHETIC TEST DATA. Nothing in this folder is a result.**", ""]
    lines += [description, "", "## Command", "", "```", command_line(ctx), "```", "",
              f"Run started {ctx.started}, finished {finished}.", "", "## Inputs", ""]
    lines.append(f"Data root: `{ctx.args.data_dir}`")
    lines.append("")
    for name, info in ctx.inputs.items():
        lines.append(f"- `{name}`: {info['n_files']} file(s), {info['total_bytes'] / 1e6:.1f} MB in "
                     f"`{info['folder']}`, loader arguments {json.dumps(info.get('loader_args', {}))}")
        for f in info["files"]:
            lines.append(f"  - `{f['file']}` ({f['bytes']} bytes, modified {f['modified_utc']} UTC)")
        if info["n_files"] > len(info["files"]):
            lines.append(f"  - ... {info['n_files'] - len(info['files'])} more file(s)")
    params = {k: v for k, v in vars(ctx.args).items()}
    lines += ["", "## Parameters", "", "```json", json.dumps(params, indent=2, default=str), "```", "",
              "## Environment", "",
              f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
              f"matplotlib {matplotlib.__version__}, platform {platform.platform()}.", "",
              "## Outputs", ""]
    for name, desc in outputs.items():
        lines.append(f"- `{name}`: {desc}")
    notes = list(notes) + [f"Warning during the run: {w}" for w in ctx.warnings]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    path = ctx.out_dir / "README.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def save_csv(ctx: RunContext, df: pd.DataFrame, name: str) -> str:
    df.to_csv(ctx.out_dir / name, index=False, float_format="%.6g")
    return name
