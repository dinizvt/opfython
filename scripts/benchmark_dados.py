# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Benchmark the OPF models over the real datasets and labelled fractions of the
``semi-supervised-ids`` project, instead of a synthetic dataset.

The features are exactly the ones the project produces (one-hot encoding plus
normalisation, ``LabelEncoder`` targets). They are cached to ``.npz`` on first
use and exported by the project's own virtualenv, so this script only needs
numpy regardless of what is installed in this repository's venv.
"""

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from opfython.models import SemiSupervisedOPF, SupervisedOPF

SCRIPTS_DIR = Path(__file__).resolve().parent
CACHE_DIR = SCRIPTS_DIR / ".cache_dados"

MODELS = {"opf": SupervisedOPF, "opf-semi": SemiSupervisedOPF}

# Runs inside the project's virtualenv to reuse its exact preprocessing.
EXPORT_CODE = """
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, {src!r})
from ssids.config import CICIDSConfig, NSLKDDConfig, UNSWConfig
from ssids.data.loader import DataLoader

CONFIGS = {{"nsl-kdd": NSLKDDConfig, "unsw-nb15": UNSWConfig, "cic-ids": CICIDSConfig}}

X_l, X_u, X_test, y_l, y_u, y_test = (
    DataLoader.get_dataset({dataset!r}, CONFIGS[{dataset!r}](mode={mode!r}))
    .load_and_preprocess_data(unlabeled_fraction=1 - {fraction!r})
)

Path({path!r}).parent.mkdir(parents=True, exist_ok=True)
np.savez(
    {path!r},
    X_l=X_l,
    y_l=y_l,
    X_test=X_test,
    y_test=y_test,
    X_u=X_u,
)
print(f"exported {{X_l.shape[0]}} labelled + {{X_u.shape[0]}} unlabelled, {{X_l.shape[1]}} features")
"""


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OPF benchmark over the real semi-supervised-ids datasets.")
    parser.add_argument("--dataset", default="nsl-kdd", choices=["nsl-kdd", "unsw-nb15", "cic-ids"], help="Real dataset to benchmark on.")
    parser.add_argument("--mode", default="binary", choices=["binary", "multiclass"], help="Target type.")
    parser.add_argument("--model", default="opf", choices=sorted(MODELS), help="OPF model to benchmark.")
    parser.add_argument("--fraction", type=float, default=0.05, help="Labelled fraction of the training set.")
    parser.add_argument("--runs", type=int, default=3, help="Timed repetitions; the median is reported.")
    parser.add_argument("--limit-unlabeled", type=int, default=None, help="Keep only the first N unlabelled samples, to iterate faster on opf-semi.")
    parser.add_argument("--ssids-src", default="/home/vitor/tcc/src", help="Path to the semi-supervised-ids source tree (provides the preprocessing).")
    parser.add_argument("--results-root", default="/home/vitor/tcc/results", help="Root of the stored project results, for the reference metrics.")
    return parser.parse_args()


def _cache_path(args: argparse.Namespace) -> Path:
    return CACHE_DIR / f"{args.dataset}_{args.mode}_{args.fraction}.npz"


def _export(args: argparse.Namespace, path: Path) -> None:
    """Produce the real preprocessed arrays using the project's own venv."""
    python = Path(args.ssids_src) / ".venv" / "bin" / "python"
    if not python.exists():
        raise SystemExit(f"Project interpreter not found at {python}. Run `uv sync` in {args.ssids_src} first.")

    code = EXPORT_CODE.format(
        src=str(args.ssids_src), dataset=args.dataset, mode=args.mode,
        fraction=args.fraction, path=str(path),
    )
    result = subprocess.run([str(python), "-c", code], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"Export failed:\n{result.stdout}\n{result.stderr}")
    print(result.stdout.strip())


def _load(args: argparse.Namespace) -> tuple[np.ndarray, ...]:
    path = _cache_path(args)
    if not path.exists():
        print(f"No cache at {path}, exporting from {args.ssids_src} ...")
        _export(args, path)
    with np.load(path) as data:
        return data["X_l"], data["y_l"], data["X_test"], data["y_test"], data["X_u"]


def _reference(args: argparse.Namespace) -> str:
    """Metrics recorded by the project for this configuration, if available."""
    path = (
        Path(args.results_root) / args.dataset / args.mode / args.model
        / f"labeled_{args.fraction}" / "results_summary.csv"
    )
    if not path.exists():
        return "n/a"
    try:
        values = np.genfromtxt(path, delimiter=",", names=True)
        return ", ".join(f"{k}={values[k]:.4f}" for k in values.dtype.names)
    except Exception:
        return "n/a"


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main() -> None:
    args = _parse_args()
    if not 0 < args.fraction < 1:
        raise SystemExit(f"`--fraction` should be in (0, 1), but got {args.fraction}.")

    X_l, y_l, X_test, y_test, X_u = _load(args)

    if args.limit_unlabeled is not None and X_u.shape[0] > args.limit_unlabeled:
        X_u = X_u[: args.limit_unlabeled]

    print(
        f"Dataset: {args.dataset} ({args.mode}) | model: {args.model} "
        f"| fraction: {args.fraction}"
    )
    print(
        f"Graph composition: {X_l.shape[0]} labelled + {X_u.shape[0]} unlabelled nodes"
        f" | {X_l.shape[1]} features | query: {X_test.shape[0]}"
    )
    print(f"Project reference metrics: {_reference(args)}")
    print(f"Peak RSS after load: {_peak_rss_mb():.0f} MB")

    # The input arrays are only read, so they are reused across runs: what is
    # measured is fit + predict, not data loading.
    fit_times, predict_times = [], []
    for _ in range(args.runs):
        opf = MODELS[args.model](distance="log_squared_euclidean", pre_computed_distance=None)

        start = time.time()
        if args.model == "opf-semi":
            opf.fit(X_l, y_l, X_u)
        else:
            opf.fit(X_l, y_l)
        fit_times.append(time.time() - start)

        start = time.time()
        opf.predict(X_test)
        predict_times.append(time.time() - start)

    fit_median = statistics.median(fit_times)
    predict_median = statistics.median(predict_times)
    print(f"fit() wall-clock: {fit_median:.2f} seconds (median of {args.runs})")
    print(f"predict() wall-clock: {predict_median:.2f} seconds (median of {args.runs})")
    print(f"total (fit+predict) wall-clock: {fit_median + predict_median:.2f} seconds")
    print(f"Peak RSS: {_peak_rss_mb():.0f} MB")


if __name__ == "__main__":
    main()
