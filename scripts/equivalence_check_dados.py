# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Equivalence check of ``fit`` + ``predict`` over a real dataset.

Same shape as ``scripts/equivalence_check.py`` (the synthetic one), with the
features of the ``semi-supervised-ids`` project instead of generated ones.

    ./.venv/bin/python scripts/equivalence_check_dados.py --generate
    ./.venv/bin/python scripts/equivalence_check_dados.py --compare

``--generate`` stores the output of both models in ``.golden_dados/``;
``--compare`` re-runs them and requires exact equality: integers with ``==``
and floats with ``np.array_equal`` over their raw 64-bit pattern, so no
tolerance is ever applied. Any divergence is reported with the field and the
index, and the script exits with a non-zero status.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_dados import _cache_path, _export  # noqa: E402

from opfython.models import SemiSupervisedOPF, SupervisedOPF  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
GOLDEN_DIR = SCRIPTS_DIR / ".golden_dados"

MODELS = {"opf": SupervisedOPF, "opf-semi": SemiSupervisedOPF}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Equivalence check over a real dataset.")
    parser.add_argument("--generate", action="store_true", help="Run the models and store their output.")
    parser.add_argument("--compare", action="store_true", help="Run the models and compare them with the stored output.")
    parser.add_argument("--dataset", default="nsl-kdd", choices=["nsl-kdd", "unsw-nb15", "cic-ids"], help="Real dataset to use.")
    parser.add_argument("--mode", default="binary", choices=["binary", "multiclass"], help="Target type.")
    parser.add_argument("--fraction", type=float, default=0.05, help="Labelled fraction of the training set.")
    parser.add_argument("--limit-unlabeled", type=int, default=20000, help="Keep only the first N unlabelled samples for opf-semi.")
    parser.add_argument("--ssids-src", default="/home/vitor/tcc/src", help="Path to the semi-supervised-ids source tree.")
    return parser.parse_args()


def _load(args: argparse.Namespace) -> tuple[np.ndarray, ...]:
    """Load the cached real features, exporting them on first use."""

    export_args = argparse.Namespace(
        dataset=args.dataset, mode=args.mode, fraction=args.fraction, ssids_src=args.ssids_src
    )
    path = _cache_path(export_args)
    if not path.exists():
        print(f"No cache at {path}, exporting from {args.ssids_src} ...")
        _export(export_args, path)

    with np.load(path) as data:
        X_l, y_l, X_test, y_test, X_u = (data[k] for k in ("X_l", "y_l", "X_test", "y_test", "X_u"))

    if args.limit_unlabeled is not None and X_u.shape[0] > args.limit_unlabeled:
        X_u = X_u[: args.limit_unlabeled]

    return X_l, y_l, X_test, y_test, X_u


def _output(model: object, preds: list[int]) -> dict[str, np.ndarray]:
    """Collect the output of a fitted model, in a form that can be compared exactly."""

    subgraph = model.subgraph
    nodes = subgraph.nodes

    return {
        "preds": np.asarray(preds, dtype=np.int64),
        "cost": np.asarray([node.cost for node in nodes], dtype=np.float64),
        "pred": np.asarray([node.pred for node in nodes], dtype=np.int64),
        "label": np.asarray([node.label for node in nodes], dtype=np.int64),
        "predicted_label": np.asarray([node.predicted_label for node in nodes], dtype=np.int64),
        "status": np.asarray([node.status for node in nodes], dtype=np.int64),
        "idx_nodes": np.asarray(subgraph.idx_nodes, dtype=np.int64),
    }


def _run(model_name: str, data: tuple[np.ndarray, ...]) -> dict[str, np.ndarray]:
    """Fit and predict one model over the real features."""

    X_l, y_l, X_test, _, X_u = data
    model = MODELS[model_name](distance="log_squared_euclidean", pre_computed_distance=None)

    if model_name == "opf-semi":
        model.fit(X_l, y_l, X_u)
    else:
        model.fit(X_l, y_l)

    return _output(model, model.predict(X_test))


def _compare(model_name: str, current: dict[str, np.ndarray], golden: dict[str, np.ndarray]) -> list[str]:
    """Return one message per field that diverged from the stored output."""

    problems = []
    for field in sorted(golden):
        left, right = current[field], golden[field]
        if left.shape != right.shape:
            problems.append(f"{model_name}: `{field}` has shape {left.shape}, stored {right.shape}")
            continue

        if right.dtype == np.float64:
            diff = left.view(np.int64) != right.view(np.int64)
        else:
            diff = left != right

        if diff.any():
            index = int(np.flatnonzero(diff)[0])
            problems.append(
                f"{model_name}: `{field}` diverges at index {index}/{left.size}: "
                f"got {left[index]!r}, stored {right[index]!r} ({int(diff.sum())} values)"
            )

    return problems


def main() -> None:
    args = _parse_args()
    if args.generate == args.compare:
        raise SystemExit("Pass exactly one of `--generate` or `--compare`.")

    data = _load(args)
    print(
        f"Dataset: {args.dataset} ({args.mode}) | {data[0].shape[0]} labelled + "
        f"{data[4].shape[0]} unlabelled nodes | {data[0].shape[1]} features | "
        f"query: {data[2].shape[0]}"
    )

    if args.generate:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    failures = []
    for model_name in MODELS:
        output = _run(model_name, data)
        golden_path = GOLDEN_DIR / f"{args.dataset}_{args.mode}_{args.fraction}_{model_name}.npz"

        if args.generate:
            np.savez(golden_path, **output)
            print(f"{model_name}: stored {golden_path.name}")
            continue

        if not golden_path.exists():
            raise SystemExit(f"Missing {golden_path}; run `--generate` first.")

        with np.load(golden_path) as stored:
            golden = {key: stored[key] for key in stored.files}

        problems = _compare(model_name, output, golden)
        failures += problems
        for problem in problems:
            print(f"FAIL {problem}")
        if not problems:
            print(f"{model_name}: identical to the stored output")

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
