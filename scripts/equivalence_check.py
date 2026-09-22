# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Bit-exact equivalence harness for the OPF models.

Generates deterministic fixed cases, runs `fit` + `predict`, and either stores
the full node state in `golden/<case>.npz` (--generate) or re-executes and
compares every field exactly (--compare, exit code != 0 on any divergence).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification

from opfython.models import KNNSupervisedOPF, SemiSupervisedOPF, SupervisedOPF, UnsupervisedOPF

import logging

logging.disable(logging.INFO)

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden"

NODE_FIELDS = ("label", "predicted_label", "pred", "cost", "cluster_label", "status")


def _make_dataset(seed: int, n_train: int = 90, n_val: int = 40, n_classes: int = 3):
    X, Y = make_classification(
        n_samples=n_train + n_val,
        n_features=8,
        n_informative=6,
        n_classes=n_classes,
        n_clusters_per_class=1,
        flip_y=0.02,
        random_state=seed,
    )
    return X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]


def _dump_case(name: str, subgraph, preds: dict, generate: bool) -> None:
    nodes = subgraph.nodes
    data = {
        "preds": np.asarray(preds["preds"]),
        "clusters": np.asarray(preds.get("clusters", [0])),
        "idx_nodes": np.asarray(subgraph.idx_nodes),
    }
    for field in NODE_FIELDS:
        values = [getattr(node, field) for node in nodes]
        data[field] = np.asarray(values)

    path = GOLDEN_DIR / f"{name}.npz"
    if generate:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **data)
        print(f"[generate] {name}: saved {path}")
        return True

    golden = np.load(path)
    divergences = []
    for key in data:
        new = data[key]
        old = golden[key]
        if new.dtype.kind in "fc":
            equal = np.array_equal(new, old)
        else:
            equal = bool(np.all(new == old)) and new.shape == old.shape
        if not equal:
            if new.shape == old.shape:
                idx = int(np.flatnonzero(new != old)[0])
                divergences.append(f"  field={key} index={idx} golden={old[idx]!r} new={new[idx]!r}")
            else:
                divergences.append(f"  field={key} shape golden={old.shape} new={new.shape}")

    if divergences:
        print(f"[compare] {name}: DIVERGED")
        print("\n".join(divergences))
        return False

    print(f"[compare] {name}: OK")
    return True


def _dump_knn_case(name: str, model, preds, generate: bool) -> bool:
    return _dump_case(name, model.subgraph, preds, generate)


def _dump_sup_case(name: str, model, preds, generate: bool) -> bool:
    return _dump_case(name, model.subgraph, preds, generate)


def _run_supervised(generate: bool) -> bool:
    ok = True
    for seed in (7, 42, 1234):
        X_train, Y_train, X_val, _ = _make_dataset(seed)
        model = SupervisedOPF()
        model.fit(X_train, Y_train)
        preds = model.predict(X_val)
        ok &= _dump_sup_case(f"supervised_seed_{seed}", model, {"preds": preds}, generate)

    # Single-class edge case
    X_train, Y_train, X_val, _ = _make_dataset(7, n_classes=1)
    model = SupervisedOPF()
    model.fit(X_train, Y_train)
    preds = model.predict(X_val)
    ok &= _dump_sup_case("supervised_single_class", model, {"preds": preds}, generate)
    return ok


def _run_semi(generate: bool) -> bool:
    ok = True
    for seed in (7, 42):
        X_train, Y_train, X_val, _ = _make_dataset(seed)
        opf = SemiSupervisedOPF()
        opf.fit(X_train, Y_train, X_val)
        preds = opf.predict(X_val)
        ok &= _dump_sup_case(f"semi_seed_{seed}", opf, {"preds": preds}, generate)

    # Edge case: exactly 1 labelled sample
    X_train, Y_train, X_val, _ = _make_dataset(42)
    opf = SemiSupervisedOPF()
    opf.fit(X_train[:1], Y_train[:1], np.vstack([X_train[1:], X_val]))
    preds = opf.predict(X_val)
    ok &= _dump_sup_case("semi_one_label", opf, {"preds": preds}, generate)
    return ok


def _run_pre_computed(generate: bool) -> bool:
    ok = True
    X_train, Y_train, X_val, _ = _make_dataset(7)

    matrix = np.zeros((X_train.shape[0] + X_val.shape[0],) * 2)
    from opfython.math.distance import DISTANCES

    fn = DISTANCES["log_squared_euclidean"]
    data = np.vstack([X_train, X_val])
    n_train = X_train.shape[0]
    for i in range(len(data)):
        for j in range(len(data)):
            matrix[i, j] = fn(data[i], data[j])

    distance_file = GOLDEN_DIR / "distances.txt"
    if generate:
        distance_file.parent.mkdir(parents=True, exist_ok=True)
        with open(distance_file, "w") as f:
            for row in matrix:
                f.write(" ".join(repr(float(value)) for value in row) + "\n")

    model = SupervisedOPF(pre_computed_distance=str(distance_file))
    model.fit(X_train, Y_train)
    preds = model.predict(X_val)
    ok &= _dump_sup_case("pre_computed_supervised", model, {"preds": preds}, generate)

    opf = SemiSupervisedOPF(pre_computed_distance=str(distance_file))
    opf.fit(X_train, Y_train, X_val)
    preds = opf.predict(X_val)
    ok &= _dump_sup_case("pre_computed_semi", opf, {"preds": preds}, generate)

    # Custom I_train / I_val: labelled rows use permuted matrix indexes
    i_train = np.arange(n_train)[::-1]
    i_val = np.arange(n_train, n_train + X_val.shape[0])[::-1]
    X_train_perm = X_train[i_train]
    X_val_perm = X_val[i_val - n_train]
    Y_train_perm = Y_train[i_train]

    model = SupervisedOPF(pre_computed_distance=str(distance_file))
    model.fit(X_train_perm, Y_train_perm, I_train=i_train)
    preds = model.predict(X_val_perm, I_val=i_val)
    ok &= _dump_sup_case("pre_computed_custom_idx", model, {"preds": preds}, generate)

    opf = SemiSupervisedOPF(pre_computed_distance=str(distance_file))
    opf.fit(X_train_perm, Y_train_perm, X_val_perm, I_train=i_train)
    preds = opf.predict(X_val_perm, I_val=i_val)
    ok &= _dump_sup_case("pre_computed_custom_idx_semi", opf, {"preds": preds}, generate)
    return ok


def _run_knn(generate: bool) -> bool:
    ok = True
    for seed in (7, 42):
        X_train, Y_train, X_val, Y_val = _make_dataset(seed, n_train=70, n_val=30)
        model = KNNSupervisedOPF(max_k=5)
        model.fit(X_train, Y_train, X_val, Y_val)
        preds = model.predict(X_val)
        ok &= _dump_knn_case(f"knn_seed_{seed}", model, {"preds": preds}, generate)
    return ok


def _run_unsupervised(generate: bool) -> bool:
    ok = True
    for seed in (7, 42):
        X_train, Y_train, X_val, _ = _make_dataset(seed, n_train=80, n_val=25)
        model = UnsupervisedOPF(min_k=1, max_k=3)
        model.fit(X_train, Y_train)
        model.propagate_labels()
        preds, clusters = model.predict(X_val)
        ok &= _dump_knn_case(f"unsupervised_seed_{seed}", model, {"preds": preds, "clusters": clusters}, generate)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Bit-exact equivalence harness for OPF models.")
    parser.add_argument("--generate", action="store_true", help="Write golden files from the current implementation.")
    parser.add_argument("--compare", action="store_true", help="Compare a fresh run against the golden files.")
    args = parser.parse_args()

    if args.generate == args.compare:
        parser.error("exactly one of --generate or --compare is required.")

    runners = (_run_supervised, _run_semi, _run_pre_computed, _run_knn, _run_unsupervised)
    if args.generate:
        for runner in runners:
            runner(generate=True)
        print("Golden files generated.")
        return 0

    ok = all(runner(generate=False) for runner in runners)
    if not ok:
        print("EQUIVALENCE FAILURE: divergence detected.")
        return 1

    print("All cases bit-exact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())