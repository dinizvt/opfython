# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Benchmark the semi-supervised OPF over a synthetic dataset generated with scikit-learn."""

import argparse
import time

from sklearn.datasets import make_classification

from opfython.models import SemiSupervisedOPF


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Semi-supervised OPF benchmark over a synthetic dataset.")
    parser.add_argument("--n-samples", type=int, default=5_000, help="Total number of samples in the graph.")
    parser.add_argument("--n-features", type=int, default=20, help="Number of features per sample.")
    parser.add_argument("--n-informative", type=int, default=15, help="Number of informative features.")
    parser.add_argument("--n-classes", type=int, default=3, help="Number of classes.")
    parser.add_argument("--n-labeled", type=int, default=None, help="Number of labelled samples (default: 10%% of n-samples).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    n_labeled = args.n_labeled if args.n_labeled is not None else args.n_samples // 10
    if not 0 < n_labeled < args.n_samples:
        raise SystemExit(f"`--n-labeled` should be in (0, {args.n_samples}), but got {n_labeled}.")

    print(f"Generating dataset: {args.n_samples} samples | {args.n_features} features | {args.n_classes} classes | seed={args.seed}")
    X, Y = make_classification(
        n_samples=args.n_samples,
        n_features=args.n_features,
        n_informative=args.n_informative,
        n_redundant=args.n_features - args.n_informative - 2 if args.n_features - args.n_informative >= 2 else 0,
        n_classes=args.n_classes,
        n_clusters_per_class=1,
        flip_y=0.02,
        random_state=args.seed,
    )

    X_train, Y_train = X[:n_labeled], Y[:n_labeled]
    X_unlabeled = X[n_labeled:]

    print(f"Graph composition: {n_labeled} labelled + {X_unlabeled.shape[0]} unlabelled nodes")

    opf = SemiSupervisedOPF(distance="log_squared_euclidean", pre_computed_distance=None)

    start = time.time()
    opf.fit(X_train, Y_train, X_unlabeled)
    fit_time = time.time() - start
    print(f"fit() wall-clock: {fit_time:.2f} seconds")

    start = time.time()
    opf.predict(X_unlabeled)
    predict_time = time.time() - start
    print(f"predict() wall-clock: {predict_time:.2f} seconds")
    print(f"total (fit+predict) wall-clock: {fit_time + predict_time:.2f} seconds")


if __name__ == "__main__":
    main()
