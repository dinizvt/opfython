# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Scaling projection for the optimized SemiSupervisedOPF up to 500k samples.

Measures fit/predict at increasing sizes, fits t(n) = a * n^2 + b, and plots
the measured points, the fitted curve extrapolated to 500k samples, and the
memory footprint of the pairwise weight matrix against the machine's RAM.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "scripts" / "semi_supervised_benchmark.py"

MEASURED_SIZES = [1_000, 2_000, 4_000, 8_000, 12_000, 16_000, 20_000, 24_000]
N_LABELED_FRACTION = 0.1
RAM_BYTES = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
BYTES_PER_WEIGHT = 8


def measure(n: int) -> tuple[float, float]:
    out = subprocess.run(
        [os.path.join(REPO, ".venv", "bin", "python"), str(BENCH), "--n-samples", str(n)],
        capture_output=True,
        text=True,
        timeout=3600,
    ).stdout
    fit = predict = 0.0
    for line in out.splitlines():
        if line.startswith("fit()"):
            fit = float(line.split(":")[1].strip().rstrip("seconds").strip())
        elif line.startswith("predict()"):
            predict = float(line.split(":")[1].strip().rstrip("seconds").strip())
    return fit, predict


def fit_quadratic(points: list[tuple[int, float]]) -> tuple[float, float]:
    """Least squares on t = a * n^2 + b using the larger half of the sizes."""
    big = [p for p in points if p[0] >= 8_000]
    n = len(big)
    sx = sum(v * v for v, _ in big)
    sy = sum(t for _, t in big)
    sxx = sum(v * v * v * v for v, _ in big)
    sxz = sum(v * v * t for v, t in big)
    det = n * sxx - (sum(v * v for v, _ in big)) ** 2
    a = (n * sxz - sum(v * v for v, _ in big) * sy) / det
    b = (sxx * sy - sum(v * v for v, _ in big) * sxz) / det
    return a, b


def main() -> None:
    parser = argparse.ArgumentParser(description="SemiSupervisedOPF scaling projection up to 500k samples.")
    parser.add_argument("--max-samples", type=int, default=500_000)
    parser.add_argument("--output", type=str, default=str(REPO / "docs" / "scaling_projection.png"))
    parser.add_argument("--skip-measure", action="store_true", help="Reuse the hard-coded reference measurements.")
    args = parser.parse_args()

    reference = {
        1_000: (0.85, 0.02),
        2_000: (1.08, 0.03),
        4_000: (1.08, 0.15),
        8_000: (1.82, 0.51),
        12_000: (3.10, 0.76),
        16_000: (4.89, 1.39),
        20_000: (7.90, 2.04),
        24_000: (13.73, 2.72),
    }

    if not args.skip_measure:
        for n in MEASURED_SIZES:
            reference[n] = measure(n)
            print(f"n={n}: fit={reference[n][0]:.2f}s predict={reference[n][1]:.2f}s")

    sizes = sorted(reference)
    fit_s = [reference[n][0] for n in sizes]
    pred_s = [reference[n][1] for n in sizes]

    a_fit, b_fit = fit_quadratic(list(zip(sizes, fit_s)))
    a_pred, b_pred = fit_quadratic(list(zip(sizes, pred_s)))

    n_max = args.max_samples
    grid = list(range(1_000, n_max + 1, 1_000))
    fit_proj = [max(a_fit * n * n + b_fit, 0) / 3600 for n in grid]
    pred_proj = [max(a_pred * n * n + b_pred, 0) / 3600 for n in grid]

    mem_w = [BYTES_PER_WEIGHT * n * n / 2**30 for n in grid]
    ram_gb = RAM_BYTES / 2**30

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(grid, [max(a_fit * n * n + b_fit, 1e-3) for n in grid], label="fit (projetado, $a n^2 + b$)", color="tab:blue")
    ax.plot(grid, [max(a_pred * n * n + b_pred, 1e-3) for n in grid], label="predict (projetado, $a n^2 + b$)", color="tab:orange")
    ax.plot(sizes, fit_s, "o", color="tab:blue", label="fit (medido)")
    ax.plot(sizes, pred_s, "s", color="tab:orange", label="predict (medido)")
    ax.axvline(int((RAM_BYTES / BYTES_PER_WEIGHT) ** 0.5), color="red", ls="--", lw=1,
               label=f"limite de RAM ({ram_gb:.0f} GB): ~{int((RAM_BYTES / BYTES_PER_WEIGHT) ** 0.5):,} amostras")
    n_fit_500k = a_fit * args.max_samples**2 + b_fit
    n_pred_500k = a_pred * args.max_samples**2 + b_pred
    ax.scatter([args.max_samples], [n_fit_500k / 3600], marker="*", s=140, color="tab:blue", zorder=5)
    ax.scatter([args.max_samples], [n_pred_500k / 3600], marker="*", s=140, color="tab:orange", zorder=5)
    ax.annotate(
        f"fit @500k: {n_fit_500k / 3600:.1f} h\npredict @500k: {n_pred_500k / 60:.0f} min\n(memória inviável: {BYTES_PER_WEIGHT * args.max_samples**2 / 2**40:.0f} TB)",
        xy=(args.max_samples, n_fit_500k / 3600),
        xytext=(0.42, 0.55),
        textcoords="axes fraction",
        fontsize=9,
        bbox={"boxstyle": "round", "fc": "lightyellow"},
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("amostras (n)")
    ax.set_ylabel("tempo (h)")
    ax.set_title("SemiSupervisedOPF (pós-otimização): tempo")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(grid, mem_w, label="matriz de pesos W (8·n² B)", color="tab:purple")
    ax.axhline(ram_gb, color="red", ls="--", label=f"RAM da máquina ({ram_gb:.0f} GB)")
    feasible_n = int((RAM_BYTES / BYTES_PER_WEIGHT) ** 0.5)
    ax.axvline(feasible_n, color="red", ls=":", lw=1)
    ax.annotate(
        f"teto local: ~{feasible_n:,} amostras\n@500k: {BYTES_PER_WEIGHT * args.max_samples**2 / 2**40:.0f} TB",
        xy=(feasible_n, ram_gb * 0.5),
        xytext=(feasible_n * 3, ram_gb * 0.35),
        fontsize=9,
        bbox={"boxstyle": "round", "fc": "mistyrose"},
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("amostras (n)")
    ax.set_ylabel("memória (GB)")
    ax.set_title("memória: matriz de pesos n²")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"chart saved: {args.output}")
    print(f"fit     t(n) = {a_fit:.3e}·n² + {b_fit:.3f}   -> 500k: {n_fit_500k/3600:.1f} h")
    print(f"predict t(n) = {a_pred:.3e}·n² + {b_pred:.3f}   -> 500k: {n_pred_500k/60:.0f} min")
    print(f"memory W @500k: {BYTES_PER_WEIGHT * args.max_samples**2 / 2**40:.0f} TB (RAM: {ram_gb:.0f} GB)")


if __name__ == "__main__":
    main()