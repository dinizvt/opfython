# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Compare the scaling of origin/main (pre-optimization) against HEAD.

Measures fit/predict at increasing sizes for both revisions (origin/main in a
temporary worktree via PYTHONPATH, HEAD in the working tree), fits
t(n) = a * n^2 + b for each, and plots the measured points and projections up
to 500k samples, plus the memory footprint before (n^2 weight matrix) and
after (measured peak RSS) against the machine's RAM.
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
WORKTREE = Path("/tmp/opencode/opf-origin")

SIZES_BEFORE = [1_000, 2_000, 4_000, 8_000, 12_000]
SIZES_AFTER = [1_000, 2_000, 4_000, 8_000, 12_000, 16_000, 20_000, 24_000]
N_LABELED_FRACTION = 0.1
RAM_BYTES = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
BYTES_PER_WEIGHT = 8

RUNNER = f"""
import runpy, resource, sys
sys.argv = ["bench", "--n-samples", sys.argv[1]]
runpy.run_path({str(BENCH)!r}, run_name="__main__")
print(f"PEAK_RSS_MB: {{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}}")
"""


def measure(root: Path, n: int) -> tuple[float, float, float]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    out = subprocess.run(
        [os.path.join(REPO, ".venv", "bin", "python"), "-c", RUNNER, str(n)],
        capture_output=True,
        text=True,
        cwd=root,
        env=env,
        timeout=3600,
    ).stdout
    fit = predict = 0.0
    rss = 0.0
    for line in out.splitlines():
        if line.startswith("fit()"):
            fit = float(line.split(":")[1].strip().rstrip("seconds").strip())
        elif line.startswith("predict()"):
            predict = float(line.split(":")[1].strip().rstrip("seconds").strip())
        elif line.startswith("PEAK_RSS_MB:"):
            rss = float(line.split(":")[1])
    return fit, predict, rss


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
    parser = argparse.ArgumentParser(description="SemiSupervisedOPF scaling: origin/main vs HEAD.")
    parser.add_argument("--max-samples", type=int, default=500_000)
    parser.add_argument("--output", type=str, default=str(REPO / "docs" / "scaling_projection_compare.png"))
    parser.add_argument("--skip-before", action="store_true", help="Reuse hard-coded origin/main measurements.")
    args = parser.parse_args()

    n_max = args.max_samples
    grid = list(range(1_000, n_max + 1, 1_000))
    ram_gb = RAM_BYTES / 2**30

    if args.skip_before:
        before = {
            1_000: (0.36, 0.42, 61.0),
            2_000: (2.97, 3.00, 84.0),
            4_000: (10.5, 12.3, 156.0),
            8_000: (40.5, 48.9, 386.0),
            12_000: (90.2, 110.5, 861.0),
        }
    else:
        if not WORKTREE.exists():
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(WORKTREE), "origin/main"],
                cwd=REPO,
                check=True,
            )
        before = {}
        for n in SIZES_BEFORE:
            before[n] = measure(WORKTREE, n)
            print(f"[before] n={n}: fit={before[n][0]:.2f}s predict={before[n][1]:.2f}s rss={before[n][2]:.0f}MB")

    after = {}
    for n in SIZES_AFTER:
        after[n] = measure(REPO, n)
        print(f"[after] n={n}: fit={after[n][0]:.2f}s predict={after[n][1]:.2f}s rss={after[n][2]:.0f}MB")

    sizes_b = sorted(before)
    sizes_a = sorted(after)
    a_fit_b, b_fit_b = fit_quadratic([(n, before[n][0]) for n in sizes_b])
    a_pred_b, b_pred_b = fit_quadratic([(n, before[n][1]) for n in sizes_b])
    a_fit_a, b_fit_a = fit_quadratic([(n, after[n][0]) for n in sizes_a])
    a_pred_a, b_pred_a = fit_quadratic([(n, after[n][1]) for n in sizes_a])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(grid, [a_fit_b * n * n + b_fit_b for n in grid], color="tab:red", ls="--",
            label="fit antes (projetado, $a n^2 + b$)")
    ax.plot(grid, [a_pred_b * n * n + b_pred_b for n in grid], color="tab:red", ls=":",
            label="predict antes (projetado)")
    ax.plot(grid, [a_fit_a * n * n + b_fit_a for n in grid], color="tab:blue",
            label="fit depois (projetado, $a n^2 + b$)")
    ax.plot(grid, [a_pred_a * n * n + b_pred_a for n in grid], color="tab:orange",
            label="predict depois (projetado)")
    ax.plot(sizes_b, [before[n][0] for n in sizes_b], "o", color="tab:red", label="fit antes (medido)")
    ax.plot(sizes_b, [before[n][1] for n in sizes_b], "x", color="tab:red", label="predict antes (medido)")
    ax.plot(sizes_a, [after[n][0] for n in sizes_a], "o", color="tab:blue", label="fit depois (medido)")
    ax.plot(sizes_a, [after[n][1] for n in sizes_a], "s", color="tab:orange", label="predict depois (medido)")

    f_b = a_fit_b * n_max**2 + b_fit_b
    p_b = a_pred_b * n_max**2 + b_pred_b
    f_a = a_fit_a * n_max**2 + b_fit_a
    p_a = a_pred_a * n_max**2 + b_pred_a
    ax.scatter([n_max], [f_b / 3600], marker="*", s=140, color="tab:red", zorder=5)
    ax.scatter([n_max], [p_b / 3600], marker="*", s=140, color="tab:red", zorder=5)
    ax.scatter([n_max], [f_a / 3600], marker="*", s=140, color="tab:blue", zorder=5)
    ax.scatter([n_max], [p_a / 3600], marker="*", s=140, color="tab:orange", zorder=5)
    ax.annotate(
        f"@500k antes: fit {f_b / 3600:.0f} h | predict {p_b / 60:.0f} min\n"
        f"@500k depois: fit {f_a / 60:.0f} min | predict {p_a / 60:.0f} min\n"
        f"speedup fit: {f_b / f_a:.0f}x | predict: {p_b / p_a:.0f}x",
        xy=(n_max, f_a / 3600),
        xytext=(0.02, 0.55),
        textcoords="axes fraction",
        fontsize=9,
        bbox={"boxstyle": "round", "fc": "lightyellow"},
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("amostras (n)")
    ax.set_ylabel("tempo")
    ax.set_title("SemiSupervisedOPF: tempo (origin/main 2.0.2 vs HEAD)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")

    ax = axes[1]
    ax.plot(grid, [BYTES_PER_WEIGHT * n * n / 2**30 for n in grid], color="tab:red", ls="--",
            label="pico intermediário (ciclo 8): matriz de pesos W (8·n² B)")
    ax.plot(sizes_a, [after[n][2] / 1024 for n in sizes_a], "s", color="tab:blue",
            label="depois (ciclo 9): peak RSS medido (fit)")
    ax.axhline(ram_gb, color="black", ls="--", lw=1, label=f"RAM da máquina ({ram_gb:.0f} GB)")
    feasible_n = int((RAM_BYTES / BYTES_PER_WEIGHT) ** 0.5)
    ax.annotate(
        f"ciclo 8 — teto local: ~{feasible_n:,} amostras (@500k: {BYTES_PER_WEIGHT * n_max**2 / 2**40:.0f} TB)\n"
        f"ciclo 9 — memória O(n), sem matriz n²",
        xy=(feasible_n, ram_gb * 0.5),
        xytext=(feasible_n * 3, ram_gb * 0.35),
        fontsize=9,
        bbox={"boxstyle": "round", "fc": "honeydew"},
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("amostras (n)")
    ax.set_ylabel("memória (GB)")
    ax.set_title("memória: matriz n² (ciclo 8) vs RSS O(n) (ciclo 9)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"chart saved: {args.output}")
    print(f"[before] fit     t(n) = {a_fit_b:.3e}·n² + {b_fit_b:.3f}   -> 500k: {f_b/3600:.1f} h")
    print(f"[before] predict t(n) = {a_pred_b:.3e}·n² + {b_pred_b:.3f}   -> 500k: {p_b/60:.0f} min")
    print(f"[after]  fit     t(n) = {a_fit_a:.3e}·n² + {b_fit_a:.3f}   -> 500k: {f_a/60:.1f} min")
    print(f"[after]  predict t(n) = {a_pred_a:.3e}·n² + {b_pred_a:.3f}   -> 500k: {p_a/60:.0f} min")


if __name__ == "__main__":
    main()
