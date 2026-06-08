#!/usr/bin/env python3
"""
run_sensitivity.py — Sensibilidad de P-GB frente a amplitud de perturbación
=============================================================================
Evalúa P-GB variando Amp ∈ {0.5, 1.0, 2.5, 5.0, 10.0} y grafica el impacto
en la cantidad de convergencias a MG.

Exporta a figuras/sensibilidad.pdf
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from peaks_analysis import peaks, gradient_peaks
from optimizers import gradient_descent_backtracking_perturbed

# ─────────────────────────────────────────────────────────────
# 1.  Puntos de inicio
# ─────────────────────────────────────────────────────────────
GRID_VALUES = [-2, -1, 0, 1, 2]
STARTING_POINTS = [[x1, x2] for x1 in GRID_VALUES for x2 in GRID_VALUES]
N_POINTS = len(STARTING_POINTS)  # 25


# ─────────────────────────────────────────────────────────────
# 2.  Clasificación del punto de convergencia
# ─────────────────────────────────────────────────────────────


def hessian_fd_classify(x, h=1e-5):
    """Hessiana por diferencias finitas centradas."""
    x1, x2 = x
    f_pp = peaks(x1 + h, x2 + h)
    f_pm = peaks(x1 + h, x2 - h)
    f_mp = peaks(x1 - h, x2 + h)
    f_mm = peaks(x1 - h, x2 - h)
    f_p0 = peaks(x1 + h, x2)
    f_m0 = peaks(x1 - h, x2)
    f_0p = peaks(x1, x2 + h)
    f_0m = peaks(x1, x2 - h)
    f_00 = peaks(x1, x2)

    H = np.array([
        [(f_p0 - 2 * f_00 + f_m0) / h**2,
         (f_pp - f_pm - f_mp + f_mm) / (4 * h**2)],
        [(f_pp - f_pm - f_mp + f_mm) / (4 * h**2),
         (f_0p - 2 * f_00 + f_0m) / h**2],
    ])
    return H


def classify_point(x):
    """MG / ML / PS / P según Hessiana."""
    g = gradient_peaks(x[0], x[1])
    g_norm = np.linalg.norm(g)

    if g_norm > 1e-2:
        return ("P", "Region Plana")

    H = hessian_fd_classify(x)
    eigvals = np.linalg.eigvalsh(H)
    det = eigvals[0] * eigvals[1]

    if det <= 1e-10:
        return ("PS", "Punto Silla")

    if np.trace(H) > 0:
        x_global_min = np.array([0.228, -1.626])
        if np.linalg.norm(x - x_global_min) < 0.3:
            return ("MG", "Minimo Global")
        else:
            return ("ML", "Minimo Local")
    else:
        return ("PS", "Punto Silla (maximo)")


# ─────────────────────────────────────────────────────────────
# 3.  main
# ─────────────────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("  Sensibilidad de P-GB frente a la amplitud de perturbacion")
    print("=" * 60)
    print(f"\n  Parametros fijos: max_iter=500, eps=1e-3, t_init=0.25,")
    print(f"  alpha=5e-3, beta=0.5, iter_p=10, Np=50")
    print()

    AMP_VALUES = [0.5, 1.0, 2.5, 5.0, 10.0]
    results = []

    print(f"  {'Amp':>6}   {'MG count':>9}   {'Avg Iter':>9}")
    print("  " + "-" * 32)

    for amp in AMP_VALUES:
        # Reiniciar semilla para cada Amp (comparación justa)
        np.random.seed(42)

        mg_count = 0
        iter_list = []

        for x0 in STARTING_POINTS:
            result = gradient_descent_backtracking_perturbed(
                peaks, gradient_peaks, x0,
                max_iter=500, eps=1e-3, t_init=0.25,
                alpha=5e-3, beta=0.5,
                iter_p=10, Np=50, Amp=amp,
                verbose=False,
            )

            x_final = result["x"]
            n_iter = result["n_iter"]
            label, _ = classify_point(x_final)

            if label == "MG":
                mg_count += 1

            if result["success"]:
                iter_list.append(n_iter)

        avg_iter = np.mean(iter_list) if iter_list else 0.0
        results.append((amp, mg_count, avg_iter))

        print(f"  {amp:6.1f}   {mg_count:3d}/{N_POINTS:2d}        {avg_iter:7.1f}")

    print("  " + "-" * 32)
    print()

    # ── Gráfico ──────────────────────────────────────────────
    _plot_sensitivity(results)

    print("  [OK] run_sensitivity completado.\n")


# ─────────────────────────────────────────────────────────────
# 4.  Gráfico de sensibilidad
# ─────────────────────────────────────────────────────────────


def _plot_sensitivity(results):
    """
    Line plot: Amp en x-axis, MG count en y-axis.
    Navy line, circle markers, clean background.
    """
    amps = np.array([r[0] for r in results])
    mg_counts = np.array([r[1] for r in results])

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(
        amps, mg_counts,
        color="#1A2A44", linewidth=2, marker="o",
        markersize=8, markerfacecolor="#1A2A44",
        markeredgecolor="white", markeredgewidth=0.8,
        zorder=4,
    )

    # Etiqueta del valor sobre cada punto
    for amp, mg in zip(amps, mg_counts):
        ax.text(
            amp, mg + 0.5,
            str(mg),
            ha="center", va="bottom",
            fontsize=9, color="#1A2A44", fontweight="bold",
        )

    ax.set_xlabel("Amplitud de perturbacion (Amp)", fontsize=11, color="#1A2A44")
    ax.set_ylabel("Convergencias a Minimo Global (MG)", fontsize=11, color="#1A2A44")
    ax.set_title(
        "Sensibilidad de P-GB frente a la amplitud de perturbacion",
        fontsize=12, fontweight="bold", color="#1A2A44", pad=10,
    )

    # Ejes minimalistas
    for spine in ax.spines.values():
        spine.set_color("#CCCCCC")
        spine.set_linewidth(0.5)
    ax.tick_params(colors="#555555", labelsize=9)

    # Grid horizontal suave
    ax.yaxis.grid(True, color="#888888", linewidth=0.3, alpha=0.6)
    ax.set_axisbelow(True)

    # Ticks explícitos en x
    ax.set_xticks(amps)

    # Límite y inferior un poco más abajo para dar espacio
    ax.set_ylim(min(mg_counts) - 1, max(mg_counts) + 3)
    ax.set_xlim(min(amps) - 0.3, max(amps) + 0.3)

    fig.tight_layout(pad=1.5)

    # Exportar
    output_dir = Path("figuras")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "sensibilidad.pdf"
    fig.savefig(
        str(output_path),
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white",
        edgecolor="none",
    )
    plt.close(fig)
    print(f"  [OK] Grafico exportado a {output_path.resolve()}")


if __name__ == "__main__":
    main()
