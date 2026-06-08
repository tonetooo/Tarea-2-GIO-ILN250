#!/usr/bin/env python3
"""
run_comparison.py — Comparación de los 4 métodos de descenso
=============================================================
Ejecuta GB, NRB, P-GB y P-NRB sobre los mismos 25 puntos de inicio y
genera un gráfico de barras agrupadas comparando:
  - Tasa de convergencia a MG (%)
  - Promedio de iteraciones (entre los que convergieron)
  - Tiempo de ejecución promedio (s)

Exporta a figuras/comparacion.pdf
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from peaks_analysis import peaks, gradient_peaks
from optimizers import (
    gradient_descent_backtracking,
    newton_regularized_backtracking,
    gradient_descent_backtracking_perturbed,
    newton_regularized_backtracking_perturbed,
)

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
# 3.  Ejecutar un método dado sobre los 25 puntos
# ─────────────────────────────────────────────────────────────


def run_method(optimizer_func, kwargs, method_name=""):
    """
    Ejecuta optimizer_func para cada punto de inicio.

    Retorna:
      mg_count  : int  — cuántos convergieron a MG
      mg_rate   : float — porcentaje MG
      avg_iter  : float — promedio de iteraciones (solo convergidos)
      avg_time  : float — promedio de tiempo (todos los runs)
      n_converged : int — cuántos convergieron (success == True)
    """
    mg_count = 0
    iter_list = []
    time_list = []
    converged_count = 0

    for x0 in STARTING_POINTS:
        result = optimizer_func(peaks, gradient_peaks, x0, **kwargs)
        x_final = result["x"]
        n_iter = result["n_iter"]
        elapsed = result["history"]["time"][-1]
        label, _ = classify_point(x_final)

        if label == "MG":
            mg_count += 1

        if result["success"]:
            iter_list.append(n_iter)
            converged_count += 1

        time_list.append(elapsed)

    mg_rate = 100.0 * mg_count / N_POINTS
    avg_iter = np.mean(iter_list) if iter_list else 0.0
    avg_time = np.mean(time_list)
    return mg_count, mg_rate, avg_iter, avg_time, converged_count


# ─────────────────────────────────────────────────────────────
# 4.  Parámetros de cada método
# ─────────────────────────────────────────────────────────────

METHODS_CONFIG = [
    {
        "name": "GB",
        "func": gradient_descent_backtracking,
        "kwargs": {"max_iter": 500, "eps": 1e-3, "t_init": 0.25,
                    "alpha": 5e-3, "beta": 0.5},
    },
    {
        "name": "NRB",
        "func": newton_regularized_backtracking,
        "kwargs": {"max_iter": 500, "eps": 1e-3, "t_init": 1.0,
                    "alpha": 5e-3, "beta": 0.5},
    },
    {
        "name": "P-GB",
        "func": gradient_descent_backtracking_perturbed,
        "kwargs": {"max_iter": 500, "eps": 1e-3, "t_init": 0.25,
                    "alpha": 5e-3, "beta": 0.5,
                    "iter_p": 10, "Np": 50, "Amp": 2.5},
    },
    {
        "name": "P-NRB",
        "func": newton_regularized_backtracking_perturbed,
        "kwargs": {"max_iter": 500, "eps": 1e-3, "t_init": 1.0,
                    "alpha": 5e-3, "beta": 0.5,
                    "iter_p": 10, "Np": 50, "Amp": 2.5},
    },
]

# Paleta de colores por método
COLORS = ["#1A2A44", "#2C4A72", "#4A7FB5", "#89B2D6"]
METHOD_NAMES = [m["name"] for m in METHODS_CONFIG]


# ─────────────────────────────────────────────────────────────
# 5.  main
# ─────────────────────────────────────────────────────────────


def main():
    np.random.seed(42)

    print("=" * 68)
    print("  Comparacion de Metodos de Descenso")
    print("=" * 68)
    print()
    print(f"  {25} puntos de inicio (x1, x2 en {{{', '.join(str(v) for v in GRID_VALUES)}}})")
    print()

    # ── Recolectar métricas ──────────────────────────────────
    metrics = {}  # method_name -> {mg_rate, avg_iter, avg_time}
    summary_rows = []

    for conf in METHODS_CONFIG:
        name = conf["name"]
        print(f"  Ejecutando {name} ...", end=" ", flush=True)

        mg_count, mg_rate, avg_iter, avg_time, n_conv = run_method(
            conf["func"], conf["kwargs"], method_name=name,
        )
        metrics[name] = {
            "mg_rate": mg_rate,
            "avg_iter": avg_iter,
            "avg_time": avg_time,
            "mg_count": mg_count,
            "n_conv": n_conv,
        }
        summary_rows.append((name, mg_count, avg_iter, avg_time))
        print(f"[OK]  MG={mg_count}/{N_POINTS}  iter_prom={avg_iter:.1f}  t_prom={avg_time:.4f}s")

    # ── Tabla resumen en consola ─────────────────────────────
    print()
    print("  " + "-" * 62)
    print(f"  {'Metodo':>8}   {'MG count':>9}   {'Avg Iter':>9}   {'Avg Time (s)':>12}")
    print("  " + "-" * 62)
    for row in summary_rows:
        print(f"  {row[0]:>8}   {row[1]:3d}/{N_POINTS:2d}       {row[2]:7.1f}      {row[3]:.4f}")
    print("  " + "-" * 62)
    print()

    # ── Gráfico ──────────────────────────────────────────────
    _plot_comparison(metrics)

    print("  [OK] run_comparison completado.\n")


# ─────────────────────────────────────────────────────────────
# 6.  Gráfico de comparación
# ─────────────────────────────────────────────────────────────


def _plot_comparison(metrics):
    """
    Genera 3 subplots (1 fila, 3 columnas):
      - Tasa MG (%)
      - Promedio de iteraciones
      - Tiempo promedio (s)
    Cada subplot tiene 4 barras (una por método).
    """
    method_names = METHOD_NAMES
    colors = COLORS

    mg_rates = [metrics[m]["mg_rate"] for m in method_names]
    avg_iters = [metrics[m]["avg_iter"] for m in method_names]
    avg_times = [metrics[m]["avg_time"] for m in method_names]

    labels = [
        "Tasa MG (%)",
        "Iteraciones promedio",
        "Tiempo promedio (s)",
    ]
    data_series = [mg_rates, avg_iters, avg_times]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    fig.patch.set_facecolor("white")

    x_pos = np.arange(len(method_names))  # [0, 1, 2, 3]
    bar_width = 0.6

    for ax, values, ylabel in zip(axes, data_series, labels):
        ax.set_facecolor("white")
        bars = ax.bar(
            x_pos, values, bar_width,
            color=colors, edgecolor="none", zorder=3,
        )

        # Etiqueta del valor sobre cada barra
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(values) * 0.02,
                f"{val:.1f}" if ylabel != "Tasa MG (%)" else f"{val:.1f}",
                ha="center", va="bottom",
                fontsize=8, color="#1A2A44", fontweight="bold",
            )

        # Etiquetas del eje x
        ax.set_xticks(x_pos)
        ax.set_xticklabels(method_names, fontsize=9, color="#1A2A44")

        # Título de cada subplot
        ax.set_title(ylabel, fontsize=10, color="#1A2A44", pad=8)

        # Grid horizontal suave
        ax.yaxis.grid(True, color="#888888", linewidth=0.3, alpha=0.6)
        ax.set_axisbelow(True)

        # Ejes minimalistas
        for spine in ax.spines.values():
            spine.set_color("#CCCCCC")
            spine.set_linewidth(0.5)
        ax.tick_params(colors="#555555", labelsize=8)

    # Título global
    fig.suptitle(
        "Comparacion de Metodos de Descenso",
        fontsize=13, fontweight="bold", color="#1A2A44",
        y=1.02,
    )

    fig.tight_layout(pad=2.0)

    # Exportar
    output_dir = Path("figuras")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "comparacion.pdf"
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
