#!/usr/bin/env python3
"""
run_gb.py — Ejecución del Gradiente con Backtracking (Pregunta 1.b)
====================================================================
Itera los 25 puntos de inicio de la Tabla 1, clasifica el punto de
convergencia y exporta la trayectoria con más iteraciones que convergió
a MG o ML.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from pathlib import Path

from peaks_analysis import peaks, gradient_peaks
from optimizers import gradient_descent_backtracking

# ─────────────────────────────────────────────────────────────
# 1.  Puntos de inicio (Tabla 1)
# ─────────────────────────────────────────────────────────────
GRID_VALUES = [-2, -1, 0, 1, 2]
STARTING_POINTS = [[x1, x2] for x1 in GRID_VALUES for x2 in GRID_VALUES]

# ─────────────────────────────────────────────────────────────
# 2.  Clasificación del punto de convergencia
# ─────────────────────────────────────────────────────────────


def hessian_fd(x, h=1e-5):
    """
    Hessiana por diferencias finitas centradas en el punto x = (x1, x2).
    Retorna matriz (2, 2).
    """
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
    """
    Clasifica un punto de convergencia según la Hessiana.

    Retorna una tupla (etiqueta, descripción):
      MG  → Mínimo Global
      ML  → Mínimo Local
      PS  → Punto Silla
      P   → Región Plana / otro
    """
    g = gradient_peaks(x[0], x[1])
    g_norm = np.linalg.norm(g)

    # Si el gradiente no es pequeño, es región plana (no es crítico)
    if g_norm > 1e-2:
        return ("P", "Región Plana")

    H = hessian_fd(x)
    eigenvalues = np.linalg.eigvalsh(H)  # simétrica → eigh ordenado

    det = eigenvalues[0] * eigenvalues[1]
    trace = eigenvalues[0] + eigenvalues[1]

    if det <= 1e-10:
        # Hessiana singular o indefinida → punto silla
        return ("PS", "Punto Silla")

    if trace > 0:
        # Mínimo (ambos eigenvalues > 0)
        # Verificar si es el global conocido ~ (0.228, -1.626)
        x_global_min = np.array([0.228, -1.626])
        dist = np.linalg.norm(x - x_global_min)
        if dist < 0.3:
            return ("MG", "Mínimo Global")
        else:
            return ("ML", "Mínimo Local")
    else:
        # Máximo local (ambos eigenvalues < 0)
        # El enunciado pide MG/ML/PS/P; este caso es poco común
        # pero lo reportamos como PS (no es un mínimo)
        return ("PS", "Punto Silla (máximo)")


# ─────────────────────────────────────────────────────────────
# 3.  Ejecución para los 25 puntos
# ─────────────────────────────────────────────────────────────


def main():
    print("=" * 62)
    print("  Pregunta 1.b — Gradiente con Búsqueda por Backtracking (GB)")
    print("=" * 62)
    print(f"\n  max_iter = 500    ε = 1e-3    t_init = 0.25")
    print(f"  α = 5e-3          β = 0.5\n")
    print("  Resultados por punto de inicio:")
    print("  " + "-" * 58)
    print(
        f"  {'x0':^12} {'iter':>5} {'f(x*)':>12} {'‖∇f‖':>10} "
        f"{'t(s)':>8} {'Tipo':>4}"
    )
    print("  " + "-" * 58)

    results = []

    for x0 in STARTING_POINTS:
        result = gradient_descent_backtracking(
            peaks, gradient_peaks, x0,
            verbose=False,
        )

        x_final = result["x"]
        f_final = result["f"]
        n_iter = result["n_iter"]
        grad_norm = result["grad_norm"]
        elapsed = result["history"]["time"][-1]

        label, desc = classify_point(x_final)

        results.append({
            "x0": np.array(x0),
            "x_final": x_final,
            "f_final": f_final,
            "n_iter": n_iter,
            "grad_norm": grad_norm,
            "elapsed": elapsed,
            "label": label,
            "desc": desc,
            "history": result["history"],
            "success": result["success"],
        })

        print(
            f"  [{x0[0]:2d},{x0[1]:2d}]  "
            f"{n_iter:5d}  "
            f"{f_final:10.4f}  "
            f"{grad_norm:8.2e}  "
            f"{elapsed:6.3f}  "
            f"{label:>4s}"
        )

    print("  " + "-" * 58)

    # ── Resumen de convergencia ───────────────────────────────
    print("\n  Resumen de convergencia:")
    for label in ["MG", "ML", "PS", "P"]:
        count = sum(1 for r in results if r["label"] == label)
        print(f"    {label}: {count} / 25")

    # ── Seleccionar trayectoria más larga a MG o ML ──────────
    mg_ml_results = [
        r for r in results if r["label"] in ("MG", "ML")
    ]

    if mg_ml_results:
        best = max(mg_ml_results, key=lambda r: r["n_iter"])
        print(
            f"\n  Trayectoria seleccionada para gráfico: "
            f"x0 = {best['x0']} "
            f"→ {best['label']} ({best['n_iter']} iteraciones)"
        )
        _plot_trajectory(best)
    else:
        print("\n  No se encontraron convergencias a MG o ML para graficar.")

    print("\n  [✓] run_gb completado.\n")


# ─────────────────────────────────────────────────────────────
# 4.  Gráfico de trayectoria
# ─────────────────────────────────────────────────────────────


def _plot_trajectory(result):
    """Exporta curvas de nivel + trayectoria a PDF."""
    # Malla para las curvas de nivel
    n = 300
    x1 = np.linspace(-4.0, 4.0, n)
    x2 = np.linspace(-4.0, 4.0, n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = peaks(X1, X2)

    # Extraer trayectoria
    hist = result["history"]
    traj_x1 = np.array([pt[0] for pt in hist["x"]])
    traj_x2 = np.array([pt[1] for pt in hist["x"]])

    x0 = result["x0"]

    # ── figura ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    levels = np.linspace(Z.min(), Z.max(), 30)

    ax.contourf(
        X1, X2, Z, levels=levels, cmap=cm.Greys, alpha=0.35
    )
    ct = ax.contour(
        X1, X2, Z, levels=levels,
        colors="#888888", linewidths=0.3, alpha=0.5,
    )
    ax.clabel(ct, inline=True, fontsize=6, fmt="%.1f", colors="#555555")

    # Trayectoria (línea + puntos intermedios)
    ax.plot(
        traj_x1, traj_x2, "-",
        color="#1A2A44", linewidth=1.2, alpha=0.8, zorder=4,
        label="Trayectoria GB",
    )
    # Puntos intermedios (cada N iteraciones para no saturar)
    skip = max(1, len(traj_x1) // 40)
    ax.scatter(
        traj_x1[::skip], traj_x2[::skip],
        color="#1A2A44", s=8, alpha=0.5, zorder=4,
    )

    # Punto de inicio (verde)
    ax.scatter(
        x0[0], x0[1],
        c="#2E7D32", s=80, marker="s", edgecolors="white",
        linewidths=0.8, zorder=5, label="Inicio",
    )

    # Punto final (rojo)
    xf = result["x_final"]
    ax.scatter(
        xf[0], xf[1],
        c="#D32F2F", s=90, marker="*", edgecolors="white",
        linewidths=0.8, zorder=5, label=result["label"],
    )

    # Personalización
    ax.set_xlabel(r"$x_1$", fontsize=11, color="#1A2A44")
    ax.set_ylabel(r"$x_2$", fontsize=11, color="#1A2A44")
    ax.set_title(
        f"Trayectoria GB — {result['label']} "
        f"({result['n_iter']} iteraciones)",
        fontsize=13, color="#1A2A44", pad=10,
    )
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_aspect("equal")

    # Marco minimalista
    for spine in ax.spines.values():
        spine.set_color("#CCCCCC")
        spine.set_linewidth(0.5)

    ax.tick_params(colors="#555555", labelsize=9)
    ax.legend(
        loc="upper right", fontsize=8,
        framealpha=0.9, edgecolor="#CCCCCC",
    )

    fig.tight_layout(pad=1.5)

    output_path = Path("figuras/trayectoria_gb.pdf")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        str(output_path),
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white",
        edgecolor="none",
    )
    plt.close(fig)
    print(f"  [✓] Trayectoria exportada → {output_path.resolve()}")


if __name__ == "__main__":
    main()
