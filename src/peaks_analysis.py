#!/usr/bin/env python3
"""
peaks_analysis.py — Pregunta 1.a
==================================
Implementación de la función peaks (Ecuación 1) y su visualización
para el dominio [-4, 4] × [-4, 4].

La función peaks se define como:

    f(x₁, x₂) = 3(x₁ - 1)² · exp(-(x₂+1)² - x₁²)
              - (1/3) · exp(-(x₁+1)² - x₂²)
              + (10x₁³ - 2x₁ + 10x₂⁵) · exp(-x₁² - x₂²)

Referencia: Tarea 2 ILN250 1s26, Pregunta 1.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from pathlib import Path
import sys

# ─────────────────────────────────────────────────────────────
# 1.  Función peaks y su gradiente analítico
# ─────────────────────────────────────────────────────────────


def peaks(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """
    Evalúa la función peaks (Ecuación 1) en las coordenadas dadas.

    Parámetros
    ----------
    x1, x2 : ndarray
        Coordenadas (mallas o escalares). Deben tener la misma forma.

    Retorna
    -------
    f : ndarray
        Valor de la función evaluada en cada punto (x1, x2).
    """
    t1 = 3.0 * (x1 - 1.0) ** 2 * np.exp(-(x2 + 1.0) ** 2 - x1 ** 2)

    t2 = (1.0 / 3.0) * np.exp(-(x1 + 1.0) ** 2 - x2 ** 2)

    t3 = (10.0 * x1 ** 3 - 2.0 * x1 + 10.0 * x2 ** 5) * np.exp(
        -x1 ** 2 - x2 ** 2
    )

    return t1 - t2 + t3


def gradient_peaks(x1: np.ndarray, x2: np.ndarray):
    """
    Gradiente analítico de la función peaks.

    Retorna (df/dx1, df/dx2) con la misma forma que las entradas.
    """
    # Para facilitar la lectura, factor común exp(-x1² - x2²)
    ex = np.exp(-x1 ** 2 - x2 ** 2)

    # df/dx1 — derivada parcial respecto de x1
    g1 = (
        # derivada de t1
        6.0 * (x1 - 1.0) * np.exp(-(x2 + 1.0) ** 2 - x1 ** 2)
        - 2.0 * x1 * 3.0 * (x1 - 1.0) ** 2 * np.exp(-(x2 + 1.0) ** 2 - x1 ** 2)
        # derivada de -t2
        + (2.0 / 3.0) * (x1 + 1.0) * np.exp(-(x1 + 1.0) ** 2 - x2 ** 2)
        # derivada de t3
        + (30.0 * x1 ** 2 - 2.0) * ex
        - 2.0 * x1 * (10.0 * x1 ** 3 - 2.0 * x1 + 10.0 * x2 ** 5) * ex
    )

    # df/dx2 — derivada parcial respecto de x2
    g2 = (
        # derivada de t1
        -2.0 * (x2 + 1.0) * 3.0 * (x1 - 1.0) ** 2 * np.exp(-(x2 + 1.0) ** 2 - x1 ** 2)
        # derivada de -t2
        + (2.0 / 3.0) * x2 * np.exp(-(x1 + 1.0) ** 2 - x2 ** 2)
        # derivada de t3
        + 50.0 * x2 ** 4 * ex
        - 2.0 * x2 * (10.0 * x1 ** 3 - 2.0 * x1 + 10.0 * x2 ** 5) * ex
    )

    return g1, g2


# ─────────────────────────────────────────────────────────────
# 2.  Detección numérica de puntos críticos
# ─────────────────────────────────────────────────────────────


def find_critical_points(
    x1_grid: np.ndarray,
    x2_grid: np.ndarray,
    grad_tol: float = 1e-2,
):
    """
    Identifica puntos donde ||∇f|| < tol mediante búsqueda en malla.

    Retorna listas de coordenadas x1, x2 y el tipo estimado basado en
    la matriz Hessiana numérica (diferencia finita).
    """
    g1, g2 = gradient_peaks(x1_grid, x2_grid)
    g_norm = np.sqrt(g1 ** 2 + g2 ** 2)

    mask = g_norm < grad_tol

    candidates_x1 = x1_grid[mask]
    candidates_x2 = x2_grid[mask]

    # Agrupar puntos cercanos (distancia < 0.3)
    points = []
    for x1c, x2c in zip(candidates_x1.ravel(), candidates_x2.ravel()):
        if not points:
            points.append([x1c, x2c])
        else:
            dists = [np.hypot(x1c - p[0], x2c - p[1]) for p in points]
            if min(dists) > 0.3:
                points.append([x1c, x2c])

    return np.array(points)


def classify_critical_point(x1, x2, h=1e-5):
    """
    Clasifica un punto crítico usando las eigenvalues de la Hessiana
    (diferencias finitas centradas).

    Retorna el tipo: 'MG' (mínimo global), 'ML' (mínimo local),
    'PS' (punto silla), 'Máximo local'.
    """
    # Hessiana por diferencias finitas
    f_pp = peaks(x1 + h, x2 + h)
    f_pm = peaks(x1 + h, x2 - h)
    f_mp = peaks(x1 - h, x2 + h)
    f_mm = peaks(x1 - h, x2 - h)
    f_p0 = peaks(x1 + h, x2)
    f_m0 = peaks(x1 - h, x2)
    f_0p = peaks(x1, x2 + h)
    f_0m = peaks(x1, x2 - h)
    f_00 = peaks(x1, x2)

    f_xx = (f_p0 - 2 * f_00 + f_m0) / (h ** 2)
    f_yy = (f_0p - 2 * f_00 + f_0m) / (h ** 2)
    f_xy = (f_pp - f_pm - f_mp + f_mm) / (4 * h ** 2)

    det = f_xx * f_yy - f_xy ** 2
    trace = f_xx + f_yy

    if det <= 0:
        return "PS"  # punto silla
    elif trace > 0:
        # f_00 es el valor real — comparamos con el mínimo global conocido
        # ~ -6.55 cerca de (0.23, -1.63)
        val = f_00
        global_min = peaks(0.23, -1.63)
        if abs(val - global_min) < 0.1:
            return "MG"  # mínimo global
        else:
            return "ML"  # mínimo local
    else:
        return "Máximo"


# ─────────────────────────────────────────────────────────────
# 3.  Visualización
# ─────────────────────────────────────────────────────────────


def plot_peaks(output_path: str = "figuras/peaks_plot.pdf", dpi: int = 200):
    """
    Genera visualización de la función peaks: superficie 3D + curvas de
    nivel con puntos críticos marcados. Exporta a PDF.
    """
    # Malla de evaluación
    n = 300
    x1 = np.linspace(-4.0, 4.0, n)
    x2 = np.linspace(-4.0, 4.0, n)
    X1, X2 = np.meshgrid(x1, x2)
    Z = peaks(X1, X2)

    # Puntos críticos (malla gruesa para detección, refinar)
    x1_coarse = np.arange(-4.0, 4.01, 0.05)
    x2_coarse = np.arange(-4.0, 4.01, 0.05)
    X1c, X2c = np.meshgrid(x1_coarse, x2_coarse)
    critical = find_critical_points(X1c, X2c)

    # ── figura con dos paneles ────────────────────────────────
    fig = plt.figure(figsize=(14, 5.5))
    fig.patch.set_facecolor("white")

    # --- panel 1: superficie 3D ---------------------------------
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.set_facecolor("white")

    # Ángulo de vista inclinado para apreciar topografía
    surf = ax1.plot_surface(
        X1,
        X2,
        Z,
        cmap=cm.viridis,
        linewidth=0,
        antialiased=True,
        alpha=0.92,
        rstride=2,
        cstride=2,
    )

    ax1.set_xlabel(r"$x_1$", fontsize=11, labelpad=8)
    ax1.set_ylabel(r"$x_2$", fontsize=11, labelpad=8)
    ax1.set_zlabel(r"$f(x_1, x_2)$", fontsize=11, labelpad=8)
    ax1.set_title("Superficie 3D", fontsize=13, pad=12)
    ax1.view_init(elev=28, azim=-55)

    # Marcas de los ejes
    ax1.set_xticks([-4, -2, 0, 2, 4])
    ax1.set_yticks([-4, -2, 0, 2, 4])

    # Colorbar reducida
    cb = fig.colorbar(surf, ax=ax1, shrink=0.6, aspect=20, pad=0.08)
    cb.set_label("$f$", fontsize=10)

    # --- panel 2: curvas de nivel + puntos críticos ------------
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_facecolor("white")

    # Niveles automáticos con más resolución en zonas de interés
    levels = np.linspace(Z.min(), Z.max(), 35)

    cf = ax2.contourf(
        X1, X2, Z, levels=levels, cmap=cm.viridis, alpha=0.75
    )
    ct = ax2.contour(
        X1,
        X2,
        Z,
        levels=levels,
        colors="white",
        linewidths=0.35,
        alpha=0.5,
    )
    ax2.clabel(ct, inline=True, fontsize=6, fmt="%.1f")

    # Marcar puntos críticos
    type_symbol = {"MG": "*", "ML": "D", "PS": "X", "Máximo": "^"}
    type_color = {
        "MG": "#D32F2F",
        "ML": "#1976D2",
        "PS": "#388E3C",
        "Máximo": "#F57C00",
    }

    legend_handles = {}
    for pt in critical:
        x1p, x2p = pt
        f_val = peaks(x1p, x2p)
        tipo = classify_critical_point(x1p, x2p)

        # Encontrar el valor de f más cercano en la malla para la etiqueta
        # (no añadimos el valor para no saturar el gráfico)

        marker = type_symbol.get(tipo, "o")
        color = type_color.get(tipo, "gray")
        size = 110 if tipo == "MG" else 80

        (sc,) = ax2.plot(
            x1p,
            x2p,
            marker=marker,
            color=color,
            markersize=size / 20,
            markeredgecolor="black",
            markeredgewidth=0.4,
            linestyle="",
            zorder=5,
        )

        if tipo not in legend_handles:
            legend_handles[tipo] = sc

        # Etiqueta a un lado
        offset = 0.15
        ax2.annotate(
            tipo,
            (x1p, x2p),
            xytext=(x1p + offset, x2p + offset),
            fontsize=7,
            color=color,
            fontweight="bold",
            zorder=6,
        )

    # Personalizar ejes
    ax2.set_xlabel(r"$x_1$", fontsize=11)
    ax2.set_ylabel(r"$x_2$", fontsize=11)
    ax2.set_title("Curvas de nivel y puntos críticos", fontsize=13, pad=10)
    ax2.set_xlim(-4, 4)
    ax2.set_ylim(-4, 4)
    ax2.set_xticks([-4, -2, 0, 2, 4])
    ax2.set_yticks([-4, -2, 0, 2, 4])
    ax2.set_aspect("equal")

    if legend_handles:
        ax2.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="upper right",
            fontsize=7,
            framealpha=0.85,
            edgecolor="gray",
        )

    # ── Ajustes globales ──────────────────────────────────────
    fig.tight_layout(pad=2.5)

    # Exportar
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        str(output),
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white",
        edgecolor="none",
    )
    plt.close(fig)
    print(f"[✓] Gráfico exportado → {output.resolve()}")


# ─────────────────────────────────────────────────────────────
# 4.  Punto de entrada
# ─────────────────────────────────────────────────────────────


if __name__ == "__main__":
    plot_peaks()
