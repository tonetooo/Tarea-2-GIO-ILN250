#!/usr/bin/env python3
"""
optimizers.py — Métodos de descenso para la función peaks
==========================================================
Implementaciones reutilizables de algoritmos de optimización:
  - gradient_descent_backtracking  (GB)
  - newton_regularized_backtracking (NRB)
  - gradient_descent_backtracking_perturbed  (P-GB)
  - newton_regularized_backtracking_perturbed (P-NRB)

Parámetros comunes:
  max_iter  : int   = 500
  eps       : float = 1e-3   (‖∇f‖₂ < eps → convergencia)
  t_init    : float = 0.25   (paso inicial para backtracking)
  alpha     : float = 5e-3   (parámetro de Armijo)
  beta      : float = 0.5    (factor de reducción del paso)
"""

import numpy as np
import time


def gradient_descent_backtracking(
    f,
    grad_f,
    x0,
    max_iter=500,
    eps=1e-3,
    t_init=0.25,
    alpha=5e-3,
    beta=0.5,
    verbose=False,
):
    """
    Gradiente con búsqueda por backtracking (GB).

    Actualización:
        x_{k+1} = x_k - t_k ∇f(x_k)

    Backtracking (condición de Armijo):
        f(x_k - t ∇f(x_k)) ≤ f(x_k) - α t ‖∇f(x_k)‖²

    Almacena por iteración:
        x_k, f(x_k), step_size t_k, ‖∇f(x_k)‖₂, tiempo acumulado (s)

    Retorna un dict con:
        'success'      : bool
        'message'      : str
        'n_iter'       : int
        'x'            : ndarray (último punto)
        'f'            : float   (último valor)
        'grad_norm'    : float   (norma final del gradiente)
        'history'      : dict con listas de x, f, step, grad_norm, time
    """
    x = np.asarray(x0, dtype=float).copy()
    fx = f(x[0], x[1])

    # Historial
    hist = {
        "x": [x.copy()],
        "f": [fx],
        "step": [np.nan],
        "grad_norm": [np.nan],
        "time": [0.0],
    }

    tic = time.perf_counter()

    for k in range(max_iter):
        g = np.asarray(grad_f(x[0], x[1]), dtype=float)
        g_norm = np.linalg.norm(g)

        # Tiempo acumulado hasta antes de la evaluación de paso
        toc = time.perf_counter()
        elapsed = toc - tic

        # ── chequeo de convergencia ───────────────────────────
        if g_norm < eps:
            hist["x"].append(x.copy())
            hist["f"].append(fx)
            hist["step"].append(0.0)
            hist["grad_norm"].append(g_norm)
            hist["time"].append(elapsed)

            if verbose:
                print(f"  [GB] Convergió en {k} iteraciones, ‖∇f‖={g_norm:.2e}")

            return {
                "success": True,
                "message": f"Convergió en {k} iteraciones (‖∇f‖ < {eps})",
                "n_iter": k,
                "x": x.copy(),
                "f": fx,
                "grad_norm": g_norm,
                "history": hist,
            }

        # ── backtracking line search ──────────────────────────
        t = t_init
        direction = -g  # dirección de descenso

        # Evaluación del candidato con paso completo
        x_candidate = x + t * direction
        f_candidate = f(x_candidate[0], x_candidate[1])

        # Término de referencia: f(x_k) + α t ∇fᵀ d
        # ∇fᵀ d = -‖∇f‖²  (pues d = -∇f)
        armijo_target = fx + alpha * t * np.dot(g, direction)

        while f_candidate > armijo_target:
            t *= beta
            x_candidate = x + t * direction
            f_candidate = f(x_candidate[0], x_candidate[1])
            armijo_target = fx + alpha * t * np.dot(g, direction)

            if t < 1e-15:
                # El paso se volvió negligible; forzamos salida
                break

        # ── actualizar ────────────────────────────────────────
        x = x_candidate
        fx = f_candidate

        hist["x"].append(x.copy())
        hist["f"].append(fx)
        hist["step"].append(t)
        hist["grad_norm"].append(g_norm)
        hist["time"].append(elapsed)

    # ── alcanzó max_iter sin converger ────────────────────────
    g = np.asarray(grad_f(x[0], x[1]), dtype=float)
    g_norm = np.linalg.norm(g)
    toc = time.perf_counter()
    elapsed = toc - tic

    hist["x"].append(x.copy())
    hist["f"].append(fx)
    hist["step"].append(0.0)
    hist["grad_norm"].append(g_norm)
    hist["time"].append(elapsed)

    if verbose:
        print(f"  [GB] max_iter alcanzado ({max_iter}), ‖∇f‖={g_norm:.2e}")

    return {
        "success": False,
        "message": f"max_iter={max_iter} alcanzado sin converger (‖∇f‖={g_norm:.2e})",
        "n_iter": max_iter,
        "x": x.copy(),
        "f": fx,
        "grad_norm": g_norm,
        "history": hist,
    }


# ─────────────────────────────────────────────────────────────
# 2.  Newton regularizado con búsqueda por backtracking (NRB)
# ─────────────────────────────────────────────────────────────


def hessian_fd(f, x, h=1e-6):
    """
    Hessiana de f en x = (x1, x2) mediante diferencias finitas centradas.

    Retorna matriz (2, 2).
    """
    x1, x2 = x

    f_pp = f(x1 + h, x2 + h)
    f_pm = f(x1 + h, x2 - h)
    f_mp = f(x1 - h, x2 + h)
    f_mm = f(x1 - h, x2 - h)
    f_p0 = f(x1 + h, x2)
    f_m0 = f(x1 - h, x2)
    f_0p = f(x1, x2 + h)
    f_0m = f(x1, x2 - h)
    f_00 = f(x1, x2)

    H = np.array([
        [(f_p0 - 2 * f_00 + f_m0) / h**2,
         (f_pp - f_pm - f_mp + f_mm) / (4 * h**2)],
        [(f_pp - f_pm - f_mp + f_mm) / (4 * h**2),
         (f_0p - 2 * f_00 + f_0m) / h**2],
    ])
    return H


def newton_regularized_backtracking(
    f,
    grad_f,
    x0,
    max_iter=500,
    eps=1e-3,
    t_init=1.0,
    alpha=5e-3,
    beta=0.5,
    verbose=False,
):
    """
    Newton regularizado con búsqueda por backtracking (NRB).

    En cada iteración:
      1. ∇f(x_k)  — gradiente analítico
      2. H(x_k)   — Hessiana por diferencias finitas
      3. λ = max(0, −λ_min(H) + τ)  — regularización
      4. H_reg = H + λI
      5. Resolver H_reg · d = −∇f  →  dirección de Newton
      6. Búsqueda de paso t_k por backtracking (Armijo)
      7. x_{k+1} = x_k + t_k d_k

    Almacena por iteración:
        x_k, f(x_k), step_size t_k, ‖∇f(x_k)‖₂, tiempo acumulado (s)

    Retorna el mismo formato que gradient_descent_backtracking.
    """
    x = np.asarray(x0, dtype=float).copy()
    fx = f(x[0], x[1])

    hist = {
        "x": [x.copy()],
        "f": [fx],
        "step": [np.nan],
        "grad_norm": [np.nan],
        "time": [0.0],
    }

    tau = 1e-8  # tolerancia de regularización
    tic = time.perf_counter()

    for k in range(max_iter):
        g = np.asarray(grad_f(x[0], x[1]), dtype=float)
        g_norm = np.linalg.norm(g)

        toc = time.perf_counter()
        elapsed = toc - tic

        # ── convergencia ─────────────────────────────────────
        if g_norm < eps:
            hist["x"].append(x.copy())
            hist["f"].append(fx)
            hist["step"].append(0.0)
            hist["grad_norm"].append(g_norm)
            hist["time"].append(elapsed)

            if verbose:
                print(f"  [NRB] Convergió en {k} iteraciones, ‖∇f‖={g_norm:.2e}")

            return {
                "success": True,
                "message": f"Convergió en {k} iteraciones (‖∇f‖ < {eps})",
                "n_iter": k,
                "x": x.copy(),
                "f": fx,
                "grad_norm": g_norm,
                "history": hist,
            }

        # ── Hessiana + regularización ─────────────────────────
        H = hessian_fd(f, x, h=1e-6)

        eigvals = np.linalg.eigvalsh(H)
        lambda_min = eigvals[0]
        reg = max(0.0, -lambda_min + tau)
        H_reg = H + reg * np.eye(2)

        # ── dirección de Newton ───────────────────────────────
        try:
            d = np.linalg.solve(H_reg, -g)
        except np.linalg.LinAlgError:
            # Fallback: descenso por gradiente
            if verbose:
                print(f"  [NRB] Hessiana singular en iter {k}, usando −∇f")
            d = -g

        # Verificar que d sea de descenso: si ∇fᵀd ≥ 0, revertir
        if np.dot(g, d) >= 0:
            if verbose:
                print(f"  [NRB] Dirección no descendente en iter {k}, usando −∇f")
            d = -g

        # ── backtracking line search ──────────────────────────
        t = t_init
        x_candidate = x + t * d
        f_candidate = f(x_candidate[0], x_candidate[1])
        armijo_target = fx + alpha * t * np.dot(g, d)

        while f_candidate > armijo_target:
            t *= beta
            x_candidate = x + t * d
            f_candidate = f(x_candidate[0], x_candidate[1])
            armijo_target = fx + alpha * t * np.dot(g, d)

            if t < 1e-15:
                break

        # ── actualizar ────────────────────────────────────────
        x = x_candidate
        fx = f_candidate

        hist["x"].append(x.copy())
        hist["f"].append(fx)
        hist["step"].append(t)
        hist["grad_norm"].append(g_norm)
        hist["time"].append(elapsed)

    # ── max_iter alcanzado ────────────────────────────────────
    g = np.asarray(grad_f(x[0], x[1]), dtype=float)
    g_norm = np.linalg.norm(g)
    toc = time.perf_counter()
    elapsed = toc - tic

    hist["x"].append(x.copy())
    hist["f"].append(fx)
    hist["step"].append(0.0)
    hist["grad_norm"].append(g_norm)
    hist["time"].append(elapsed)

    if verbose:
        print(f"  [NRB] max_iter alcanzado ({max_iter}), ‖∇f‖={g_norm:.2e}")

    return {
        "success": False,
        "message": f"max_iter={max_iter} alcanzado sin converger (‖∇f‖={g_norm:.2e})",
        "n_iter": max_iter,
        "x": x.copy(),
        "f": fx,
        "grad_norm": g_norm,
        "history": hist,
    }


# ─────────────────────────────────────────────────────────────
# 3.  Gradiente con backtracking y perturbación estocástica (P-GB)
# ─────────────────────────────────────────────────────────────


def gradient_descent_backtracking_perturbed(
    f,
    grad_f,
    x0,
    max_iter=500,
    eps=1e-3,
    t_init=0.25,
    alpha=5e-3,
    beta=0.5,
    iter_p=10,
    Np=50,
    Amp=2.5,
    verbose=False,
):
    """
    Gradiente con búsqueda por backtracking y perturbación estocástica (P-GB).

    Idéntico a gradient_descent_backtracking, pero en cada iteración
    k > 0 con k % iter_p == 0 se ejecuta una subrutina de perturbación:

      1. Generar Np vecinos aleatorios:
         x_neighbor = x_k + Amp · U(-1, 1)^{(Np, 2)}
      2. Evaluar f en cada vecino
      3. Elegir el vecino con menor f
      4. Si f(vecino) < f(x_k), saltar a ese vecino

    La perturbación ocurre antes del chequeo de convergencia y del
    paso de gradiente.

    Parámetros adicionales (vs GB):
      iter_p  : int   = 10   — perturbar cada iter_p iteraciones
      Np      : int   = 50   — número de vecinos aleatorios
      Amp     : float = 2.5  — amplitud de la perturbación

    Retorna el mismo formato que gradient_descent_backtracking.
    El historial incluye 'perturbations': lista de dicts con
    iter, accepted, f_before, f_after, x_before, x_after.
    """
    x = np.asarray(x0, dtype=float).copy()
    fx = f(x[0], x[1])

    # Historial
    hist = {
        "x": [x.copy()],
        "f": [fx],
        "step": [np.nan],
        "grad_norm": [np.nan],
        "time": [0.0],
        "perturbations": [],
    }

    tic = time.perf_counter()

    for k in range(max_iter):
        # ── perturbación estocástica (solo si k > 0 y k % iter_p == 0) ─
        if k > 0 and k % iter_p == 0:
            # Generar vecinos
            offsets = Amp * np.random.uniform(-1, 1, size=(Np, 2))
            neighbors = x + offsets

            # Evaluar f en cada vecino
            f_neighbors = np.array([f(n[0], n[1]) for n in neighbors])

            # Mejor vecino
            best_idx = np.argmin(f_neighbors)
            best_x = neighbors[best_idx]
            best_f = f_neighbors[best_idx]

            perturb_accepted = best_f < fx
            if perturb_accepted:
                x = best_x
                fx = best_f

            hist["perturbations"].append({
                "iter": k,
                "accepted": perturb_accepted,
                "f_before": hist["f"][-1],
                "f_after": fx if perturb_accepted else hist["f"][-1],
                "x_before": hist["x"][-1].copy(),
                "x_after": x.copy() if perturb_accepted else hist["x"][-1].copy(),
            })

            if verbose and perturb_accepted:
                print(f"  [P-GB] Perturbación aceptada en iter {k}: "
                      f"f={hist['f'][-1]:.4f} → {fx:.4f}")

        g = np.asarray(grad_f(x[0], x[1]), dtype=float)
        g_norm = np.linalg.norm(g)

        # Tiempo acumulado hasta antes de la evaluación de paso
        toc = time.perf_counter()
        elapsed = toc - tic

        # ── chequeo de convergencia ───────────────────────────
        if g_norm < eps:
            hist["x"].append(x.copy())
            hist["f"].append(fx)
            hist["step"].append(0.0)
            hist["grad_norm"].append(g_norm)
            hist["time"].append(elapsed)

            if verbose:
                print(f"  [P-GB] Convergió en {k} iteraciones, ‖∇f‖={g_norm:.2e}")

            return {
                "success": True,
                "message": f"Convergió en {k} iteraciones (‖∇f‖ < {eps})",
                "n_iter": k,
                "x": x.copy(),
                "f": fx,
                "grad_norm": g_norm,
                "history": hist,
            }

        # ── backtracking line search ──────────────────────────
        t = t_init
        direction = -g  # dirección de descenso

        # Evaluación del candidato con paso completo
        x_candidate = x + t * direction
        f_candidate = f(x_candidate[0], x_candidate[1])

        # Término de referencia: f(x_k) + α t ∇fᵀ d
        # ∇fᵀ d = -‖∇f‖²  (pues d = -∇f)
        armijo_target = fx + alpha * t * np.dot(g, direction)

        while f_candidate > armijo_target:
            t *= beta
            x_candidate = x + t * direction
            f_candidate = f(x_candidate[0], x_candidate[1])
            armijo_target = fx + alpha * t * np.dot(g, direction)

            if t < 1e-15:
                # El paso se volvió negligible; forzamos salida
                break

        # ── actualizar ────────────────────────────────────────
        x = x_candidate
        fx = f_candidate

        hist["x"].append(x.copy())
        hist["f"].append(fx)
        hist["step"].append(t)
        hist["grad_norm"].append(g_norm)
        hist["time"].append(elapsed)

    # ── alcanzó max_iter sin converger ────────────────────────
    g = np.asarray(grad_f(x[0], x[1]), dtype=float)
    g_norm = np.linalg.norm(g)
    toc = time.perf_counter()
    elapsed = toc - tic

    hist["x"].append(x.copy())
    hist["f"].append(fx)
    hist["step"].append(0.0)
    hist["grad_norm"].append(g_norm)
    hist["time"].append(elapsed)

    if verbose:
        print(f"  [P-GB] max_iter alcanzado ({max_iter}), ‖∇f‖={g_norm:.2e}")

    return {
        "success": False,
        "message": f"max_iter={max_iter} alcanzado sin converger (‖∇f‖={g_norm:.2e})",
        "n_iter": max_iter,
        "x": x.copy(),
        "f": fx,
        "grad_norm": g_norm,
        "history": hist,
    }


# ─────────────────────────────────────────────────────────────
# 4.  Newton regularizado con perturbación estocástica (P-NRB)
# ─────────────────────────────────────────────────────────────


def newton_regularized_backtracking_perturbed(
    f,
    grad_f,
    x0,
    max_iter=500,
    eps=1e-3,
    t_init=1.0,
    alpha=5e-3,
    beta=0.5,
    iter_p=10,
    Np=50,
    Amp=2.5,
    verbose=False,
):
    """
    Newton regularizado con búsqueda por backtracking y perturbación
    estocástica (P-NRB).

    Idéntico a newton_regularized_backtracking, pero en cada iteración
    k > 0 con k % iter_p == 0 se ejecuta una subrutina de perturbación
    idéntica a la de P-GB (ver gradient_descent_backtracking_perturbed).

    La perturbación ocurre antes del chequeo de convergencia y del
    paso de Newton.

    Parámetros adicionales (vs NRB):
      iter_p  : int   = 10   — perturbar cada iter_p iteraciones
      Np      : int   = 50   — número de vecinos aleatorios
      Amp     : float = 2.5  — amplitud de la perturbación

    Retorna el mismo formato que newton_regularized_backtracking.
    """
    x = np.asarray(x0, dtype=float).copy()
    fx = f(x[0], x[1])

    hist = {
        "x": [x.copy()],
        "f": [fx],
        "step": [np.nan],
        "grad_norm": [np.nan],
        "time": [0.0],
        "perturbations": [],
    }

    tau = 1e-8  # tolerancia de regularización
    tic = time.perf_counter()

    for k in range(max_iter):
        # ── perturbación estocástica ──────────────────────────
        if k > 0 and k % iter_p == 0:
            offsets = Amp * np.random.uniform(-1, 1, size=(Np, 2))
            neighbors = x + offsets

            f_neighbors = np.array([f(n[0], n[1]) for n in neighbors])

            best_idx = np.argmin(f_neighbors)
            best_x = neighbors[best_idx]
            best_f = f_neighbors[best_idx]

            perturb_accepted = best_f < fx
            if perturb_accepted:
                x = best_x
                fx = best_f

            hist["perturbations"].append({
                "iter": k,
                "accepted": perturb_accepted,
                "f_before": hist["f"][-1],
                "f_after": fx if perturb_accepted else hist["f"][-1],
                "x_before": hist["x"][-1].copy(),
                "x_after": x.copy() if perturb_accepted else hist["x"][-1].copy(),
            })

            if verbose and perturb_accepted:
                print(f"  [P-NRB] Perturbación aceptada en iter {k}: "
                      f"f={hist['f'][-1]:.4f} → {fx:.4f}")

        g = np.asarray(grad_f(x[0], x[1]), dtype=float)
        g_norm = np.linalg.norm(g)

        toc = time.perf_counter()
        elapsed = toc - tic

        # ── convergencia ─────────────────────────────────────
        if g_norm < eps:
            hist["x"].append(x.copy())
            hist["f"].append(fx)
            hist["step"].append(0.0)
            hist["grad_norm"].append(g_norm)
            hist["time"].append(elapsed)

            if verbose:
                print(f"  [P-NRB] Convergió en {k} iteraciones, ‖∇f‖={g_norm:.2e}")

            return {
                "success": True,
                "message": f"Convergió en {k} iteraciones (‖∇f‖ < {eps})",
                "n_iter": k,
                "x": x.copy(),
                "f": fx,
                "grad_norm": g_norm,
                "history": hist,
            }

        # ── Hessiana + regularización ─────────────────────────
        H = hessian_fd(f, x, h=1e-6)

        eigvals = np.linalg.eigvalsh(H)
        lambda_min = eigvals[0]
        reg = max(0.0, -lambda_min + tau)
        H_reg = H + reg * np.eye(2)

        # ── dirección de Newton ───────────────────────────────
        try:
            d = np.linalg.solve(H_reg, -g)
        except np.linalg.LinAlgError:
            # Fallback: descenso por gradiente
            if verbose:
                print(f"  [P-NRB] Hessiana singular en iter {k}, usando −∇f")
            d = -g

        # Verificar que d sea de descenso: si ∇fᵀd ≥ 0, revertir
        if np.dot(g, d) >= 0:
            if verbose:
                print(f"  [P-NRB] Dirección no descendente en iter {k}, usando −∇f")
            d = -g

        # ── backtracking line search ──────────────────────────
        t = t_init
        x_candidate = x + t * d
        f_candidate = f(x_candidate[0], x_candidate[1])
        armijo_target = fx + alpha * t * np.dot(g, d)

        while f_candidate > armijo_target:
            t *= beta
            x_candidate = x + t * d
            f_candidate = f(x_candidate[0], x_candidate[1])
            armijo_target = fx + alpha * t * np.dot(g, d)

            if t < 1e-15:
                break

        # ── actualizar ────────────────────────────────────────
        x = x_candidate
        fx = f_candidate

        hist["x"].append(x.copy())
        hist["f"].append(fx)
        hist["step"].append(t)
        hist["grad_norm"].append(g_norm)
        hist["time"].append(elapsed)

    # ── max_iter alcanzado ────────────────────────────────────
    g = np.asarray(grad_f(x[0], x[1]), dtype=float)
    g_norm = np.linalg.norm(g)
    toc = time.perf_counter()
    elapsed = toc - tic

    hist["x"].append(x.copy())
    hist["f"].append(fx)
    hist["step"].append(0.0)
    hist["grad_norm"].append(g_norm)
    hist["time"].append(elapsed)

    if verbose:
        print(f"  [P-NRB] max_iter alcanzado ({max_iter}), ‖∇f‖={g_norm:.2e}")

    return {
        "success": False,
        "message": f"max_iter={max_iter} alcanzado sin converger (‖∇f‖={g_norm:.2e})",
        "n_iter": max_iter,
        "x": x.copy(),
        "f": fx,
        "grad_norm": g_norm,
        "history": hist,
    }
