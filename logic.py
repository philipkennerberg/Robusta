"""
Robusta: a functional regression app
by Philip Kennerberg

License: Non-commercial use only.

This software may not be used for commercial purposes, including
integration into proprietary systems, internal tools, or financial
models, without explicit prior written permission from the author.

Copyright (c) 2026 Philip Kennerberg
"""
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional
import numpy as np


try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    plt = None
    HAS_MPL = False

# ============================================================
#  ScrollableFrame
# ============================================================

class ScrollableFrame(ttk.Frame):
    def __init__(self, parent, width=800, height=300, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.canvas = tk.Canvas(self, width=width, height=height,
                                highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical",
                                       command=self.canvas.yview)
        self.scrollbar.pack(side="right", fill="y")

        self.inner = ttk.Frame(self.canvas)
        self.inner_id = self.canvas.create_window((0, 0), window=self.inner,
                                                  anchor="nw")
        self.canvas.configure(
            yscrollcommand=self.scrollbar.set
        )
        self.inner.bind("<Configure>", self._on_frame_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

    def _on_frame_configure(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        # Do NOT force inner frame width to canvas width.
        # Horizontal scrolling requires inner to keep its requested width.
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

# ============================================================
#  I/O helpers
# ============================================================

def load_array_from_csv(path, expect_1d=False):
    arr = np.loadtxt(path, delimiter=",")
    if expect_1d:
        return arr.ravel()
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


# ============================================================
#  Basis functions & utilities
# ============================================================

def omega_for_grid(grid, K):
    """
    Frequency grid for cosine basis on [a,b]. Works for any grid,
    uses only endpoints a,b (no uniformity assumption).
    """
    grid = np.asarray(grid)
    a = float(grid[0])
    b = float(grid[-1])
    L = b - a
    if L <= 0:
        raise ValueError("Grid must have strictly increasing endpoints.")
    return np.arange(K) * (np.pi / L)


def evaluate_cosine_basis(grid, omega):
    """
    Cosine basis: phi_k(t) = cos(omega_k * t).
    """
    grid = np.asarray(grid)
    omega = np.asarray(omega)
    return np.cos(omega[:, None] * grid[None, :])


def evaluate_sine_basis(grid, K):
    """
    Orthonormal-type sine basis on [a,b]:

        phi_k(t) = sqrt(2) * sin( 2*pi*k * (t-a)/(b-a) ),  k=1,...,K

    which coincides with sqrt(2) sin(2*pi*k t) when [a,b] = [0,1].

    Orthogonal in L^2([a,b]) with norm sqrt(b-a).
    """
    grid = np.asarray(grid, dtype=float)
    if K <= 0:
        raise ValueError("K must be positive for Sine basis.")
    a = float(grid[0])
    b = float(grid[-1])
    L = b - a
    if L <= 0:
        raise ValueError("Grid must have strictly increasing endpoints.")
    u = (grid[None, :] - a) / L  # map to [0,1]
    k = np.arange(1, K+1, dtype=float)[:, None]
    phi = np.sqrt(2.0) * np.sin(2.0 * np.pi * k * u)
    return phi


def evaluate_fourier_basis(grid, K):
    """
    Truncated full Fourier basis on [a,b]:

        phi_0(t)   = 1
        phi_1(t)   = sqrt(2)*cos(2*pi*1*u)
        phi_2(t)   = sqrt(2)*sin(2*pi*1*u)
        phi_3(t)   = sqrt(2)*cos(2*pi*2*u)
        phi_4(t)   = sqrt(2)*sin(2*pi*2*u)
        ...

    where u = (t-a)/(b-a). We stop when we have exactly K basis functions.

    Works for any (strictly increasing) grid.
    """
    grid = np.asarray(grid, dtype=float)
    if K <= 0:
        raise ValueError("K must be positive for Fourier basis.")
    a = float(grid[0])
    b = float(grid[-1])
    L = b - a
    if L <= 0:
        raise ValueError("Grid must have strictly increasing endpoints for Fourier basis.")

    u = (grid - a) / L  # map to [0,1]
    m = grid.size
    phi = np.empty((K, m), dtype=float)

    idx = 0
    # constant term
    phi[idx, :] = 1.0
    idx += 1
    k = 1
    # alternate cos/sin terms
    while idx < K:
        freq = 2.0 * np.pi * k
        # cos term
        phi[idx, :] = np.sqrt(2.0) * np.cos(freq * u)
        idx += 1
        if idx >= K:
            break
        # sin term
        phi[idx, :] = np.sqrt(2.0) * np.sin(freq * u)
        idx += 1
        k += 1
    return phi


def evaluate_polynomial_basis(grid, K):
    """
    Simple monomial basis on centered, scaled grid:
      u = (t - center) / scale
      1, u, u^2, ..., u^{K-1}
    """
    grid = np.asarray(grid)
    a, b = float(grid[0]), float(grid[-1])
    c = 0.5 * (a + b)
    scale = 0.5 * (b - a)
    u = (grid - c) / scale
    m = grid.shape[0]
    phi = np.empty((K, m))
    phi[0, :] = 1.0
    for k in range(1, K):
        phi[k, :] = phi[k-1, :] * u
    return phi


def _normalize_basis_rows(phi, grid):
    """
    L^2-normalize basis rows using trapezoidal rule on possibly non-uniform grid.
    """
    phi = np.asarray(phi, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if grid.size < 2:
        return phi
    dt = grid[1:] - grid[:-1]           # (m-1,)
    for k in range(phi.shape[0]):
        f = phi[k, :]
        # ∫ f^2 ≈ Σ 0.5*(f_j^2 + f_{j+1}^2) * dt_j
        integ = np.sum(0.5 * (f[:-1]**2 + f[1:]**2) * dt)
        if integ > 0:
            phi[k, :] /= np.sqrt(integ)
    return phi


# ----------------- B-splines -----------------

def _bspline_basis_one(grid, i, degree, knots):
    grid = np.asarray(grid)
    knots = np.asarray(knots)

    if degree == 0:
        if i == len(knots) - 2:
            return np.where((grid >= knots[i]) & (grid <= knots[i+1]), 1.0, 0.0)
        return np.where((grid >= knots[i]) & (grid < knots[i+1]), 1.0, 0.0)

    left = np.zeros_like(grid, dtype=float)
    right = np.zeros_like(grid, dtype=float)

    denom1 = knots[i+degree] - knots[i]
    if denom1 != 0:
        left = (grid - knots[i]) / denom1 * _bspline_basis_one(grid, i, degree-1, knots)

    denom2 = knots[i+degree+1] - knots[i+1]
    if denom2 != 0:
        right = (knots[i+degree+1] - grid) / denom2 * _bspline_basis_one(grid, i+1, degree-1, knots)

    return left + right


def evaluate_bspline_basis(grid, K, degree):
    """
    B-spline basis of size K and given degree on [a,b], then L^2-normalized
    using trapezoidal rule on the (possibly non-uniform) grid.
    """
    grid = np.asarray(grid, dtype=float)
    if K <= 0:
        raise ValueError("K must be positive for B-spline basis.")
    if degree < 0:
        raise ValueError("degree must be nonnegative.")
    a = float(grid[0])
    b = float(grid[-1])

    m_knots = K + degree + 1
    knots = np.empty(m_knots, dtype=float)
    knots[:degree+1] = a
    knots[-degree-1:] = b
    interior = m_knots - 2 * (degree+1)
    if interior > 0:
        inner = np.linspace(a, b, interior+2)[1:-1]
        knots[degree+1:-degree-1] = inner

    phi = np.empty((K, grid.shape[0]), dtype=float)
    for i in range(K):
        phi[i, :] = _bspline_basis_one(grid, i, degree, knots)

    phi = _normalize_basis_rows(phi, grid)
    return phi


# ----------------- Morlet-wavelets -----------------

def evaluate_morlet_basis(grid, K, omega0=5.0):
    """
    Simple Morlet-type wavelets at K different scales,
    then L^2-normalized via the grid-based trapezoidal rule.
    """
    grid = np.asarray(grid, dtype=float)
    if grid.size < 2:
        raise ValueError("Grid must have at least 2 points for Morlet basis.")
    if K <= 0:
        raise ValueError("K must be positive for Morlet basis.")

    a = float(grid[0])
    b = float(grid[-1])
    center = 0.5 * (a + b)
    L = b - a
    if L <= 0:
        raise ValueError("Grid must have strictly increasing endpoints for Morlet basis.")

    s_min = L / 20.0
    s_max = L
    if K == 1:
        scales = np.array([np.sqrt(s_min * s_max)], dtype=float)
    else:
        scales = s_min * (s_max / s_min) ** (np.arange(K, dtype=float) / (K - 1.0))

    t = grid[None, :] - center
    phi = np.empty((K, grid.shape[0]), dtype=float)
    for idx, s in enumerate(scales):
        u = t / s
        phi[idx, :] = (np.exp(-0.5 * (u**2)) * np.cos(omega0 * u)).ravel()

    phi = _normalize_basis_rows(phi, grid)
    return phi


# ----------------- trapezoid weights + FPCA -----------------

def fpca_basis(X, grid, K):
    """
    FPCA basis on a given grid using centered curves X (n x m).

    We build a weighted data matrix Xw = X_centered * sqrt(w),
    where w are trapezoid weights for the grid, perform SVD on Xw,
    and transform back to get eigenfunctions φ_k on the original grid.

    Returns phi with shape (K_eff, m), K_eff <= K.
    """
    X = np.asarray(X, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2D (n x m) for FPCA.")
    n, m = X.shape
    if m < 2:
        raise ValueError("Need at least 2 grid points for FPCA.")
    if n < 1:
        raise ValueError("Need at least 1 sample for FPCA.")

    K_max = min(K, n, m)
    if K_max <= 0:
        raise ValueError("K for FPCA must be positive and <= min(n, m).")

    # Center once more to be safe (should already be centered)
    Xc = X - np.mean(X, axis=0, keepdims=True)

    w = _trapezoid_weights(grid)
    sqrt_w = np.sqrt(w)
    Xw = Xc * sqrt_w[None, :]

    try:
        U, S, Vt = np.linalg.svd(Xw, full_matrices=False)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"SVD failed in FPCA: {e}")

    K_eff = min(K_max, Vt.shape[0])
    V = Vt[:K_eff, :]  # (K_eff, m), rows are right singular vectors

    # Map back to eigenfunctions on the original grid:
    # v = sqrt(W) φ  =>  φ = v / sqrt(w)
    phi = V / sqrt_w[None, :]

    # L^2-normalization w.r.t. grid, to be safe
    phi = _normalize_basis_rows(phi, grid)
    return phi


def evaluate_basis_family(grid, basis_type, K, omega=None, degree=None):
    basis_type = basis_type.strip()
    if basis_type == "Cosine":
        if omega is None:
            raise ValueError("omega must be supplied for cosine basis.")
        return evaluate_cosine_basis(grid, omega)
    elif basis_type == "Sine":
        return evaluate_sine_basis(grid, K)
    elif basis_type == "Fourier":
        return evaluate_fourier_basis(grid, K)
    elif basis_type == "Polynomial":
        return evaluate_polynomial_basis(grid, K)
    elif basis_type == "B-spline":
        d = 3 if degree is None else int(degree)
        return evaluate_bspline_basis(grid, K, d)
    elif basis_type == "Morlet":
        return evaluate_morlet_basis(grid, K)
    elif basis_type == "FPCA":
        # FPCA är datadriven och får inte anropas här utan X;
        # hanteras inne i regressionsfunktionerna.
        raise ValueError("FPCA basis must be constructed from data, not via evaluate_basis_family.")
    else:
        raise ValueError(f"Unknown basis type: {basis_type}")


# ============================================================
#  Score computation (uses grid properly)
# ============================================================

def compute_exact_scores_cosine(X, grid, omega):
    """
    Exact integral of X(t) * cos(omega_k t) dt on a general grid,
    via the anti-derivative sin(omega t)/omega.

    This already respects non-uniform grids because we evaluate sin(omega t_j)
    at each actual grid point.
    """
    X = np.asarray(X)
    grid = np.asarray(grid)
    omega = np.asarray(omega)
    n, m = X.shape
    if grid.shape[0] != m:
        raise ValueError("Grid length mismatch.")
    if m < 2:
        raise ValueError("Grid must have at least 2 points.")
    K = omega.shape[0]
    M = omega[:, None] * grid[None, :]
    S = np.sin(M)                     # sin(omega_k * t_j)
    D = S[:, 1:] - S[:, :-1]          # sin(...)_{j+1} - sin(...)_j
    I = np.empty((K, m-1), dtype=float)
    I[0, :] = grid[1:] - grid[:-1]    # integral of cos(0*t) = 1 is just dt
    if K > 1:
        I[1:, :] = D[1:, :] / omega[1:, None]
    # integral ≈ Σ X_j * I_kj  (we eval X at left endpoints)
    return X[:, :-1] @ I.T


def compute_numeric_scores(X, grid, phi):
    """
    Compute scores <X_i, phi_k> using the *trapezoidal rule* on
    possibly non-uniform grids.

    For each sample i and basis k we approximate:

        ∫ X_i(t) phi_k(t) dt ≈ Σ_{j=0}^{m-2} 0.5 * (X_{ij} phi_kj + X_{i,j+1} phi_k,j+1) * dt_j

    where dt_j = grid[j+1] - grid[j].

    This is written in matrix form as:
        scores = X @ W
    for a precomputed weight matrix W (m x K) that depends only on phi and grid.
    """
    X = np.asarray(X)
    grid = np.asarray(grid)
    phi = np.asarray(phi)
    n, m = X.shape
    if grid.shape[0] != m or phi.shape[1] != m:
        raise ValueError("Grid/phi length mismatch.")
    if m < 2:
        raise ValueError("Grid must have at least 2 points.")

    dt = grid[1:] - grid[:-1]  # (m-1,)

    K = phi.shape[0]
    # W has shape (m, K), so that scores = X @ W  -> (n,K).
    W = np.zeros((m, K), dtype=float)

    # Endpoint 0 contribution from interval j=0
    W[0, :] += 0.5 * dt[0] * phi[:, 0]

    # Interior points j=1..m-2, each sees contributions from intervals j-1 and j
    for j in range(1, m-1):
        W[j, :] += 0.5 * dt[j] * phi[:, j]     # from interval j
        W[j, :] += 0.5 * dt[j-1] * phi[:, j]   # from interval j-1

    # Last point m-1 contribution from interval j=m-2
    W[m-1, :] += 0.5 * dt[-1] * phi[:, -1]

    # Now compute scores
    scores = X @ W   # (n,m) @ (m,K) -> (n,K)
    return scores


# ============================================================
#  Classical regression
# ============================================================

def classical_scalar_regression(
    X_list,
    grid_X_list,
    y,
    K_list,
    basis_list,
    degree_list,
    tol_mode="relative",
    tol_by_covariate=None,
):
    p = len(X_list)
    Xc_list = []
    for Xi in X_list:
        mu = np.mean(Xi, axis=0)
        Xc_list.append(Xi - mu[None, :])

    y = np.asarray(y).ravel()
    y_mean = np.mean(y)
    yc = y - y_mean

    Z_blocks = []
    score_maps = []
    for j, (Xi_c, gi, Ki, btype, deg) in enumerate(zip(
        Xc_list, grid_X_list, K_list, basis_list, degree_list
    )):
        if btype == "Cosine":
            omega_i = omega_for_grid(gi, Ki)
            Zi = compute_exact_scores_cosine(Xi_c, gi, omega_i)
        elif btype == "FPCA":
            n_i, m_i = Xi_c.shape
            print(
                f"[DBG classical_scalar_regression] cov={j} FPCA "
                f"K_req={Ki} n={int(Xi_c.shape[0])} m={int(Xi_c.shape[1])}"
            )
            Kmax = min(n_i, m_i)
            if Ki > Kmax:
                raise ValueError(
                    f"FPCA: K_i={Ki} exceeds min(n_i,m_i)={Kmax} for covariate j={j} "
                    f"(n_i={n_i}, m_i={m_i})."
                )
            phi_i = fpca_basis(Xi_c, gi, Ki)
            Zi = compute_numeric_scores(Xi_c, gi, phi_i)
        else:
            phi_i = evaluate_basis_family(gi, btype, Ki, omega=None, degree=deg)
            Zi = compute_numeric_scores(Xi_c, gi, phi_i)
        # --- score truncation (SVD) per covariate block ---
        if tol_by_covariate is not None:
            # index by position (0..p-1)
            j = len(Z_blocks)
            tol_j = float(tol_by_covariate.get(j, 0.0))
            Zi_red, smap = svd_reduce_scores(Zi, tol_j, tol_mode=tol_mode)
            Z_blocks.append(Zi_red)
            score_maps.append(smap)
        else:
            Z_blocks.append(Zi)
            score_maps.append(None)

    Xi_scores = np.concatenate(Z_blocks, axis=1)
    n, D = Xi_scores.shape
    G = (Xi_scores.T @ Xi_scores) / max(n, 1)
    Z = (Xi_scores.T @ yc[:, None]) / max(n, 1)

    try:
        beta = np.linalg.solve(G, Z)
        method = "solve"
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(G, Z, rcond=None)
        method = "lstsq"

    beta_red = beta.ravel()
    beta_full = beta_red.copy()

    if tol_by_covariate is not None:
        beta_full_blocks = []
        off = 0
        for j, (Ki, smap) in enumerate(zip(K_list, score_maps)):
            if smap is None:
                bj = beta_red[off:off + Ki]
                off += Ki
            else:
                rj = int(smap["r"])
                b_red = beta_red[off:off + rj]
                off += rj
                bj = expand_coefficients(b_red, smap)
            beta_full_blocks.append(np.asarray(bj).ravel())

        beta_full = np.concatenate(beta_full_blocks)

    y_hat = Xi_scores @ beta_red + y_mean
    residuals = y - y_hat
    rss = float(np.sum(residuals**2))
    tss = float(np.sum((y - y_mean)**2))
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")

    s = np.linalg.svd(G, compute_uv=False)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else np.inf

    info = {
        "p": p,
        "D": D,
        "method": method,
        "condition": cond,
        "rss": rss,
        "r2": r2,
    }
    return beta_full, info


def _build_y_basis_and_scores(Y, grid_Y, K_y, basis_y, degree_y):
    """
    Build basis for functional Y and compute scores, using cosine exact
    integrals or general trapezoidal numeric scores.
    Y is typically centered already.
    """
    Y = np.asarray(Y)
    grid_Y = np.asarray(grid_Y)
    if basis_y == "Cosine":
        omega_Y = omega_for_grid(grid_Y, K_y)
        phi_Y = evaluate_cosine_basis(grid_Y, omega_Y)
        Zeta = compute_exact_scores_cosine(Y, grid_Y, omega_Y)
    elif basis_y == "FPCA":
        # FPCA on centered Y
        n_y, m_y = Y.shape
        if K_y > min(n_y, m_y):
            raise ValueError(
                f"FPCA for Y: K_y={K_y} exceeds min(n_y,m_y)={min(n_y, m_y)}."
            )
        phi_Y = fpca_basis(Y, grid_Y, K_y)
        Zeta = compute_numeric_scores(Y, grid_Y, phi_Y)
    else:
        if basis_y == "B-spline":
            d = 3 if degree_y is None else int(degree_y)
            phi_Y = evaluate_bspline_basis(grid_Y, K_y, d)
        elif basis_y == "Polynomial":
            phi_Y = evaluate_polynomial_basis(grid_Y, K_y)
        elif basis_y == "Morlet":
            phi_Y = evaluate_morlet_basis(grid_Y, K_y)
        elif basis_y == "Sine":
            phi_Y = evaluate_sine_basis(grid_Y, K_y)
        elif basis_y == "Fourier":
            phi_Y = evaluate_fourier_basis(grid_Y, K_y)
        else:
            raise ValueError(f"Unknown Y basis type: {basis_y}")
        Zeta = compute_numeric_scores(Y, grid_Y, phi_Y)
    return phi_Y, Zeta


def classical_functional_regression(
    X_list,
    grid_X_list,
    Y,
    grid_Y,
    K_list,
    basis_list,
    degree_list,
    K_y,
    basis_y,
    degree_y,
):
    p = len(X_list)
    Xc_list = []
    for Xi in X_list:
        muX = np.mean(Xi, axis=0)
        Xc_list.append(Xi - muX[None, :])

    Y = np.asarray(Y)
    muY = np.mean(Y, axis=0)
    Yc = Y - muY[None, :]

    # Y-basis + scores
    phi_Y, Zeta = _build_y_basis_and_scores(Yc, grid_Y, K_y, basis_y, degree_y)

    # X-scores (blockwise per covariate) + store X-basis for kernel-plots
    Z_blocks = []
    phi_X_list = []
    for Xi_c, gi, Ki, btype, deg in zip(
        Xc_list, grid_X_list, K_list, basis_list, degree_list
    ):
        if btype == "Cosine":
            omega_i = omega_for_grid(gi, Ki)
            phi_i = evaluate_cosine_basis(gi, omega_i)
            Zi = compute_exact_scores_cosine(Xi_c, gi, omega_i)
        elif btype == "FPCA":
            n_i, m_i = Xi_c.shape
            if Ki > min(n_i, m_i):
                raise ValueError(
                    f"FPCA: K_i={Ki} exceeds min(n_i,m_i)={min(n_i, m_i)} for a covariate."
                )
            phi_i = fpca_basis(Xi_c, gi, Ki)
            Zi = compute_numeric_scores(Xi_c, gi, phi_i)
        else:
            phi_i = evaluate_basis_family(gi, btype, Ki, omega=None, degree=deg)
            Zi = compute_numeric_scores(Xi_c, gi, phi_i)
        Z_blocks.append(Zi)
        phi_X_list.append(phi_i)

    Xi_scores = np.concatenate(Z_blocks, axis=1)
    n, D = Xi_scores.shape
    G = (Xi_scores.T @ Xi_scores) / max(n, 1)
    Z = (Xi_scores.T @ Zeta) / max(n, 1)

    try:
        B = np.linalg.solve(G, Z)
        method = "solve"
    except np.linalg.LinAlgError:
        B, *_ = np.linalg.lstsq(G, Z, rcond=None)
        method = "lstsq"

    s = np.linalg.svd(G, compute_uv=False)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else np.inf

    # Reconstruct fitted Y (all observations)
    Yc_hat_scores = Xi_scores @ B
    Yc_hat = Yc_hat_scores @ phi_Y
    Y_hat = muY[None, :] + Yc_hat

    Y_mean_O = np.mean(Y, axis=0)
    Y_mean_hat_O = np.mean(Y_hat, axis=0)

    # beta-kernels per covariate – use the actual X-basis (even for FPCA)
    beta_kernels = []
    offset = 0
    for phi_X in phi_X_list:
        Ki = phi_X.shape[0]
        B_i = B[offset:offset+Ki, :]
        offset += Ki
        beta_i = phi_Y.T @ B_i.T @ phi_X
        beta_kernels.append(beta_i)

    info = {
        "p": p,
        "D": D,
        "K_y": K_y,
        "condition": cond,
        "method": method,
    }

    # Score-data for plots (classical: only O-environment)
    score_plots = []
    for idx, Zi in enumerate(Z_blocks):
        score_plots.append({
            "name": f"X^{idx+1}",
            "scores_O": Zi,
            "scores_A": None,
            "scores_WR": None,
        })

    Y_scores = {
        "O": Zeta,
        "A": None,
        "WR": None,
    }

    plot_data = {
        "grid_Y": grid_Y,
        "Y_mean_O": Y_mean_O,
        "Y_mean_hat_O": Y_mean_hat_O,
        "Y_mean_hat_A": None,
        "score_plots": score_plots,
        "Y_scores": Y_scores,
    }

    return B, beta_kernels, info, plot_data


# ============================================================
#  Robust / worst-risk regression
# ============================================================

def robust_scalar_worstrisk(
    X_O_list,
    grid_X_O_list,
    X_A_list,
    grid_X_A_list,
    y_O,
    y_A,
    K_list,
    basis_list,
    degree_list,
    gamma,
    tol_mode="relative",
    tol_by_covariate=None,
):
    if gamma < 0:
        raise ValueError("gamma must be >= 0.")
    
    wA = float(gamma)
    wO = 1.0 - float(gamma)

    p = len(X_O_list)
    X_O_list = [np.asarray(X) for X in X_O_list]
    X_A_list = [np.asarray(X) for X in X_A_list]
    grid_X_O_list = [np.asarray(g) for g in grid_X_O_list]
    grid_X_A_list = [np.asarray(g) for g in grid_X_A_list]

    y_O = np.asarray(y_O).ravel()
    y_A = np.asarray(y_A).ravel()

    n_O = X_O_list[0].shape[0]
    n_A = X_A_list[0].shape[0]

    mu_y_O = np.mean(y_O)
    y_O_c = y_O - mu_y_O
    y_A_c = y_A - mu_y_O

    X_Oc, X_Ac = [], []
    muX_list = []
    for XO, XA in zip(X_O_list, X_A_list):
        muX = np.mean(XO, axis=0)
        X_Oc.append(XO - muX[None, :])
        X_Ac.append(XA - muX[None, :])

    Z_O_blocks, Z_A_blocks = [], []
    score_maps = []
    for i, (XO, XA, gO, gA, Ki, btype, deg) in enumerate(zip(
        X_Oc, X_Ac, grid_X_O_list, grid_X_A_list, K_list, basis_list, degree_list
    )):

        if btype == "Cosine":
            omega_O = omega_for_grid(gO, Ki)
            omega_A = omega_for_grid(gA, Ki)
            ZO_i = compute_exact_scores_cosine(XO, gO, omega_O)
            ZA_i = compute_exact_scores_cosine(XA, gA, omega_A)
        elif btype == "FPCA":
            if not np.allclose(gO, gA):
                raise ValueError(
                    "FPCA in robust mode requires grid_X_O = grid_X_A for each covariate."
                )
            n_i, m_i = XO.shape
            if Ki > min(n_i, m_i):
                raise ValueError(
                    f"FPCA: K_i={Ki} exceeds min(n_i,m_i)={min(n_i, m_i)} for a covariate."
                )
            phi_i = fpca_basis(XO, gO, Ki)
            ZO_i = compute_numeric_scores(XO, gO, phi_i)
            ZA_i = compute_numeric_scores(XA, gO, phi_i)
        else:
            phi_O = evaluate_basis_family(gO, btype, Ki, omega=None, degree=deg)
            phi_A = evaluate_basis_family(gA, btype, Ki, omega=None, degree=deg)
            ZO_i = compute_numeric_scores(XO, gO, phi_O)
            ZA_i = compute_numeric_scores(XA, gA, phi_A)
        # --- score truncation (SVD) per covariate block ---
        if tol_by_covariate is not None:
            tol_j = float(tol_by_covariate.get(i, 0.0))
            ZO_red, smap = svd_reduce_scores(ZO_i, tol_j, tol_mode=tol_mode)
            ZA_red = apply_score_map(ZA_i, smap)
            Z_O_blocks.append(ZO_red)
            Z_A_blocks.append(ZA_red)
            score_maps.append(smap)
        else:
            Z_O_blocks.append(ZO_i)
            Z_A_blocks.append(ZA_i)
            score_maps.append(None)


    Xi_O = np.concatenate(Z_O_blocks, axis=1)
    Xi_A = np.concatenate(Z_A_blocks, axis=1)
    n_O, D = Xi_O.shape

    GO = (Xi_O.T @ Xi_O) / max(n_O, 1)
    GA = (Xi_A.T @ Xi_A) / max(n_A, 1)
    ZO = (Xi_O.T @ y_O_c[:, None]) / max(n_O, 1)
    ZA = (Xi_A.T @ y_A_c[:, None]) / max(n_A, 1)
    cond_GO = float(np.linalg.cond(GO))
    cond_GA = float(np.linalg.cond(GA))
    Gg = wA * GA + wO * GO
    Zg = wA * ZA + wO * ZO
    cond_Gg = float(np.linalg.cond(Gg))

    try:
        beta = np.linalg.solve(Gg, Zg)
        method = "solve"
    except np.linalg.LinAlgError:
        beta, *_ = np.linalg.lstsq(Gg, Zg, rcond=None)
        method = "lstsq"

    beta_red = beta.ravel()
    beta_full = beta_red.copy()

    # --- expand reduced coefficients back to original (full) basis coordinates ---
    if tol_by_covariate is not None:
        beta_full_blocks = []
        off = 0
        for Ki, smap in zip(K_list, score_maps):
            if smap is None:
                bj = beta_red[off : off + Ki]
                off += Ki
            else:
                rj = int(smap["r"])
                b_red = beta_red[off : off + rj]
                off += rj
                bj = expand_coefficients(b_red, smap)
            beta_full_blocks.append(np.asarray(bj).ravel())

        beta_full = np.concatenate(beta_full_blocks)

    # In-sample prediction in O-environment must use reduced coefficients
    y_hat_O = Xi_O @ beta_red + mu_y_O
    resid_O = y_O - y_hat_O
    rss_O = float(np.sum(resid_O**2))
    tss_O = float(np.sum((y_O - mu_y_O)**2))
    r2_O = 1.0 - rss_O / tss_O if tss_O > 0 else float("nan")

    s = np.linalg.svd(Gg, compute_uv=False)
    cond = float(s[0] / s[-1]) if s[-1] > 0 else np.inf

    info = {
        "p": p,
        "D": D,
        "gamma": gamma,
        "wA": wA,
        "wO": wO,
        "method": method,
        "condition": cond,
        "rss_O": rss_O,
        "r2_O": r2_O,
    }

    info["cond_GO"] = cond_GO
    info["cond_GA"] = cond_GA
    info["cond_Gg"] = cond_Gg
    return beta_full, info



def robust_functional_worstrisk(
    X_O_list,
    grid_X_O_list,
    X_A_list,
    grid_X_A_list,
    Y_O,
    Y_A,
    grid_Y,
    K_list,
    basis_list,
    degree_list,
    K_y,
    basis_y,
    degree_y,
    gamma,
    tol_mode="relative",
    tol_by_covariate=None,
):
    B_O_method = None
    B_A_method = None
    # ------------------------------------------------------------
    # Recall:
    #   R_WR(β_γ) := γ R_A(β_γ) + (1-γ) R_O(β_γ)
    # implying weights: wA = γ, wO = 1-γ.
    #
    # Note: for γ>1 wO becomes negative (i.e. not a convex combination).
    # This is intentional according to the model/assumptions.
    # ------------------------------------------------------------
    if gamma < 0:
        raise ValueError("gamma must be >= 0.")
    wA = float(gamma)
    wO = 1.0 - float(gamma)

    p = len(X_O_list)
    X_O_list = [np.asarray(X) for X in X_O_list]
    X_A_list = [np.asarray(X) for X in X_A_list]
    grid_X_O_list = [np.asarray(g) for g in grid_X_O_list]
    grid_X_A_list = [np.asarray(g) for g in grid_X_A_list]

    Y_O = np.asarray(Y_O)
    Y_A = np.asarray(Y_A)
    grid_Y = np.asarray(grid_Y)

    n_O = X_O_list[0].shape[0]
    n_A = X_A_list[0].shape[0]

    muY = np.mean(Y_O, axis=0)
    Y_Oc = Y_O - muY[None, :]
    Y_Ac = Y_A - muY[None, :]

    X_Oc, X_Ac = [], []
    for XO, XA in zip(X_O_list, X_A_list):
        muX = np.mean(XO, axis=0)
        X_Oc.append(XO - muX[None, :])
        X_Ac.append(XA - muX[None, :])

    # Y-scores för O och A
    if basis_y == "FPCA":
        n_y, m_y = Y_Oc.shape

        K_y_eff = int(K_y)
        K_y_cap = int(min(n_y, m_y))
        if K_y_eff > K_y_cap:
            K_y_eff = K_y_cap

        K_y = K_y_eff

        phi_Y = fpca_basis(Y_Oc, grid_Y, K_y)
        Zeta_O = compute_numeric_scores(Y_Oc, grid_Y, phi_Y)
        Zeta_A = compute_numeric_scores(Y_Ac, grid_Y, phi_Y)
    else:
        # Build φY once on O and use the same representation for A-scores
        phi_Y, Zeta_O = _build_y_basis_and_scores(
            Y_Oc, grid_Y, K_y, basis_y, degree_y
        )

        if str(basis_y).strip().lower() == "cosine":
            omega = omega_for_grid(grid_Y, int(K_y))
            Zeta_A = compute_exact_scores_cosine(Y_Ac, grid_Y, omega)
        else:
            Zeta_A = compute_numeric_scores(Y_Ac, grid_Y, phi_Y)

    # X-scores for O och A (blockwise)
    Z_O_blocks, Z_A_blocks = [], []
    score_maps = []
    phi_X_list = []
    K_eff_list = []
    for i, (XO, XA, gO, gA, Ki, btype, deg) in enumerate(zip(
        X_Oc, X_Ac, grid_X_O_list, grid_X_A_list, K_list, basis_list, degree_list
    )):
        if btype == "Cosine":
            omega_O = omega_for_grid(gO, Ki)
            omega_A = omega_for_grid(gA, Ki)
            phi_O = evaluate_cosine_basis(gO, omega_O)
            phi_A = evaluate_cosine_basis(gA, omega_A)
            ZO_i = compute_exact_scores_cosine(XO, gO, omega_O)
            ZA_i = compute_exact_scores_cosine(XA, gA, omega_A)
        elif btype == "FPCA":
            if not np.allclose(gO, gA):
                raise ValueError(
                    "FPCA in robust mode requires grid_X_O = grid_X_A for each covariate."
                )
            n_i, m_i = XO.shape
            if Ki > min(n_i, m_i):
                raise ValueError(
                    f"FPCA: K_i={Ki} exceeds min(n_i,m_i)={min(n_i, m_i)} for a covariate."
                )
            phi_O = fpca_basis(XO, gO, Ki)
            ZO_i = compute_numeric_scores(XO, gO, phi_O)
            ZA_i = compute_numeric_scores(XA, gO, phi_O)
            phi_A = phi_O  # same base, same grid
        else:
            phi_O = evaluate_basis_family(gO, btype, Ki, omega=None, degree=deg)
            phi_A = evaluate_basis_family(gA, btype, Ki, omega=None, degree=deg)
            ZO_i = compute_numeric_scores(XO, gO, phi_O)
            ZA_i = compute_numeric_scores(XA, gA, phi_A)
        # --- SVD score truncation per covariate block: fit on O, apply same map to A ---
        if tol_by_covariate is not None:
            tol_i = float(tol_by_covariate.get(i, 0.0))
            ZO_red, smap = svd_reduce_scores(ZO_i, tol_i, tol_mode=tol_mode)
            print("cov", i,
                  "K_original =", ZO_i.shape[1],
                  "r_kept =", ZO_red.shape[1],
                  "cutoff =", tol_i)
            ZA_red = apply_score_map(ZA_i, smap)
            Z_O_blocks.append(ZO_red)
            Z_A_blocks.append(ZA_red)
            score_maps.append(smap)
        else:
            Z_O_blocks.append(ZO_i)
            Z_A_blocks.append(ZA_i)
            score_maps.append(None)


        ZO_used = ZO_red if (tol_by_covariate is not None) else ZO_i

        r_eff = int(ZO_used.shape[1])
        K_eff_list.append(r_eff)

        phi_O_eff = phi_O[:r_eff, :] if (btype == "FPCA") else phi_O

        phi_X_list.append(phi_O_eff)  # Use the O-basis for kernel-plots

    Xi_O = np.concatenate(Z_O_blocks, axis=1)
    Xi_A = np.concatenate(Z_A_blocks, axis=1)
    n_O, D = Xi_O.shape

    GO = (Xi_O.T @ Xi_O) / max(n_O, 1)
    GA = (Xi_A.T @ Xi_A) / max(n_A, 1)
    ZO = (Xi_O.T @ Zeta_O) / max(n_O, 1)
    ZA = (Xi_A.T @ Zeta_A) / max(n_A, 1)

    # ------------------------------------------------------------
    # Solve observational coefficients B_O (for diagnostics)
    # ------------------------------------------------------------
    try:
        B_O = np.linalg.solve(GO, ZO)
        B_O_method = "solve"
    except np.linalg.LinAlgError:
        B_O, *_ = np.linalg.lstsq(GO, ZO, rcond=None)
        B_O_method = "lstsq"
    try:
        B_A = np.linalg.solve(GA, ZA)
        B_A_method = "solve"
    except np.linalg.LinAlgError:
        B_A, *_ = np.linalg.lstsq(GA, ZA, rcond=None)
        B_A_method = "lstsq"

    Gg = wA * GA + wO * GO
    Zg = wA * ZA + wO * ZO

    try:
        B = np.linalg.solve(Gg, Zg)
        method = "solve"
    except np.linalg.LinAlgError:
        B, *_ = np.linalg.lstsq(Gg, Zg, rcond=None)
        method = "lstsq"

    s = np.linalg.svd(Gg, compute_uv=False)
    
    cond = float(s[0] / s[-1]) if s[-1] > 0 else np.inf

    # Rebuilds "Y-hats" in the O- and A-environment
    Yc_hat_O_scores = Xi_O @ B
    Yc_hat_A_scores = Xi_A @ B
    Yc_hat_O = Yc_hat_O_scores @ phi_Y
    Yc_hat_A = Yc_hat_A_scores @ phi_Y

    Y_hat_O = muY[None, :] + Yc_hat_O
    Y_hat_A = muY[None, :] + Yc_hat_A
    print("[YHAT] max|Y_hat_O| =", float(np.max(np.abs(Y_hat_O))),
          " max|Y_hat_A| =", float(np.max(np.abs(Y_hat_A))))
    # ------------------------------------------------------------
    # If we truncated X-scores (SVD), expand B back to full K-space
    # so that beta_kernels reconstruction using phi_X (K x m) works.
    # ------------------------------------------------------------
    if tol_by_covariate is not None:
        B_red = B
        B_O_red = B_O
        B_A_red = B_A

        B_blocks = []
        B_O_blocks = []
        B_A_blocks = []

        off = 0
        for j, phi_X in enumerate(phi_X_list):
            K_full = phi_X.shape[0]
            smap = score_maps[j]

            if smap is None:
                r = K_full
                Bj = B_red[off:off+r, :]
                BjO = B_O_red[off:off+r, :]
                BjA = B_A_red[off:off+r, :]
                off += r
            else:
                V_r = smap["V_r"]          # shape (K_full, r)
                r = V_r.shape[1]
                Bj_red = B_red[off:off+r, :]
                BjO_red = B_O_red[off:off+r, :]
                BjA_red = B_A_red[off:off+r, :]
                off += r

                Bj = V_r @ Bj_red         # (K_full, Ky)
                BjO = V_r @ BjO_red
                BjA = V_r @ BjA_red

            B_blocks.append(Bj)
            B_O_blocks.append(BjO)
            B_A_blocks.append(BjA)

        B = np.vstack(B_blocks)
        B_O = np.vstack(B_O_blocks)
        B_A = np.vstack(B_A_blocks)

    Y_mean_O = np.mean(Y_O, axis=0)
    Y_mean_hat_O = np.mean(Y_hat_O, axis=0)
    Y_mean_hat_A = np.mean(Y_hat_A, axis=0)

    # beta-kernels per covariate (on O-grid)
    beta_kernels = []
    offset = 0
    for phi_X in phi_X_list:
        Ki = phi_X.shape[0]
        B_i = B[offset:offset+Ki, :]
        offset += Ki
        beta_i = phi_Y.T @ B_i.T @ phi_X
        beta_kernels.append(beta_i)
    info = {}
    # Effective X basis sizes actually used (one per covariate), needed for CV prediction
    info["K_list_eff"] = [int(phi.shape[0]) for phi in phi_X_list]
    info["phi_X_list"] = phi_X_list
    info["score_maps"] = score_maps
    # Needed for prediction/reconstruction when basis_y == "FPCA"
    info["muY"] = muY
    info["phi_Y"] = phi_Y
    info["grid_Y"] = grid_Y
    info["basis_y"] = basis_y
    info["K_y"] = int(K_y)
    # Score-data for plots:
    #   - O-scores (O-environment)
    #   - A-scores (A-environment)
    #   - "worst-risk" scores corresponding to the environment √γA,
    #     .i.e. componentwise χ^{√γ A}_k = √γ χ^A_k in distribution.
    score_plots = []
    for idx, (ZO_i, ZA_i) in enumerate(zip(Z_O_blocks, Z_A_blocks)):
        ZO_i = np.asarray(ZO_i)
        ZA_i = np.asarray(ZA_i)

        if gamma == 0.0:
            # χ^{0·A}_k = 0 according to the theory; we set WR-scores to be a zero matrix with the same shape as A-scores.
            Z_WR_i = np.zeros_like(ZA_i)
        else:
            Z_WR_i = np.sqrt(gamma) * ZA_i

        score_plots.append({
            "name": f"X^{idx+1}",
            "scores_O": ZO_i,
            "scores_A": ZA_i,
            "scores_WR": Z_WR_i,
        })

    # Y-scores (if Y is also projected in a basis)
    Zeta_O = np.asarray(Zeta_O)
    Zeta_A = np.asarray(Zeta_A)

    if gamma == 0.0:
        Zeta_WR = np.zeros_like(Zeta_A)
    else:
        Zeta_WR = np.sqrt(gamma) * Zeta_A

    Y_scores = {
        "O": Zeta_O,
        "A": Zeta_A,
        "WR": Zeta_WR,
    }

    plot_data = {
        "grid_Y": grid_Y,
        "Y_mean_O": Y_mean_O,
        "Y_mean_hat_O": Y_mean_hat_O,
        "Y_mean_hat_A": Y_mean_hat_A,
        "score_plots": score_plots,
        "Y_scores": Y_scores,
        "phi_X_list": phi_X_list,
        "score_maps": score_maps,
        "K_eff_list": K_eff_list,
    }
    # ===============================================================
    #  CROSS-ENVIRONMENT DIAGNOSTICS: B_O, Delta_B, energy per component
    # ===============================================================

    # ------------------------------------------------------------
    # Ensure B, B_O, B_A are all in FULL X-coordinates (sum K_j)
    # before taking differences / building diagnostics.
    # If any are still reduced (sum r_j), expand blockwise via V_r.
    # ------------------------------------------------------------
    # Ensure B, B_O, B_A are all in full X-coordinates (sum K_i).
    # If truncation reduced any blocks, expand them back via the per-covariate maps.
    if tol_by_covariate is not None:
        # Total K = sum over covariates of the ORIGINAL basis sizes (phi_X_list holds original basis matrices)
        K_total = int(sum(phi.shape[0] for phi in phi_X_list))

        def _expand_B_to_full(Bmat, which_name):
            """
            Expand Bmat from reduced X-score coordinates back to full X-score coordinates,
            keeping Y-side dimension unchanged.

            Expected shapes:
              - Full:    (K_total, K_y)
              - Reduced: (sum r_i, K_y)
            """
            if Bmat.shape[0] == K_total:
                return Bmat  # already full

            # We must expand row-blockwise using score_maps (one per covariate),
            # and then stack the expanded blocks vertically.
            expanded_blocks = []
            row_start = 0

            for i, smap in enumerate(score_maps):
                # Original K_i
                K_i = int(phi_X_list[i].shape[0])

                if smap is None:
                    # Not reduced: rows are already K_i
                    block = Bmat[row_start:row_start + K_i, :]
                    if block.shape[0] != K_i:
                        raise ValueError(
                            f"[{which_name}] expected {K_i} rows for cov {i}, got {block.shape[0]}"
                        )
                    expanded_blocks.append(block)
                    row_start += K_i
                else:
                    # Reduced: rows are r_i, expand to K_i
                    V_r = smap["V_r"]              # (K_i, r_i)
                    r_i = int(V_r.shape[1])

                    block_red = Bmat[row_start:row_start + r_i, :]
                    if block_red.shape[0] != r_i:
                        raise ValueError(
                            f"[{which_name}] expected {r_i} rows for cov {i}, got {block_red.shape[0]}"
                        )

                    block_full = V_r @ block_red   # (K_i, K_y)
                    expanded_blocks.append(block_full)
                    row_start += r_i

            if row_start != Bmat.shape[0]:
                raise ValueError(
                    f"[{which_name}] row accounting mismatch: consumed {row_start} rows but B has {Bmat.shape[0]}"
                )

            return np.vstack(expanded_blocks)

        B   = _expand_B_to_full(B,   "B")
        B_O = _expand_B_to_full(B_O, "B_O")
        B_A = _expand_B_to_full(B_A, "B_A")


    # 2. Difference = WR - O  (shape: (D, K_Y))
    Delta_B = B - B_O

    # 3. Energy per basis row: ||Delta_B_j||^2
    #    (One row corresponds to a specific X_{i,k}-basisfunction.)
    row_energy = np.sum(Delta_B**2, axis=1)  # shape (D,)

    # 4. Aggregate energy per covariate i
    covariate_energies = []
    component_energies = []   # list of 1D arrays
    offset = 0
    for Ki in K_list:
        sl = slice(offset, offset + Ki)
        e_i = row_energy[sl]
        component_energies.append(e_i)
        covariate_energies.append(float(np.sum(e_i)))
        offset += Ki

    total_energy = float(np.sum(row_energy))
    print("[BMAX] max|B_O|=", float(np.max(np.abs(B_O))),
          " max|B_A|=", float(np.max(np.abs(B_A))),
          " max|B_WR|=", float(np.max(np.abs(B))))

    print("[BNORM] ||B_O||F=", float(np.linalg.norm(B_O)),
          " ||B_A||F=", float(np.linalg.norm(B_A)),
          " ||B_WR||F=", float(np.linalg.norm(B)))
    # 5. Store in info-block for GUI diagnostics
    info["cross_env"] = {
        "B_O": B_O,
        "B_A": B_A,
        "B_WR": B,
        "Delta_B": Delta_B,
        "row_energy": row_energy,
        "covariate_energies": covariate_energies,
        "component_energies": component_energies,
        "total_energy": total_energy,
        "B_O_method": B_O_method,
        "B_A_method": B_A_method,
    }
# ------------------------------------------------------------
# Cross-environment beta diagnostics (required by GUI)
# ------------------------------------------------------------
    if "cross_env" not in info:
        info["cross_env"] = {
            "B_O": B_O,
            "B_A": B_A,
            "B_WR": B,
            "B_O_method": B_O_method,
            "B_A_method": B_A_method,
        }
    return B, beta_kernels, info, plot_data


# ============================================================
#  Robust functional: risk-vs-gamma plots (fixed KX)
#  Self-contained utilities:
#    - precompute γ-oberoende objekt (samma pipeline som robust-fit)
#    - solve B_gamma via (1-γ)O + γA moments, SVD-pinv policy
#    - evaluate IMSE on O and A after reconstruction
#    - sweep over gamma_grid
# ============================================================

def robust_functional_precompute_fixedKx(
    X_O_list,
    grid_X_O_list,
    X_A_list,
    grid_X_A_list,
    Y_O,
    Y_A,
    grid_Y,
    K_list,
    basis_list,
    degree_list,
    K_y,
    basis_y,
    degree_y,
    tol_mode="relative",
    tol_by_covariate=None,
):
    """
    Precompute γ-oberoende objekt för robust functional γ-sweep (fixed Kx).

    Viktigt:
      - Centering fit:as på O och appliceras på A (både X och Y).
      - Y-basis phi_Y byggs EN gång på O och används för både O och A.
      - X-score-trunkering (tol_by_covariate) hanteras som i robust-fit:
            fit score_map på O, applicera på A.
      - Moments normaliseras med 1/n separat i O och A.

    Returnerar rep-dict.
    """
    import numpy as np

    p = len(X_O_list)
    X_O_list = [np.asarray(X) for X in X_O_list]
    X_A_list = [np.asarray(X) for X in X_A_list]
    grid_X_O_list = [np.asarray(g) for g in grid_X_O_list]
    grid_X_A_list = [np.asarray(g) for g in grid_X_A_list]

    Y_O = np.asarray(Y_O)
    Y_A = np.asarray(Y_A)
    grid_Y = np.asarray(grid_Y)

    n_O = int(X_O_list[0].shape[0])
    n_A = int(X_A_list[0].shape[0])

    # ---------- Centering: fit means on O ----------
    muY = np.mean(Y_O, axis=0)
    Y_Oc = Y_O - muY[None, :]
    Y_Ac = Y_A - muY[None, :]

    X_Oc, X_Ac = [], []
    muX_list = []
    for XO, XA in zip(X_O_list, X_A_list):
        muX = np.mean(XO, axis=0)
        muX_list.append(muX)
        X_Oc.append(XO - muX[None, :])
        X_Ac.append(XA - muX[None, :])

    # ---------- Y basis + scores (phi_Y built once on O) ----------
    basis_y_str = str(basis_y).strip()

    if basis_y_str == "FPCA":
        n_y, m_y = Y_Oc.shape
        K_y_eff = int(K_y)
        K_y_cap = int(min(n_y, m_y))
        if K_y_eff > K_y_cap:
            K_y_eff = K_y_cap
        K_y = K_y_eff

        phi_Y = fpca_basis(Y_Oc, grid_Y, int(K_y))
        Zeta_O = compute_numeric_scores(Y_Oc, grid_Y, phi_Y)
        Zeta_A = compute_numeric_scores(Y_Ac, grid_Y, phi_Y)
    elif basis_y_str == "Cosine":
        omega_Y = omega_for_grid(grid_Y, int(K_y))
        phi_Y = evaluate_cosine_basis(grid_Y, omega_Y)
        Zeta_O = compute_exact_scores_cosine(Y_Oc, grid_Y, omega_Y)
        Zeta_A = compute_exact_scores_cosine(Y_Ac, grid_Y, omega_Y)
    else:
        # Non-data-dependent bases (as currently implemented)
        phi_Y = evaluate_basis_family(grid_Y, basis_y_str, int(K_y), omega=None, degree=degree_y)
        Zeta_O = compute_numeric_scores(Y_Oc, grid_Y, phi_Y)
        Zeta_A = compute_numeric_scores(Y_Ac, grid_Y, phi_Y)

    # ---------- X scores, blockwise, with optional truncation ----------
    Z_O_blocks, Z_A_blocks = [], []
    score_maps = []
    K_eff_list = []

    for i, (XO, XA, gO, gA, Ki, btype, deg) in enumerate(zip(
        X_Oc, X_Ac, grid_X_O_list, grid_X_A_list, K_list, basis_list, degree_list
    )):
        btype_str = str(btype).strip()
        Ki = int(Ki)

        if btype_str == "Cosine":
            omega_O = omega_for_grid(gO, Ki)
            omega_A = omega_for_grid(gA, Ki)
            ZO_i = compute_exact_scores_cosine(XO, gO, omega_O)
            ZA_i = compute_exact_scores_cosine(XA, gA, omega_A)

        elif btype_str == "FPCA":
            if not np.allclose(gO, gA):
                raise ValueError("FPCA in robust γ-sweep requires grid_X_O == grid_X_A for that covariate.")
            n_i, m_i = XO.shape
            if Ki > min(n_i, m_i):
                raise ValueError(f"FPCA: K_i={Ki} exceeds min(n_i,m_i)={min(n_i,m_i)} for a covariate.")
            phi_O = fpca_basis(XO, gO, Ki)
            ZO_i = compute_numeric_scores(XO, gO, phi_O)
            ZA_i = compute_numeric_scores(XA, gO, phi_O)

        else:
            phi_O = evaluate_basis_family(gO, btype_str, Ki, omega=None, degree=deg)
            phi_A = evaluate_basis_family(gA, btype_str, Ki, omega=None, degree=deg)
            ZO_i = compute_numeric_scores(XO, gO, phi_O)
            ZA_i = compute_numeric_scores(XA, gA, phi_A)

        if tol_by_covariate is not None:
            tol_i = float(tol_by_covariate.get(i, 0.0))
            ZO_red, smap = svd_reduce_scores(ZO_i, tol_i, tol_mode=tol_mode)
            ZA_red = apply_score_map(ZA_i, smap)
            Z_O_blocks.append(ZO_red)
            Z_A_blocks.append(ZA_red)
            score_maps.append(smap)
            K_eff_list.append(int(ZO_red.shape[1]))
        else:
            Z_O_blocks.append(ZO_i)
            Z_A_blocks.append(ZA_i)
            score_maps.append(None)
            K_eff_list.append(int(ZO_i.shape[1]))

    Xi_O = np.concatenate(Z_O_blocks, axis=1)
    Xi_A = np.concatenate(Z_A_blocks, axis=1)

    # ---------- Moments with 1/n normalization separately ----------
    GO = (Xi_O.T @ Xi_O) / max(n_O, 1)
    GA = (Xi_A.T @ Xi_A) / max(n_A, 1)
    ZO = (Xi_O.T @ Zeta_O) / max(n_O, 1)  # cross moment
    ZA = (Xi_A.T @ Zeta_A) / max(n_A, 1)

    rep = {
        "Xi_O": Xi_O,
        "Xi_A": Xi_A,
        "Zeta_O": Zeta_O,
        "Zeta_A": Zeta_A,
        "GO": GO,
        "GA": GA,
        "ZO": ZO,
        "ZA": ZA,
        "muY": muY,
        "phi_Y": phi_Y,
        "grid_Y": grid_Y,
        "Y_O": Y_O,
        "Y_A": Y_A,
        "n_O": n_O,
        "n_A": n_A,
        "K_y": int(K_y),
        "basis_y": basis_y_str,
        "K_eff_list": K_eff_list,
        "score_maps": score_maps,
        "tol_by_covariate": tol_by_covariate,
        "tol_mode": tol_mode,
        "muX_list": muX_list,
        "p": int(p),
    }
    return rep


def robust_solve_B_from_moments(rep, gamma, ridge=0.0, pinv_rcond=1e-12):
    """
    Solver-policy: ALWAYS SVD-pinv.

    Using ENHETLIG γ-semantik:
      Gγ = (1-γ) GO + γ GA
      Zγ = (1-γ) ZO + γ ZA

    Ridge: Gγ + ridge I (optional).
    """
    import numpy as np

    gamma = float(gamma)
    if gamma < 0:
        raise ValueError("gamma must be >= 0.")

    wA = gamma
    wO = 1.0 - gamma

    GO = np.asarray(rep["GO"])
    GA = np.asarray(rep["GA"])
    ZO = np.asarray(rep["ZO"])
    ZA = np.asarray(rep["ZA"])

    Gg = wO * GO + wA * GA
    Zg = wO * ZO + wA * ZA

    D = int(Gg.shape[0])
    ridge = float(ridge) if ridge is not None else 0.0
    if ridge > 0.0:
        Gg = Gg + ridge * np.eye(D)

    diag = {
        "gamma": gamma,
        "wA": wA,
        "wO": wO,
        "ridge": ridge,
        "method": "pinv",
        "pinv_rcond": float(pinv_rcond),
        "rank": None,
        "num_small_sv": None,
        "cond": None,
        "sv_min": None,
        "sv_max": None,
    }

    # SVD diagnostics
    try:
        s = np.linalg.svd(Gg, compute_uv=False)
        if s.size > 0:
            sv_max = float(s[0])
            cutoff = float(pinv_rcond) * sv_max
            rank = int(np.sum(s > cutoff))
            num_small = int(np.sum(s <= cutoff))
            sv_min = float(s[-1])

            diag["sv_max"] = sv_max
            diag["sv_min"] = sv_min
            diag["rank"] = rank
            diag["num_small_sv"] = num_small
            diag["cond"] = float(sv_max / sv_min) if sv_min > 0 else np.inf
        else:
            diag["sv_max"] = 0.0
            diag["sv_min"] = 0.0
            diag["rank"] = 0
            diag["num_small_sv"] = 0
            diag["cond"] = np.inf
    except Exception:
        pass

    B = np.linalg.pinv(Gg, rcond=float(pinv_rcond)) @ Zg
    return B, diag


def robust_imse_eval_from_B(rep, B):
    """
    Evaluate IMSE on O and A after reconstructing curves from scores:
      Y_hat_E = muY + (Xi_E @ B) @ phi_Y
    """
    import numpy as np

    Xi_O = np.asarray(rep["Xi_O"])
    Xi_A = np.asarray(rep["Xi_A"])
    muY = np.asarray(rep["muY"])
    phi_Y = np.asarray(rep["phi_Y"])
    grid_Y = np.asarray(rep["grid_Y"])

    Y_O = np.asarray(rep["Y_O"])
    Y_A = np.asarray(rep["Y_A"])

    C_hat_O = Xi_O @ np.asarray(B)
    C_hat_A = Xi_A @ np.asarray(B)

    Y_hat_O = muY[None, :] + (C_hat_O @ phi_Y)
    Y_hat_A = muY[None, :] + (C_hat_A @ phi_Y)

    imse_O = float(compute_metrics_functional(Y_O, Y_hat_O, grid_Y)["imse"])
    imse_A = float(compute_metrics_functional(Y_A, Y_hat_A, grid_Y)["imse"])
    return imse_O, imse_A


def robust_functional_gamma_sweep_fixedKx(rep, gamma_grid, ridge=0.0, pinv_rcond=1e-12):
    """
    Sweep gamma_grid:
      - compute B_gamma via moments
      - compute IMSE_O(gamma), IMSE_A(gamma)
      - compute J_IMSE(gamma) = (1-γ) IMSE_O + γ IMSE_A
    """
    import numpy as np

    gamma_grid = np.asarray(gamma_grid, dtype=float).ravel()

    imse_O_list = []
    imse_A_list = []
    J_list = []
    diag_list = []

    for g in gamma_grid:
        B, diag = robust_solve_B_from_moments(
            rep,
            float(g),
            ridge=float(ridge) if ridge is not None else 0.0,
            pinv_rcond=float(pinv_rcond),
        )
        imse_O, imse_A = robust_imse_eval_from_B(rep, B)
        J = (1.0 - float(g)) * float(imse_O) + float(g) * float(imse_A)

        imse_O_list.append(float(imse_O))
        imse_A_list.append(float(imse_A))
        J_list.append(float(J))
        diag_list.append(diag)

    return {
        "gamma": gamma_grid,
        "imse_O": np.asarray(imse_O_list, dtype=float),
        "imse_A": np.asarray(imse_A_list, dtype=float),
        "J_imse": np.asarray(J_list, dtype=float),
        "diag_list": diag_list,
    }

def _cols_for_Kx_from_caps(Kx, caps):
    """
    Given requested Kx and per-covariate caps, return:
      - K_list (effective per-covariate K used in design)
      - cols (list of column indices to keep from full Xi)
    Columns are assumed concatenated as [cov1-block | cov2-block | ...].
    """
    import numpy as np

    Kx = int(Kx)
    caps = [int(c) for c in caps]

    K_list = [int(min(Kx, c)) for c in caps]

    cols = []
    offset = 0
    for Kj, capj in zip(K_list, caps):
        if Kj > 0:
            cols.extend(range(offset, offset + Kj))
        offset += int(capj)
    return K_list, np.asarray(cols, dtype=int)


def _score_loss_from_moments(*, G_val, Z_val, C_val, B):
    """
    Mean squared score-loss:
        ||Xi B - Zeta||_F^2 / n
    given moments:
        G = Xi^T Xi / n,  Z = Xi^T Zeta / n,  C = Zeta^T Zeta / n.
    """
    import numpy as np

    B = np.asarray(B, dtype=float)
    G_val = np.asarray(G_val, dtype=float)
    Z_val = np.asarray(Z_val, dtype=float)
    C_val = np.asarray(C_val, dtype=float)

    BtGB = float(np.sum(B * (G_val @ B)))
    BtZ  = float(np.sum(B * Z_val))
    trC  = float(np.trace(C_val))
    return BtGB - 2.0 * BtZ + trC


def _build_fold_rep_fullKxmax_functional_robust(
    *,
    X_O_list, grid_X_O_list,
    X_A_list, grid_X_A_list,
    Y_O, Y_A, grid_Y,
    basis_list, degree_list,
    Kx_max,
    K_y, basis_y, degree_y,
    tr_O_idx, va_O_idx,
    tr_A_idx, va_A_idx,
):
    """
    Build a fold-representation that is:
      - Kx-independent via slicing columns from a full Kx_max design,
      - gamma-independent (moments stored separately for O/A, train/val),
      - consistent with robust semantics:
          * X and Y centered on O-train and applied to A,
          * Y-basis built from O-train,
          * FPCA X-basis built from O-train and applied to A (requires equal grids O/A per cov).
    Returns dict with:
      - caps: per-cov cap used in full Xi blocks (<=Kx_max and FPCA-feasible)
      - train moments full: GO_tr_full, GA_tr_full, ZO_tr_full, ZA_tr_full
      - val moments full:   G_O_va_full, G_A_va_full, Z_O_va_full, Z_A_va_full, C_O_va, C_A_va
    """
    import numpy as np

    p = len(X_O_list)
    Kx_max = int(Kx_max)

    # --- subset ---
    X_O_tr = _subset_X_list(X_O_list, tr_O_idx)
    X_O_va = _subset_X_list(X_O_list, va_O_idx)
    X_A_tr = _subset_X_list(X_A_list, tr_A_idx)
    X_A_va = _subset_X_list(X_A_list, va_A_idx)

    Y_O_tr = _subset_rows(Y_O, tr_O_idx)
    Y_O_va = _subset_rows(Y_O, va_O_idx)
    Y_A_tr = _subset_rows(Y_A, tr_A_idx)
    Y_A_va = _subset_rows(Y_A, va_A_idx)

    # --- center X on O-train (apply to all) ---
    muX_list = [np.mean(np.asarray(X_O_tr[j], dtype=float), axis=0) for j in range(p)]

    def _center_X_list(X_list):
        out = []
        for j in range(p):
            Xj = np.asarray(X_list[j], dtype=float)
            out.append(Xj - muX_list[j][None, :])
        return out

    X_O_tr_c = _center_X_list(X_O_tr)
    X_O_va_c = _center_X_list(X_O_va)
    X_A_tr_c = _center_X_list(X_A_tr)
    X_A_va_c = _center_X_list(X_A_va)

    # --- center Y on O-train (apply to all) ---
    muY = np.mean(np.asarray(Y_O_tr, dtype=float), axis=0)
    Y_O_tr_c = np.asarray(Y_O_tr, dtype=float) - muY[None, :]
    Y_O_va_c = np.asarray(Y_O_va, dtype=float) - muY[None, :]
    Y_A_tr_c = np.asarray(Y_A_tr, dtype=float) - muY[None, :]
    Y_A_va_c = np.asarray(Y_A_va, dtype=float) - muY[None, :]

    grid_Y = np.asarray(grid_Y, dtype=float).ravel()

    # --- Y basis + scores: depends on fold only (NOT on Kx) ---
    # Use same conventions as robust_functional_worstrisk / precompute:
    if str(basis_y).strip().lower() == "fpca":
        # FPCA on O-train only
        n_y, m_y = Y_O_tr_c.shape
        Ky_eff = int(min(int(K_y), int(min(n_y, m_y))))
        phi_Y = fpca_basis(Y_O_tr_c, grid_Y, Ky_eff)
        Zeta_O_tr = compute_numeric_scores(Y_O_tr_c, grid_Y, phi_Y)
        Zeta_A_tr = compute_numeric_scores(Y_A_tr_c, grid_Y, phi_Y)
        Zeta_O_va = compute_numeric_scores(Y_O_va_c, grid_Y, phi_Y)
        Zeta_A_va = compute_numeric_scores(Y_A_va_c, grid_Y, phi_Y)
    else:
        # Build basis/scores on O-train
        phi_Y, Zeta_O_tr = _build_y_basis_and_scores(
            Y_O_tr_c, grid_Y, int(K_y), str(basis_y), degree_y
        )
        # A-scores: exact cosine if cosine, else numeric
        if str(basis_y).strip().lower() == "cosine":
            omega = omega_for_grid(grid_Y, int(K_y))
            Zeta_A_tr = compute_exact_scores_cosine(Y_A_tr_c, grid_Y, omega)
            Zeta_O_va = compute_exact_scores_cosine(Y_O_va_c, grid_Y, omega)
            Zeta_A_va = compute_exact_scores_cosine(Y_A_va_c, grid_Y, omega)
        else:
            Zeta_A_tr = compute_numeric_scores(Y_A_tr_c, grid_Y, phi_Y)
            Zeta_O_va = compute_numeric_scores(Y_O_va_c, grid_Y, phi_Y)
            Zeta_A_va = compute_numeric_scores(Y_A_va_c, grid_Y, phi_Y)

    # C terms for val-loss (mean form)
    nO_va = max(1, int(Zeta_O_va.shape[0]))
    nA_va = max(1, int(Zeta_A_va.shape[0]))
    C_O_va = (Zeta_O_va.T @ Zeta_O_va) / nO_va
    C_A_va = (Zeta_A_va.T @ Zeta_A_va) / nA_va

    # --- X bases + scores up to Kx_max (fold-only build) ---
    # caps[j] may be < Kx_max for FPCA feasibility in this fold
    caps = []
    Xi_O_tr_blocks, Xi_A_tr_blocks = [], []
    Xi_O_va_blocks, Xi_A_va_blocks = [], []

    n_tr_O_fold = int(np.asarray(X_O_tr_c[0]).shape[0]) if p > 0 else 0
    n_tr_A_fold = int(np.asarray(X_A_tr_c[0]).shape[0]) if p > 0 else 0

    for j in range(p):
        btype = str(basis_list[j]).strip()
        deg = degree_list[j] if degree_list is not None else None

        gO = np.asarray(grid_X_O_list[j], dtype=float).ravel()
        gA = np.asarray(grid_X_A_list[j], dtype=float).ravel()

        cap_j = int(Kx_max)
        if btype.lower() == "fpca":
            # Must be feasible in BOTH envs; FPCA fitted on O-train.
            if gO.size != gA.size or (not np.allclose(gO, gA)):
                raise ValueError("CV fold rep: FPCA requires grid_X_O == grid_X_A for that covariate.")
            m = int(gO.size)
            cap_j = int(min(cap_j, n_tr_O_fold, m, n_tr_A_fold, m))
            cap_j = max(1, cap_j)
            _eigvals, eigfuncs, _scores = fpca(np.asarray(X_O_tr_c[j], dtype=float), gO)
            phi_O_full = np.asarray(eigfuncs[:cap_j, :], dtype=float)
            phi_A_full = phi_O_full
        else:
            # build basis directly up to cap_j=Kx_max
            phi_O_full = evaluate_basis_family(gO, btype, cap_j, omega=None, degree=deg)
            phi_A_full = evaluate_basis_family(gA, btype, cap_j, omega=None, degree=deg)

        caps.append(int(cap_j))

        Xi_O_tr_blocks.append(compute_numeric_scores(np.asarray(X_O_tr_c[j], dtype=float), gO, phi_O_full))
        Xi_A_tr_blocks.append(compute_numeric_scores(np.asarray(X_A_tr_c[j], dtype=float), gA, phi_A_full))
        Xi_O_va_blocks.append(compute_numeric_scores(np.asarray(X_O_va_c[j], dtype=float), gO, phi_O_full))
        Xi_A_va_blocks.append(compute_numeric_scores(np.asarray(X_A_va_c[j], dtype=float), gA, phi_A_full))

    # Concatenate full designs
    Xi_O_tr_full = np.concatenate(Xi_O_tr_blocks, axis=1) if p > 0 else np.zeros((Y_O_tr.shape[0], 0))
    Xi_A_tr_full = np.concatenate(Xi_A_tr_blocks, axis=1) if p > 0 else np.zeros((Y_A_tr.shape[0], 0))
    Xi_O_va_full = np.concatenate(Xi_O_va_blocks, axis=1) if p > 0 else np.zeros((Y_O_va.shape[0], 0))
    Xi_A_va_full = np.concatenate(Xi_A_va_blocks, axis=1) if p > 0 else np.zeros((Y_A_va.shape[0], 0))

    # Train moments full
    nO_tr = max(1, int(Xi_O_tr_full.shape[0]))
    nA_tr = max(1, int(Xi_A_tr_full.shape[0]))

    GO_tr_full = (Xi_O_tr_full.T @ Xi_O_tr_full) / nO_tr
    GA_tr_full = (Xi_A_tr_full.T @ Xi_A_tr_full) / nA_tr
    ZO_tr_full = (Xi_O_tr_full.T @ Zeta_O_tr) / nO_tr
    ZA_tr_full = (Xi_A_tr_full.T @ Zeta_A_tr) / nA_tr

    # Val moments full
    nO_va2 = max(1, int(Xi_O_va_full.shape[0]))
    nA_va2 = max(1, int(Xi_A_va_full.shape[0]))

    G_O_va_full = (Xi_O_va_full.T @ Xi_O_va_full) / nO_va2
    G_A_va_full = (Xi_A_va_full.T @ Xi_A_va_full) / nA_va2
    Z_O_va_full = (Xi_O_va_full.T @ Zeta_O_va) / nO_va2
    Z_A_va_full = (Xi_A_va_full.T @ Zeta_A_va) / nA_va2

    return {
        "caps": [int(c) for c in caps],
        "GO_tr_full": GO_tr_full,
        "GA_tr_full": GA_tr_full,
        "ZO_tr_full": ZO_tr_full,
        "ZA_tr_full": ZA_tr_full,
        "G_O_va_full": G_O_va_full,
        "G_A_va_full": G_A_va_full,
        "Z_O_va_full": Z_O_va_full,
        "Z_A_va_full": Z_A_va_full,
        "C_O_va": C_O_va,
        "C_A_va": C_A_va,
    }

def robust_functional_gamma_sweep_cv_selected_Kx(
    *,
    X_O_list,
    grid_X_O_list,
    X_A_list,
    grid_X_A_list,
    Y_O,
    Y_A,
    grid_Y,
    basis_list,
    degree_list,
    K_y,
    basis_y,
    degree_y,
    gamma_grid,
    F,
    shuffle,
    seed,
    stratify_by_environment,
    # match cv_select_Kx_regression signature (all optional there)
    alpha_sample=0.5,
    Kx_max_grid=None,
    Kx_max_sample=None,
    # score-truncation controls forwarded to final precompute (NOT used in CV)
    tol_mode=None,
    tol_by_covariate=None,
    # numerical controls forwarded to robust solve
    ridge=0.0,
    pinv_rcond=1e-12,
):
    """
    Optimized gamma sweep where Kx is CV-selected for each gamma WITHOUT
    rebuilding scores per gamma and WITHOUT rebuilding Y/centering per Kx.

    Using semantics:
      - wO = 1-gamma, wA = gamma, NO renormalization (gamma>1 allowed => wO<0).
      - O and A are separate samples; folds built separately per environment.
      - CV loss is SCORE-LOSS (moment form). IMSE used only for plotting/return arrays.

    Returns dict with arrays gamma, Kx_star, imse_O, imse_A, J_imse, diag_list, cv_log_list.
    """
    import numpy as np

    gamma_grid = np.asarray(gamma_grid, dtype=float).ravel()
    if gamma_grid.size == 0:
        raise ValueError("robust_functional_gamma_sweep_cv_selected_Kx: gamma_grid is empty.")
    if np.any(gamma_grid < 0):
        raise ValueError("robust_functional_gamma_sweep_cv_selected_Kx: gamma_grid must be >= 0.")

    p = len(X_O_list)
    if p <= 0:
        raise ValueError("robust_functional_gamma_sweep_cv_selected_Kx: need at least one covariate.")

    n_O = int(np.asarray(X_O_list[0]).shape[0])
    n_A = int(np.asarray(X_A_list[0]).shape[0])

    F = int(F)
    if F < 2:
        raise ValueError("robust_functional_gamma_sweep_cv_selected_Kx: F must be >= 2.")
    if F > n_O or F > n_A:
        raise ValueError("robust_functional_gamma_sweep_cv_selected_Kx: F must be <= min(n_O, n_A).")

    # ------------------------------------------------------------
    # Build Kx candidate grid: same philosophy as cv_select_Kx_regression
    # but CV itself is implemented here in moment-separable form.
    # ------------------------------------------------------------
    if Kx_max_grid is None:
        grid_caps = []
        for j in range(p):
            gj = np.asarray(grid_X_O_list[j], dtype=float).ravel()
            grid_caps.append(int(gj.size))
        Kx_max_grid_eff = int(min(grid_caps))
    else:
        Kx_max_grid_eff = int(Kx_max_grid)

    if Kx_max_sample is None:
        n_min = min(n_O, n_A)
        alpha = float(alpha_sample)
        if not (0.0 < alpha <= 1.0):
            raise ValueError("robust_functional_gamma_sweep_cv_selected_Kx: alpha_sample must be in (0,1].")
        Kx_max_sample_eff = int(np.floor(alpha * n_min / max(1, p)))
    else:
        Kx_max_sample_eff = int(Kx_max_sample)

    # Conservative FPCA cap based on smallest possible training fold
    Kx_max_fpca_eff = None
    if any(str(b).strip().lower() == "fpca" for b in basis_list):
        n_min_env = min(n_O, n_A)
        n_train_min = int(n_min_env - int(np.ceil(n_min_env / float(F))))
        n_train_min = max(1, n_train_min)
        fpca_caps = []
        for j in range(p):
            if str(basis_list[j]).strip().lower() == "fpca":
                m_j = int(np.asarray(grid_X_O_list[j], dtype=float).ravel().size)
                fpca_caps.append(int(min(n_train_min, m_j)))
        if len(fpca_caps) > 0:
            Kx_max_fpca_eff = int(max(1, min(fpca_caps)))

    if Kx_max_fpca_eff is None:
        Kx_max = int(max(1, min(Kx_max_grid_eff, Kx_max_sample_eff)))
    else:
        Kx_max = int(max(1, min(Kx_max_grid_eff, Kx_max_sample_eff, int(Kx_max_fpca_eff))))

    Kx_values = list(range(1, Kx_max + 1))

    # ------------------------------------------------------------
    # Build folds ONCE (separate per environment)
    # ------------------------------------------------------------
    if bool(stratify_by_environment):
        folds_O, folds_A = make_stratified_folds(n_O, n_A, F, shuffle=bool(shuffle), seed=int(seed))
    else:
        folds_O = make_folds(n_O, F, shuffle=bool(shuffle), seed=int(seed))
        folds_A = make_folds(n_A, F, shuffle=bool(shuffle), seed=int(seed) + 1000003)

    # Hard FPCA cap using ACTUAL per-fold training sizes (avoid edge cases)
    fpca_idx = [j for j in range(p) if str(basis_list[j]).strip().lower() == "fpca"]
    if len(fpca_idx) > 0:
        fold_caps = []
        for f in range(F):
            n_tr_O = int(n_O - int(np.asarray(folds_O[f]).size))
            n_tr_A = int(n_A - int(np.asarray(folds_A[f]).size))
            cap_f = None
            for j in fpca_idx:
                mO = int(np.asarray(grid_X_O_list[j], dtype=float).ravel().size)
                mA = int(np.asarray(grid_X_A_list[j], dtype=float).ravel().size)
                cap_j = int(min(n_tr_O, mO, n_tr_A, mA))
                cap_f = cap_j if cap_f is None else min(cap_f, cap_j)
            fold_caps.append(int(cap_f if cap_f is not None else 1))
        Kx_max_fold_fpca = int(max(1, min(fold_caps)))
        Kx_max = int(max(1, min(int(Kx_max), int(Kx_max_fold_fpca))))
        Kx_values = list(range(1, Kx_max + 1))

    # ------------------------------------------------------------
    # 1) Precompute fold reps ONCE per fold at full Kx_max, including:
    #    - Y scores/moments (Kx-independent)
    #    - X centering (Kx-independent)
    #    - X scores/moments at full Kx_max (slice later per Kx)
    # ------------------------------------------------------------
    fold_reps = []
    for f in range(F):
        va_O = np.asarray(folds_O[f], dtype=int)
        tr_O = _complement_idx(n_O, va_O)
        va_A = np.asarray(folds_A[f], dtype=int)
        tr_A = _complement_idx(n_A, va_A)

        rep_full = _build_fold_rep_fullKxmax_functional_robust(
            X_O_list=X_O_list, grid_X_O_list=grid_X_O_list,
            X_A_list=X_A_list, grid_X_A_list=grid_X_A_list,
            Y_O=Y_O, Y_A=Y_A, grid_Y=grid_Y,
            basis_list=basis_list, degree_list=degree_list,
            Kx_max=int(Kx_max),
            K_y=K_y, basis_y=basis_y, degree_y=degree_y,
            tr_O_idx=tr_O, va_O_idx=va_O,
            tr_A_idx=tr_A, va_A_idx=va_A,
        )
        fold_reps.append(rep_full)

    # ------------------------------------------------------------
    # 2) Moment-separable CV for ALL gammas and ALL Kx via slicing
    # ------------------------------------------------------------
    cv_scores = np.zeros((len(Kx_values), len(gamma_grid)), dtype=float)

    for ki, Kx in enumerate(Kx_values):
        # For each fold, precompute the column indices (depends on Kx and fold caps)
        fold_cols = []
        fold_Klists = []
        for rep in fold_reps:
            K_list_eff, cols = _cols_for_Kx_from_caps(int(Kx), rep["caps"])
            fold_Klists.append(K_list_eff)
            fold_cols.append(cols)

        for gi, g in enumerate(gamma_grid):
            g = float(g)
            wO = 1.0 - g
            wA = g

            fold_vals = []
            for f in range(F):
                rep = fold_reps[f]
                cols = fold_cols[f]

                # slice train moments
                GO = rep["GO_tr_full"][np.ix_(cols, cols)]
                GA = rep["GA_tr_full"][np.ix_(cols, cols)]
                ZO = rep["ZO_tr_full"][cols, :]
                ZA = rep["ZA_tr_full"][cols, :]

                Gg = wO * GO + wA * GA
                Zg = wO * ZO + wA * ZA

                if float(ridge) != 0.0:
                    Gg = Gg + float(ridge) * np.eye(Gg.shape[0], dtype=float)

                B = np.linalg.pinv(Gg, rcond=float(pinv_rcond)) @ Zg

                # slice val moments
                G_O_va = rep["G_O_va_full"][np.ix_(cols, cols)]
                G_A_va = rep["G_A_va_full"][np.ix_(cols, cols)]
                Z_O_va = rep["Z_O_va_full"][cols, :]
                Z_A_va = rep["Z_A_va_full"][cols, :]

                loss_O = _score_loss_from_moments(G_val=G_O_va, Z_val=Z_O_va, C_val=rep["C_O_va"], B=B)
                loss_A = _score_loss_from_moments(G_val=G_A_va, Z_val=Z_A_va, C_val=rep["C_A_va"], B=B)

                fold_vals.append(wO * float(loss_O) + wA * float(loss_A))

            cv_scores[ki, gi] = float(np.mean(fold_vals))

    # Select Kx*(gamma) and create cv logs
    Kx_star_by_gamma = []
    cv_log_list = []
    for gi, g in enumerate(gamma_grid):
        col = cv_scores[:, gi]
        best_idx = int(np.argmin(col))
        Kx_star = int(Kx_values[best_idx])
        Kx_star_by_gamma.append(Kx_star)
        cv_log_list.append({
            "gamma": float(g),
            "Kx_values": list(Kx_values),
            "cv_mean_by_Kx": [float(x) for x in col.tolist()],
            "Kx_star": int(Kx_star),
            "F": int(F),
            "shuffle": bool(shuffle),
            "seed": int(seed),
            "stratify_by_environment": bool(stratify_by_environment),
            "alpha_sample": float(alpha_sample),
            "Kx_max_grid": int(Kx_max_grid_eff),
            "Kx_max_sample": int(Kx_max_sample_eff),
            "Kx_max_fpca": (int(Kx_max_fpca_eff) if Kx_max_fpca_eff is not None else None),
            "cv_loss": "score-loss (moment form), fold-y + fold-centering cached, Xi built once per fold at Kx_max and sliced",
            "gamma_weights": {"wO": "1-gamma", "wA": "gamma", "renormalize": False},
        })

    # ------------------------------------------------------------
    # 3) Full-data IMSE evaluation using selected Kx*(gamma)
    # ------------------------------------------------------------
    rep_cache = {}
    out_imse_O, out_imse_A, out_J, out_diag = [], [], [], []

    for gi, g in enumerate(gamma_grid):
        g = float(g)
        Kx_star = int(Kx_star_by_gamma[gi])

        if Kx_star not in rep_cache:
            K_list = [int(Kx_star)] * int(p)
            rep_cache[Kx_star] = robust_functional_precompute_fixedKx(
                X_O_list=X_O_list,
                grid_X_O_list=grid_X_O_list,
                X_A_list=X_A_list,
                grid_X_A_list=grid_X_A_list,
                Y_O=Y_O,
                Y_A=Y_A,
                grid_Y=grid_Y,
                K_list=K_list,
                basis_list=basis_list,
                degree_list=degree_list,
                K_y=K_y,
                basis_y=basis_y,
                degree_y=degree_y,
                tol_mode=tol_mode,
                tol_by_covariate=tol_by_covariate,
            )

        rep = rep_cache[Kx_star]

        B, diag = robust_solve_B_from_moments(
            rep,
            g,
            ridge=float(ridge),
            pinv_rcond=float(pinv_rcond),
        )
        imse_O, imse_A = robust_imse_eval_from_B(rep, B)
        J = (1.0 - g) * float(imse_O) + g * float(imse_A)

        out_imse_O.append(float(imse_O))
        out_imse_A.append(float(imse_A))
        out_J.append(float(J))

        if isinstance(diag, dict):
            dd = dict(diag)
            dd["gamma"] = g
            dd["Kx_star"] = Kx_star
            out_diag.append(dd)
        else:
            out_diag.append({"gamma": g, "Kx_star": Kx_star})

    return {
        "gamma": np.asarray(gamma_grid, dtype=float),
        "Kx_star": np.asarray(Kx_star_by_gamma, dtype=int),
        "imse_O": np.asarray(out_imse_O, dtype=float),
        "imse_A": np.asarray(out_imse_A, dtype=float),
        "J_imse": np.asarray(out_J, dtype=float),
        "diag_list": out_diag,
        "cv_log_list": cv_log_list,
    }

# ============================================================
#  Synthetic eigen-direction shift
# ============================================================

def build_synthetic_eigendirection_shift(X_O_list, lam):
    """
    Build a synthetic shifted environment X^A = X^O + lambda * e,
    where e is the top eigen-direction (right singular vector) of
    the centered X^O in L^2 sense on the given grid. (Grid only
    enters indirectly through centering; shift is purely in the
    sample space coordinates.)
    """
    X_A_list = []
    for XO in X_O_list:
        X = np.asarray(XO, dtype=float)
        if X.ndim != 2 or X.shape[0] < 1:
            X_A_list.append(X.copy())
            continue
        mu = np.mean(X, axis=0)
        Xc = X - mu[None, :]
        try:
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        except np.linalg.LinAlgError:
            X_A_list.append(X.copy())
            continue
        if Vt.shape[0] == 0:
            X_A_list.append(X.copy())
            continue
        e = Vt[0, :]
        norm = np.linalg.norm(e)
        if norm > 0:
            e = e / norm
        X_A = X + lam * e[None, :]
        X_A_list.append(X_A)
    return X_A_list


BASIS_CHOICES = ["Cosine", "Sine", "Fourier", "Polynomial", "B-spline", "Morlet", "FPCA"]
def fpca(curves, grid):
    """
    Basic FPCA implementation:
    - curves: array shape (n_samples, n_grid)
    - grid: array shape (n_grid,)

    Returns:
        eigvals  (K,)
        eigfuncs (K, n_grid)
        scores   (n_samples, K)
    """
    import numpy as np

    curves = np.asarray(curves)
    grid = np.asarray(grid)

    n, m = curves.shape

    # Center data
    mean_curve = np.mean(curves, axis=0)

    Xc = curves - mean_curve

    # Covariance matrix (m x m)
    C = np.dot(Xc.T, Xc) / n

    # Eigen-decomposition
    eigvals, eigfuncs = np.linalg.eigh(C)

    # Sort descending
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigfuncs = eigfuncs[:, idx].T   # shape (K, m)

    # Normalize eigenfunctions to unit L2 norm
    for i in range(eigfuncs.shape[0]):
        norm = np.sqrt(np.trapz(eigfuncs[i]**2, grid))
        if norm > 1e-12:
            eigfuncs[i] /= norm

    # Scores: projection of centered curves on eigenfunctions
    scores = np.dot(Xc, eigfuncs.T)

    return eigvals, eigfuncs, scores
def plot_fpca_basis(curves, grid, K=None, title="FPCA basis"):
    """
    curves: array shape (n_samples, T)
    grid:   array shape (T,)
    K: number of components (default = all)
    """

    # Ensure correct orientation: we need (n_samples, T)
    curves = np.asarray(curves)
    if curves.shape[0] == grid.shape[0] and curves.shape[1] != grid.shape[0]:
        # curves is (T × n_samples), transpose needed
        curves = curves.T

    # center
    mean_curve = curves.mean(axis=0)
    Xc = curves - mean_curve

    # covariance (T x T)
    C = np.cov(Xc.T)

    # eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(C)

    # reverse to descending
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]

    # Determine number of eigenfunctions to plot (default: 10)
    if K is None:
        K = min(10, eigvecs.shape[1])

    eigfuncs = eigvecs[:, :K].T   # shape (K, T)

    # --- plot ---
    fig, axes = plt.subplots(K, 1, figsize=(8, 2*K), sharex=True)
    if K == 1:
        axes = [axes]

    for i in range(K):
        axes[i].plot(grid, eigfuncs[i], lw=2)
        axes[i].set_title(f"{title}  –  eigenfunction {i+1}")

    axes[-1].set_xlabel("t")
    plt.tight_layout()
    plt.show()

    return eigfuncs

def plot_fpca_scree(curves, grid, title="FPCA Scree Plot"):
    """
    curves: array shape (n_samples, T)
    grid:   array shape (T,)
    """

    import numpy as np
    import matplotlib.pyplot as plt

    curves = np.asarray(curves)

    # Ensure (n_samples, T)
    if curves.shape[0] == grid.shape[0] and curves.shape[1] != grid.shape[0]:
        curves = curves.T

    # center
    mean_curve = curves.mean(axis=0)
    Xc = curves - mean_curve

    # covariance
    C = np.cov(Xc.T)

    # eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(C)

    # sort descending
    eigvals = eigvals[::-1]

    # explained variance
    total = eigvals.sum()
    exp_var = eigvals / total
    cum_var = np.cumsum(exp_var)

    # Limit display to the first 20 components (optional)
    m = min(20, len(eigvals))
    x = np.arange(1, m+1)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    # Scree
    ax[0].plot(x, eigvals[:m], "o-", lw=2)
    ax[0].set_title(f"Scree plot – {title}")
    ax[0].set_xlabel("Component")
    ax[0].set_ylabel("Eigenvalue")

    # Cumulative variance
    ax[1].plot(x, cum_var[:m], "o-", lw=2)
    ax[1].axhline(0.9, color="gray", ls="--")
    ax[1].axhline(0.95, color="gray", ls="--")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Cumulative explained variance")
    ax[1].set_xlabel("Component")
    ax[1].set_ylabel("Cumulative variance")

    plt.tight_layout()
    plt.show()

def extract_score_sets_for_covariate(score_dict):
    """
    score_dict = {
        'scores_O': (n_O, K),
        'scores_A': (n_A, K) or None,
        'scores_WR': (n_WR, K) or None
    }
    Returns a dict mapping environment -> array
    """
    out = {}
    if score_dict.get("scores_O") is not None:
        out["O"] = score_dict["scores_O"]
    if score_dict.get("scores_A") is not None:
        out["A"] = score_dict["scores_A"]
    if score_dict.get("scores_WR") is not None:
        out["WR"] = score_dict["scores_WR"]
    return out


def score_diagnostics_x(score_dict, gamma):
    Z_O = score_dict.get("scores_O")
    Z_A = score_dict.get("scores_A")
    Z_WR = score_dict.get("scores_WR")

    if Z_O is None or Z_A is None:
        print("Missing X-scores in O/A environment.")
        return

    import numpy as np
    import matplotlib.pyplot as plt

    # Worst-risk score shift
    Z_WR = Z_A + np.sqrt(gamma) * (Z_A - Z_O)

    # Mean shifts across components
    shift = Z_A.mean(axis=0) - Z_O.mean(axis=0)

    # Worst-risk contributions
    wr_contrib = Z_WR.mean(axis=0) - Z_A.mean(axis=0)

    # ------- PLOTTING -------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Score scatter
    axes[0].scatter(Z_O[:, 0], Z_O[:, 1], s=16, label="X^O", alpha=0.5)
    axes[0].scatter(Z_A[:, 0], Z_A[:, 1], s=16, label="X^A", alpha=0.5)
    axes[0].scatter(Z_WR[:, 0], Z_WR[:, 1], s=16, label="X^WR", alpha=0.5)
    axes[0].set_title("Score scatter (O, A, WR)")
    axes[0].legend()

    # 2. Componentwise shift
    axes[1].bar(np.arange(len(shift)), shift)
    axes[1].set_title("Mean shift per PC")

    # 3. WR contribution
    axes[2].bar(np.arange(len(wr_contrib)), wr_contrib)
    axes[2].set_title("Worst-risk contribution per PC")

    plt.tight_layout()
    plt.show()

def score_diagnostics_y(Y_scores, gamma):
    Z_O = Y_scores.get("O")
    Z_A = Y_scores.get("A")
    Z_WR = Y_scores.get("WR")

    if Z_O is None or Z_A is None:
        print("Missing scores for Y in O/A environment.")
        return

    import numpy as np
    import matplotlib.pyplot as plt

    # Worst-risk shifted scores
    Z_WR = Z_A + np.sqrt(gamma) * (Z_A - Z_O)

    # Mean shifts
    shift = Z_A.mean(axis=0) - Z_O.mean(axis=0)
    wr_contrib = Z_WR.mean(axis=0) - Z_A.mean(axis=0)

    # ------- PLOTTING -------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Score scatter
    axes[0].scatter(Z_O[:, 0], Z_O[:, 1], s=16, label="Y^O", alpha=0.5)
    axes[0].scatter(Z_A[:, 0], Z_A[:, 1], s=16, label="Y^A", alpha=0.5)
    axes[0].scatter(Z_WR[:, 0], Z_WR[:, 1], s=16, label="Y^WR", alpha=0.5)
    axes[0].set_title("Score scatter (O, A, WR)")
    axes[0].legend()

    # 2. Componentwise mean shift
    axes[1].bar(np.arange(len(shift)), shift)
    axes[1].set_title("Mean shift per component (A - O)")

    # 3. WR contributions
    axes[2].bar(np.arange(len(wr_contrib)), wr_contrib)
    axes[2].set_title("Worst-risk contribution per component")

    plt.tight_layout()
    plt.show()

def beta_diagnostics_functional(B_O, B_A, B_WR, gamma):
    import numpy as np
    import matplotlib.pyplot as plt

    B_O  = np.asarray(B_O)
    B_A  = np.asarray(B_A)
    B_WR = np.asarray(B_WR)

    if B_O.shape != B_A.shape or B_O.shape != B_WR.shape:
        raise ValueError(f"Shape mismatch: O={B_O.shape}, A={B_A.shape}, WR={B_WR.shape}")

    # Per X-component: collapse Y-dimension via L2-norm across columns
    norm_O  = np.linalg.norm(B_O,  axis=1)
    norm_A  = np.linalg.norm(B_A,  axis=1)
    norm_WR = np.linalg.norm(B_WR, axis=1)

    instability = np.linalg.norm(B_A  - B_O,  axis=1)   # ||row_A - row_O||
    wr_contrib  = np.linalg.norm(B_WR - B_A,  axis=1)   # ||row_WR - row_A||

    k = np.arange(B_O.shape[0])

    plt.figure(figsize=(14, 4))
    plt.suptitle(f"β diagnostics (functional Y), gamma={gamma:g}")

    ax1 = plt.subplot(1, 3, 1)
    ax1.plot(k, norm_O,  marker="o", label="||row(B^O)||")
    ax1.plot(k, norm_A,  marker="o", label="||row(B^A)||")
    ax1.plot(k, norm_WR, marker="o", label="||row(B^WR)||")
    ax1.set_title("Row norms (O, A, WR)")
    ax1.set_xlabel("k (X-basis component)")
    ax1.legend()

    ax2 = plt.subplot(1, 3, 2)
    ax2.bar(k, instability)
    ax2.set_title("||row(B^A - B^O)|| per k")
    ax2.set_xlabel("k")

    ax3 = plt.subplot(1, 3, 3)
    ax3.bar(k, wr_contrib)
    ax3.set_title("||row(B^WR - B^A)|| per k")
    ax3.set_xlabel("k")

    plt.tight_layout()
    plt.show()

def svd_reduce_scores(
    S: np.ndarray, tol: float, tol_mode: str = "relative"
) -> tuple[np.ndarray, dict]:
    """
    Reduce a score matrix S (n, K) via SVD-based truncation.

    Parameters
    ----------
    S : np.ndarray
        Score matrix of shape (n, K).
    tol : float
        Nonnegative tolerance controlling which singular values are kept.
    tol_mode : str, default "relative"
        Either "relative" (cutoff = tol * max(s)) or "absolute" (cutoff = tol).

    Returns
    -------
    Z : np.ndarray
        Reduced score matrix of shape (n, r), with r the number of kept components.
    score_map : dict
        Mapping information required to apply the same reduction to new scores
        and to expand reduced coefficients back to the original K-dimensional space.
    """
    if tol_mode not in {"relative", "absolute"}:
        raise ValueError(f"Invalid tol_mode: {tol_mode!r}. Must be 'relative' or 'absolute'.")
    if tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol}.")
    if not isinstance(S, np.ndarray):
        S = np.asarray(S)
    if S.ndim != 2:
        raise ValueError(f"S must be 2D of shape (n, K); got array with ndim={S.ndim}.")

    n, K = S.shape

    U, s, Vt = np.linalg.svd(S, full_matrices=False)

    if s.size == 0:
        cutoff = float(tol if tol_mode == "absolute" else 0.0)
        keep = np.zeros((0,), dtype=bool)
        r = 0
        V_r = np.zeros((K, 0), dtype=Vt.dtype if isinstance(Vt, np.ndarray) else float)
        Z = np.zeros((n, 0), dtype=U.dtype if isinstance(U, np.ndarray) else float)
    else:
        if tol_mode == "relative":
            smax = float(np.max(s))
            if smax == 0.0:
                cutoff = 0.0
                keep = np.zeros_like(s, dtype=bool)
            else:
                cutoff = float(tol) * smax
                keep = s >= cutoff
        else:
            cutoff = float(tol)
            keep = s >= cutoff

        idx = np.where(keep)[0]
        r = int(idx.size)

        if r == 0:
            V_r = np.zeros((K, 0), dtype=Vt.dtype)
            Z = np.zeros((n, 0), dtype=U.dtype)
        else:
            V_r = Vt[idx, :].T  # (K, r)
            Z = S @ V_r         # (n, r)

    score_map = {
        "tol": float(tol),
        "tol_mode": str(tol_mode),
        "cutoff": float(cutoff),
        "s": s.copy(),
        "keep": keep.copy(),
        "r": int(r),
        "V_r": V_r.copy(),
    }
    return Z, score_map

def _kx_max_numeric_from_svd_per_covariate(
    X_list,
    grid_X_list,
    basis_list,
    degree_list,
    K_probe: int,
    *,
    tol_mode: str,
    tol_by_covariate,
) -> tuple[int, list[int]]:
    """
    Compute a numeric cap for common Kx by probing K_probe and applying
    the existing SVD cutoff per covariate score matrix.

    Returns
    -------
    Kx_max_numeric : int
        min_j r_kept_j from SVD truncation on each covariate's score matrix.
    r_kept_list : list[int]
        r_kept per covariate (same order as X_list).
    """
    if tol_mode not in {"relative", "absolute"}:
        raise ValueError("_kx_max_numeric_from_svd_per_covariate: tol_mode must be 'relative' or 'absolute'.")
    if not isinstance(X_list, list) or len(X_list) == 0:
        raise ValueError("_kx_max_numeric_from_svd_per_covariate: X_list must be a non-empty list.")
    p = len(X_list)
    if not (len(grid_X_list) == len(basis_list) == len(degree_list) == p):
        raise ValueError("_kx_max_numeric_from_svd_per_covariate: length mismatch among X_list/grid_X_list/basis_list/degree_list.")
    if tol_by_covariate is None or len(tol_by_covariate) != p:
        raise ValueError("_kx_max_numeric_from_svd_per_covariate: tol_by_covariate must be a list of length p.")
    K_probe = int(K_probe)
    if K_probe <= 0:
        raise ValueError("_kx_max_numeric_from_svd_per_covariate: K_probe must be > 0.")

    r_kept_list = []
    for j in range(p):
        Xi = np.asarray(X_list[j], dtype=float)
        gi = np.asarray(grid_X_list[j], dtype=float).ravel()
        # FPCA (and generally) requires K <= min(n, m) for score construction
        n_i, m_i = Xi.shape
        Kj = int(min(K_probe, n_i, m_i))
        if Kj <= 0:
            raise ValueError("_kx_max_numeric_from_svd_per_covariate: computed Kj <= 0.")

        # Build scores for this covariate (no SVD reduction yet)
        phi_X_one = None
        if (phi_X_list is not None) and (phi_X_list[j] is not None):
            phi_X_one = [phi_X_list[j]]

        S_full, _ = _build_X_score_matrix_full(
            [Xi], [gi], [Kj], [basis_list[j]], [degree_list[j]],
            center=True, muX_list=None, phi_X_list=phi_X_one
        )  # (n, Kj)

        tol_j = float(tol_by_covariate[j])
        Z_red, score_map = svd_reduce_scores(S_full, tol=tol_j, tol_mode=tol_mode)
        r_kept = int(score_map.get("r", Z_red.shape[1]))
        r_kept_list.append(r_kept)

    Kx_max_numeric = int(min(r_kept_list)) if r_kept_list else 0
    return Kx_max_numeric, r_kept_list

def apply_score_map(S_new: np.ndarray, score_map: dict) -> np.ndarray:
    """
    Apply a previously computed score_map to a new score matrix.

    Parameters
    ----------
    S_new : np.ndarray
        New score matrix of shape (m, K).
    score_map : dict
        Dictionary produced by svd_reduce_scores containing "V_r" with shape (K, r).

    Returns
    -------
    Z_new : np.ndarray
        Reduced score matrix of shape (m, r).

    Raises
    ------
    ValueError
        If shapes are incompatible or score_map is missing required keys.
    """
    if not isinstance(S_new, np.ndarray):
        S_new = np.asarray(S_new)
    if S_new.ndim != 2:
        raise ValueError(f"S_new must be 2D of shape (m, K); got ndim={S_new.ndim}.")

    if not isinstance(score_map, dict) or "V_r" not in score_map:
        raise ValueError("score_map must be a dict produced by svd_reduce_scores and contain key 'V_r'.")

    V_r = score_map["V_r"]
    if not isinstance(V_r, np.ndarray) or V_r.ndim != 2:
        raise ValueError("score_map['V_r'] must be a 2D numpy array of shape (K, r).")

    m, K_new = S_new.shape
    K_map, r = V_r.shape
    if K_new != K_map:
        raise ValueError(f"Shape mismatch: S_new has K={K_new}, but score_map expects K={K_map}.")

    return S_new @ V_r

def expand_coefficients(b_red: np.ndarray, score_map: dict) -> np.ndarray:
    """
    Expand reduced coefficients back to the original score-coordinate space.

    Parameters
    ----------
    b_red : np.ndarray
        Reduced coefficients of shape (r,) or (r, q).
    score_map : dict
        Dictionary produced by svd_reduce_scores containing "V_r" with shape (K, r).

    Returns
    -------
    b_full : np.ndarray
        Expanded coefficients of shape (K,) if b_red was (r,),
        or (K, q) if b_red was (r, q). If r == 0, returns zeros of the correct shape.

    Raises
    ------
    ValueError
        If shapes are incompatible or score_map is missing required keys.
    """
    if not isinstance(b_red, np.ndarray):
        b_red = np.asarray(b_red)
    if b_red.ndim not in {1, 2}:
        raise ValueError(f"b_red must have ndim 1 or 2; got ndim={b_red.ndim}.")

    if not isinstance(score_map, dict) or "V_r" not in score_map:
        raise ValueError("score_map must be a dict produced by svd_reduce_scores and contain key 'V_r'.")

    V_r = score_map["V_r"]
    if not isinstance(V_r, np.ndarray) or V_r.ndim != 2:
        raise ValueError("score_map['V_r'] must be a 2D numpy array of shape (K, r).")

    K, r = V_r.shape
    if b_red.shape[0] != r:
        raise ValueError(f"Shape mismatch: b_red has leading dim {b_red.shape[0]}, expected r={r}.")

    if r == 0:
        if b_red.ndim == 1:
            return np.zeros((K,), dtype=b_red.dtype)
        q = b_red.shape[1]
        return np.zeros((K, q), dtype=b_red.dtype)

    return V_r @ b_red


def predict_scalar(
    X_list,
    grid_X_list,
    beta,
    K_list,
    basis_list,
    degree_list,
    *,
    center=True,
    muX_list=None,
):
    """
    Predict scalar y_hat from functional covariates.

    Inputs:
      - X_list: list of arrays Xi, each shape (n, m_i)
      - grid_X_list: list of grids gi, each shape (m_i,)
      - beta: array shape (D,), where D = sum(K_list)
      - K_list/basis_list/degree_list: per covariate configuration
      - center: if True, subtract muX_list from each Xi (defaults to sample mean of Xi)
      - muX_list: list of mean curves, each shape (m_i,). Required if center=True and you want to use training means.

    Output:
      - y_hat: array shape (n,)
    """
    S, _ = _build_X_score_matrix_full(
        X_list,
        grid_X_list,
        K_list,
        basis_list,
        degree_list,
        center=center,
        muX_list=muX_list,
    )

    beta = np.asarray(beta, dtype=float).ravel()
    D = S.shape[1]
    if beta.size != D:
        raise ValueError(f"predict_scalar: beta has length {beta.size} but D=sum(K_list) is {D}.")

    y_hat = S @ beta
    return y_hat


def predict_functional(
    X_list,
    grid_X_list,
    B,
    grid_Y,
    K_list,
    basis_list,
    degree_list,
    K_y,
    basis_y,
    degree_y,
    *,
    center=True,
    muX_list=None,
    muY=None,
    phi_Y=None,
    phi_X_list=None,
):
    """
    Predict functional Y_hat(t) from functional covariates.

    v1 behavior:
      - Supports basis_y != "FPCA" by constructing phi_Y from grid_Y.
      - If basis_y == "FPCA", you MUST pass phi_Y explicitly (stored from training),
        otherwise we raise ValueError.

    Inputs:
      - X_list/grid_X_list: as in predict_scalar
      - B: coefficient matrix, shape (D, K_y)
      - grid_Y: array shape (m_y,)
      - K_y/basis_y/degree_y: target basis configuration
      - center: if True, adds muY back to predictions
      - muY: mean curve shape (m_y,) required if center=True (unless you want centered predictions)
      - phi_Y: optional precomputed Y basis of shape (K_y, m_y). REQUIRED if basis_y=="FPCA".

    Output:
      - Y_hat: array shape (n, m_y)
    """
    S, _ = _build_X_score_matrix_full(
        X_list,
        grid_X_list,
        K_list,
        basis_list,
        degree_list,
        center=center,
        muX_list=muX_list,
        phi_X_list=phi_X_list,
    )

    B = np.asarray(B, dtype=float)

    # If regression produced a B with a different X-dimension than implied by K_list,
    # try to rebuild S to match B. This happens in CV-mode where a common Kx is used
    # but effective score dimension may differ.
    if B.ndim == 2:
        try:
            x_shapes = [(int(np.asarray(Xi).shape[0]), int(np.asarray(Xi).shape[1])) for Xi in X_list]
        except Exception:
            x_shapes = None
        print(
            f"[DBG predict_functional PRE] B.shape={tuple(B.shape)} S.shape={tuple(S.shape)} "
            f"K_list={list(K_list)} basis_list={list(basis_list)} degree_list={list(degree_list)} "
            f"x_shapes={x_shapes}"
        )
        if x_shapes is not None:
            mins = [min(n, m) for (n, m) in x_shapes]
            print(f"[DBG predict_functional PRE] min(n,m) per covariate = {mins}")
    if B.ndim == 2 and B.shape[0] != S.shape[1]:
        p = len(X_list)
        if p > 0:
            # CV-mode typically uses a common K across covariates: K_list = [Kx]*p.
            # If so, we can infer Kx_eff from B rows.
            try:
                k0 = int(K_list[0])
                is_common = all(int(k) == k0 for k in K_list)
            except Exception:
                is_common = False
                k0 = None

            if is_common and (B.shape[0] % p == 0):
                K_eff = int(B.shape[0] // p)
                if K_eff != k0:
                    K_list_eff = [K_eff] * p
                    S, _ = _build_X_score_matrix_full(
                        X_list,
                        grid_X_list,
                        K_list_eff,
                        basis_list,
                        degree_list,
                        center=center,
                        muX_list=muX_list,
                        phi_X_list=phi_X_list,
                    )
                    K_list = K_list_eff
    D = S.shape[1]
    if B.ndim != 2:
        raise ValueError("predict_functional: B must be 2D.")
    if B.shape[0] != D:
        raise ValueError(f"predict_functional: B has {B.shape[0]} rows but D=sum(K_list) is {D}.")
    if B.shape[1] != int(K_y):
        raise ValueError(f"predict_functional: B has {B.shape[1]} cols but K_y is {int(K_y)}.")

    grid_Y = np.asarray(grid_Y, dtype=float).ravel()
    if grid_Y.size < 2:
        raise ValueError("predict_functional: grid_Y must have at least 2 points.")
    if np.any(grid_Y[1:] - grid_Y[:-1] <= 0):
        raise ValueError("predict_functional: grid_Y must be strictly increasing.")

    if basis_y == "FPCA":
        if phi_Y is None:
            raise ValueError("predict_functional: basis_y='FPCA' requires phi_Y to be provided (stored from training).")
        phi_Y = np.asarray(phi_Y, dtype=float)
        if phi_Y.ndim != 2 or phi_Y.shape[0] != int(K_y) or phi_Y.shape[1] != grid_Y.size:
            raise ValueError("predict_functional: phi_Y must have shape (K_y, len(grid_Y)).")
    else:
        phi_Y = _build_phi_Y_from_grid_no_fpca(grid_Y, int(K_y), basis_y, degree_y)

    # predicted Y scores then reconstruction
    Zeta_hat = S @ B  # (n, K_y)
    Y_hat_centered = Zeta_hat @ phi_Y  # (n, m_y)

    if center:
        if muY is None:
            raise ValueError("predict_functional: center=True requires muY.")
        muY = np.asarray(muY, dtype=float).ravel()
        if muY.size != grid_Y.size:
            raise ValueError("predict_functional: muY length mismatch with grid_Y.")
        Y_hat = Y_hat_centered + muY[None, :]
    else:
        Y_hat = Y_hat_centered

    return Y_hat


def compute_residuals(Y_true, Y_hat):
    """
    Residuals with strict shape check.
    """
    Y_true = np.asarray(Y_true, dtype=float)
    Y_hat = np.asarray(Y_hat, dtype=float)
    if Y_true.shape != Y_hat.shape:
        raise ValueError(f"compute_residuals: shape mismatch {Y_true.shape} vs {Y_hat.shape}.")
    return Y_true - Y_hat


def compute_metrics_scalar(y_true, y_hat, *, p_effective):
    """
    Basic scalar metrics: mse, rss, tss, r2, adj_r2.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_hat = np.asarray(y_hat, dtype=float).ravel()
    if y_true.shape != y_hat.shape:
        raise ValueError("compute_metrics_scalar: y_true/y_hat length mismatch.")

    n = int(y_true.size)
    if n == 0:
        raise ValueError("compute_metrics_scalar: empty y.")

    resid = y_true - y_hat
    rss = float(np.sum(resid ** 2))
    mse = float(rss / n)

    y_mean = float(np.mean(y_true))
    tss = float(np.sum((y_true - y_mean) ** 2))
    r2 = float(1.0 - rss / tss) if tss > 0 else float("nan")

    p_eff = int(p_effective)
    if n > (p_eff + 1) and np.isfinite(r2):
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - p_eff - 1))
    else:
        adj_r2 = float("nan")

    return {
        "mse": mse,
        "rss": rss,
        "tss": tss,
        "r2": r2,
        "adj_r2": adj_r2,
    }


def compute_metrics_functional(Y_true, Y_hat, grid_Y):
    """
    Functional metrics:
      - imse_per_obs: (n,) where imse_i = ∫ (res_i(t)^2) dt via trapezoid weights
      - imse: mean(imse_per_obs)
    """
    Y_true = np.asarray(Y_true, dtype=float)
    Y_hat = np.asarray(Y_hat, dtype=float)
    if Y_true.shape != Y_hat.shape:
        raise ValueError("compute_metrics_functional: Y_true/Y_hat shape mismatch.")
    if Y_true.ndim != 2:
        raise ValueError("compute_metrics_functional: Y must be 2D (n, m).")

    grid_Y = np.asarray(grid_Y, dtype=float).ravel()
    n, m = Y_true.shape
    if grid_Y.size != m:
        raise ValueError("compute_metrics_functional: grid_Y length mismatch with Y.")
    w = _trapezoid_weights(grid_Y)  # (m,)

    res = Y_true - Y_hat
    imse_per_obs = np.sum((res ** 2) * w[None, :], axis=1)  # (n,)
    imse = float(np.mean(imse_per_obs)) if n > 0 else float("nan")

    return {
        "imse": imse,
        "imse_per_obs": imse_per_obs,
    }


# ----------------- helpers (private) -----------------

def _trapezoid_weights(grid):
    grid = np.asarray(grid, dtype=float).ravel()
    m = grid.size
    if m < 2:
        raise ValueError("grid must have at least 2 points for trapezoid weights.")
    dt = grid[1:] - grid[:-1]
    if np.any(dt <= 0):
        raise ValueError("grid must be strictly increasing.")
    w = np.empty((m,), dtype=float)
    w[0] = 0.5 * dt[0]
    w[-1] = 0.5 * dt[-1]
    if m > 2:
        w[1:-1] = 0.5 * (dt[:-1] + dt[1:])
    return w


def _build_phi_Y_from_grid_no_fpca(grid_Y, K_y, basis_y, degree_y):
    """
    Construct phi_Y of shape (K_y, m_y) for basis_y != 'FPCA'.
    Uses the same basis builders already present in logic.py.
    """
    grid_Y = np.asarray(grid_Y, dtype=float).ravel()
    if basis_y == "Cosine":
        omega_Y = omega_for_grid(grid_Y, K_y)
        phi_Y = evaluate_cosine_basis(grid_Y, omega_Y)
    elif basis_y == "B-spline":
        d = 3 if degree_y is None else int(degree_y)
        phi_Y = evaluate_bspline_basis(grid_Y, K_y, d)
    elif basis_y == "Polynomial":
        phi_Y = evaluate_polynomial_basis(grid_Y, K_y)
    elif basis_y == "Morlet":
        phi_Y = evaluate_morlet_basis(grid_Y, K_y)
    elif basis_y == "Sine":
        phi_Y = evaluate_sine_basis(grid_Y, K_y)
    elif basis_y == "Fourier":
        phi_Y = evaluate_fourier_basis(grid_Y, K_y)
    else:
        raise ValueError(f"_build_phi_Y_from_grid_no_fpca: Unknown basis_y='{basis_y}'.")
    return np.asarray(phi_Y, dtype=float)


def _build_X_score_matrix_full(
    X_list,
    grid_X_list,
    K_list,
    basis_list,
    degree_list,
    *,
    center=True,
    muX_list=None,
    phi_X_list=None,
):
    """
    Build full covariate score matrix S (no SVD reduction here).

    Returns:
      S: (n, D) where D=sum(K_list)
      muX_out: list of mean curves used if center=True else None
    """
    if not (len(X_list) == len(grid_X_list) == len(K_list) == len(basis_list) == len(degree_list)):
        raise ValueError("_build_X_score_matrix_full: length mismatch among X_list/grid_X_list/K_list/basis_list/degree_list.")
    p = len(X_list)
    if p == 0:
        raise ValueError("_build_X_score_matrix_full: X_list is empty.")

    X_arrs = [np.asarray(Xi, dtype=float) for Xi in X_list]
    grids = [np.asarray(gi, dtype=float).ravel() for gi in grid_X_list]

    n0 = None
    for j, (Xi, gi) in enumerate(zip(X_arrs, grids)):
        if Xi.ndim != 2:
            raise ValueError(f"_build_X_score_matrix_full: X_list[{j}] must be 2D (n, m).")
        n, m = Xi.shape
        if n0 is None:
            n0 = n
        elif n != n0:
            raise ValueError("_build_X_score_matrix_full: all covariates must have same n.")
        if gi.size != m:
            raise ValueError(f"_build_X_score_matrix_full: grid_X_list[{j}] length mismatch with X_list[{j}].")
        if m < 2:
            raise ValueError(f"_build_X_score_matrix_full: X_list[{j}] must have at least 2 grid points.")
        if np.any(gi[1:] - gi[:-1] <= 0):
            raise ValueError(f"_build_X_score_matrix_full: grid_X_list[{j}] must be strictly increasing.")

    muX_out = None
    if center:
        if muX_list is None:
            muX_out = [np.mean(Xi, axis=0) for Xi in X_arrs]
        else:
            if len(muX_list) != p:
                raise ValueError("_build_X_score_matrix_full: muX_list length mismatch.")
            muX_out = [np.asarray(muj, dtype=float).ravel() for muj in muX_list]
            for j, (muj, Xi) in enumerate(zip(muX_out, X_arrs)):
                if muj.size != Xi.shape[1]:
                    raise ValueError(f"_build_X_score_matrix_full: muX_list[{j}] length mismatch with X_list[{j}].")

    Z_blocks = []
    for j, (Xi, gi, Kj, btype, deg) in enumerate(zip(X_arrs, grids, K_list, basis_list, degree_list)):
        Kj = int(Kj)
        if Kj <= 0:
            raise ValueError(f"_build_X_score_matrix_full: K_list[{j}] must be > 0.")
        Xc = Xi
        if center:
            Xc = Xi - muX_out[j][None, :]

        if btype == "Cosine":
            omega_i = omega_for_grid(gi, Kj)
            Zj = compute_exact_scores_cosine(Xc, gi, omega_i)
        elif str(btype).strip().lower() == "fpca":
            # If phi_X_list is provided (prediction/CV), reuse training FPCA basis.
            if phi_X_list is not None:
                if len(phi_X_list) != p:
                    raise ValueError(
                        "_build_X_score_matrix_full: phi_X_list length mismatch."
                    )

                phi_i = np.asarray(phi_X_list[j], dtype=float)

                if phi_i.ndim != 2:
                    raise ValueError(
                        f"_build_X_score_matrix_full: phi_X_list[{j}] must be 2D (K, m)."
                    )

                if phi_i.shape[1] != gi.size:
                    raise ValueError(
                        f"_build_X_score_matrix_full: phi_X_list[{j}] has m={phi_i.shape[1]} "
                        f"but grid_X_list[{j}] has len={gi.size}."
                    )

                if int(Kj) != int(phi_i.shape[0]):
                    raise ValueError(
                        f"_build_X_score_matrix_full: FPCA cov {j}: "
                        f"requested K={int(Kj)} but provided basis has "
                        f"K={int(phi_i.shape[0])}."
                    )

                Zj = compute_numeric_scores(Xc, gi, phi_i)
                Kj = int(Zj.shape[1])

            else:
                # Construct FPCA basis on current sample (training only)
                Kj_cap = int(min(int(Kj), int(Xc.shape[0]), int(Xc.shape[1])))

                print(
                    f"[DBG _build_X_score_matrix_full] cov={j} FPCA(lower) "
                    f"K_req={int(Kj)} K_cap={Kj_cap} "
                    f"n={int(Xc.shape[0])} m={int(Xc.shape[1])}"
                )

                if Kj_cap <= 0:
                    raise ValueError(
                        f"_build_X_score_matrix_full: FPCA requires Kj >= 1 for covariate {j}."
                    )

                phi_i = fpca_basis(Xc, gi, Kj_cap)
                Zj = compute_numeric_scores(Xc, gi, phi_i)
                Kj = int(Zj.shape[1])
        else:
            phi_i = evaluate_basis_family(gi, btype, Kj, omega=None, degree=deg)
            Zj = compute_numeric_scores(Xc, gi, phi_i)

        if Zj.shape[0] != Xc.shape[0] or Zj.shape[1] != Kj:
            raise ValueError(f"_build_X_score_matrix_full: score matrix shape unexpected for covariate {j}.")
        Z_blocks.append(Zj)

    S = np.concatenate(Z_blocks, axis=1)
    return S, muX_out

def _subset_rows(A: np.ndarray, idx: np.ndarray) -> np.ndarray:
    A = np.asarray(A)
    idx = np.asarray(idx, dtype=int).ravel()
    if A.ndim == 1:
        return A[idx].copy()
    if A.ndim == 2:
        return A[idx, :].copy()
    raise ValueError("_subset_rows: A must be 1D or 2D.")


def _subset_X_list(X_list, idx: np.ndarray):
    if not isinstance(X_list, list) or len(X_list) == 0:
        raise ValueError("_subset_X_list: X_list must be a non-empty list.")
    out = []
    for Xi in X_list:
        Xi = np.asarray(Xi)
        if Xi.ndim != 2:
            raise ValueError("_subset_X_list: each Xi must be 2D (n, m).")
        out.append(_subset_rows(Xi, idx))
    return out


def _complement_idx(n: int, val_idx: np.ndarray) -> np.ndarray:
    n = int(n)
    val_idx = np.asarray(val_idx, dtype=int).ravel()
    mask = np.ones(n, dtype=bool)
    mask[val_idx] = False
    return np.where(mask)[0]

def make_folds(n: int, F: int, shuffle: bool = True, seed: int = 42):
    """
    Return a list of F arrays, each containing validation indices for that fold.
    """
    n = int(n)
    F = int(F)
    if n <= 0:
        raise ValueError("make_folds: n must be > 0.")
    if F < 2:
        raise ValueError("make_folds: F must be >= 2.")
    if F > n:
        raise ValueError("make_folds: F must be <= n.")

    idx = np.arange(n)
    if shuffle:
        rng = np.random.RandomState(int(seed))
        rng.shuffle(idx)

    # Nearly equal fold sizes
    fold_sizes = np.full(F, n // F, dtype=int)
    fold_sizes[: (n % F)] += 1

    folds = []
    start = 0
    for fs in fold_sizes:
        folds.append(idx[start : start + fs].copy())
        start += fs
    return folds


def make_stratified_folds(n_O: int, n_A: int, F: int, shuffle: bool = True, seed: int = 42):
    """
    Stratify folds by environment: make folds separately for O and A.
    Returns (folds_O, folds_A) where each is a list of length F of validation indices.
    """
    n_O = int(n_O)
    n_A = int(n_A)
    F = int(F)
    if n_O <= 0 or n_A <= 0:
        raise ValueError("make_stratified_folds: n_O and n_A must be > 0.")
    if F < 2:
        raise ValueError("make_stratified_folds: F must be >= 2.")
    if F > n_O:
        raise ValueError("make_stratified_folds: F must be <= n_O for stratified robust CV.")
    if F > n_A:
        raise ValueError("make_stratified_folds: F must be <= n_A for stratified robust CV.")

    # Use different seeds so O/A shuffles are independent but reproducible.
    folds_O = make_folds(n_O, F, shuffle=shuffle, seed=seed)
    folds_A = make_folds(n_A, F, shuffle=shuffle, seed=seed + 1000003)
    return folds_O, folds_A


def _imse_discrete(Y: np.ndarray, Y_hat: np.ndarray, grid: np.ndarray) -> float:
    """
    Integrated MSE averaged over samples, using trapezoidal rule on grid.
    Y, Y_hat: (n, m), grid: (m,)
    """
    Y = np.asarray(Y, dtype=float)
    Y_hat = np.asarray(Y_hat, dtype=float)
    grid = np.asarray(grid, dtype=float).ravel()

    if Y.ndim != 2 or Y_hat.ndim != 2:
        raise ValueError("_imse_discrete: Y and Y_hat must be 2D arrays.")
    if Y.shape != Y_hat.shape:
        raise ValueError("_imse_discrete: Y and Y_hat shape mismatch.")
    n, m = Y.shape
    if grid.shape[0] != m:
        raise ValueError("_imse_discrete: grid length mismatch with Y columns.")
    if n == 0:
        raise ValueError("_imse_discrete: n must be > 0.")

    # Use existing trapezoid weights (m,)
    w = _trapezoid_weights(grid)  # expects (m,)
    if w.shape[0] != m:
        raise ValueError("_imse_discrete: trapezoid weights length mismatch.")

    E = (Y - Y_hat) ** 2  # (n, m)
    # Integral per sample: sum_j w_j * E_ij
    ints = E @ w
    return float(np.mean(ints))


def _project_weighted_coeffs(Y: np.ndarray, grid: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """
    Compute weighted L2 projection coefficients onto span(phi) using trapezoidal weights.
    Y: (n, m), phi: (m, K) -> returns C: (n, K)
    """
    Y = np.asarray(Y, dtype=float)
    grid = np.asarray(grid, dtype=float).ravel()
    phi = np.asarray(phi, dtype=float)

    if Y.ndim != 2:
        raise ValueError("_project_weighted_coeffs: Y must be 2D.")
    n, m = Y.shape
    if grid.shape[0] != m:
        raise ValueError("_project_weighted_coeffs: grid length mismatch.")
    if phi.ndim != 2 or phi.shape[0] != m:
        raise ValueError("_project_weighted_coeffs: phi must be (m, K).")
    K = phi.shape[1]
    if K <= 0:
        raise ValueError("_project_weighted_coeffs: K must be > 0.")

    w = _trapezoid_weights(grid)  # (m,)
    if w.shape[0] != m:
        raise ValueError("_project_weighted_coeffs: trapezoid weights length mismatch.")

    # Weighted normal equations: (Phi^T W Phi) c = Phi^T W y
    # Build G = Phi^T W Phi (K,K) and RHS = (W Phi)^T y (K,n) -> then transpose
    Wphi = phi * w[:, None]                   # (m, K)
    G = phi.T @ Wphi                          # (K, K)
    # Regularize minimally if ill-conditioned (still deterministic)
    # Note: keep it tiny to not bias; mainly to avoid singular crashes.
    eps = 1e-14
    G_reg = G + eps * np.eye(K)

    # RHS per sample: phi^T (w * y)
    Wy = Y * w[None, :]                       # (n, m)
    RHS = Wy @ phi                            # (n, K)

    # Solve for each sample (n systems with same G_reg): C = RHS @ inv(G_reg^T) when G symmetric.
    # Use solve on transposed system: (G_reg) C^T = RHS^T
    C_T = np.linalg.solve(G_reg, RHS.T)       # (K, n)
    return C_T.T                               # (n, K)


def cv_select_Ky_yonly(
    Y: np.ndarray,
    grid_Y: np.ndarray,
    basis_y: str,
    degree_y,
    F: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    Ky_max_grid: Optional[int] = None,
    Ky_max_sample: Optional[int] = None,
):
    """
    Select Ky using Y-only CV: minimize reconstruction IMSE of Y.

    Returns
    -------
    Ky_star : int
    log : dict with keys:
        - 'Ky_values' (list[int])
        - 'cv_mean' (list[float])
        - 'cv_std' (list[float])
        - 'Ky_max' (int)
        - 'Ky_max_grid' (int)
        - 'Ky_max_sample' (int)
    """
    Y = np.asarray(Y, dtype=float)
    grid_Y = np.asarray(grid_Y, dtype=float).ravel()
    if Y.ndim != 2:
        raise ValueError("cv_select_Ky_yonly: Y must be 2D (n,m).")
    n, m = Y.shape
    if grid_Y.shape[0] != m:
        raise ValueError("cv_select_Ky_yonly: grid_Y length mismatch with Y columns.")
    if n < 2:
        raise ValueError("cv_select_Ky_yonly: need at least 2 samples for CV.")
    F = int(F)
    if F < 2 or F > n:
        raise ValueError("cv_select_Ky_yonly: require 2 <= F <= n.")

    # Bounds
    Ky_max_grid_eff = int(m) if Ky_max_grid is None else int(Ky_max_grid)
    if Ky_max_grid_eff < 1:
        raise ValueError("cv_select_Ky_yonly: Ky_max_grid must be >= 1.")

    Ky_max_sample_eff = int(min(n, m)) if Ky_max_sample is None else int(Ky_max_sample)
    if Ky_max_sample_eff < 1:
        raise ValueError("cv_select_Ky_yonly: Ky_max_sample must be >= 1.")

    Ky_max = max(1, min(Ky_max_grid_eff, Ky_max_sample_eff))

    # Prepare folds once (same folds used for all Ky)
    folds = make_folds(n, F, shuffle=shuffle, seed=seed)

    # FPCA hard cap (CV-safe):
    # FPCA is computed on each fold's training set Y_tr of shape (n_train, m).
    # Therefore Ky must not exceed min(n_train, m) for the *smallest* training fold.
    Ky_max_fpca = None
    if isinstance(basis_y, str) and basis_y.strip().lower() == "fpca":
        # Compute the smallest training size across folds robustly
        n_train_min = min(int(n - len(val_idx)) for val_idx in folds)
        Ky_max_fpca = max(1, min(n_train_min, m))
        Ky_max = min(int(Ky_max), int(Ky_max_fpca))

    Ky_values = list(range(1, int(Ky_max) + 1))
    cv_means = []
    cv_stds = []
    for Ky in Ky_values:
        fold_risks = []
        for val_idx in folds:
            train_mask = np.ones(n, dtype=bool)
            train_mask[val_idx] = False
            train_idx = np.where(train_mask)[0]

            Y_tr = Y[train_idx, :]
            Y_va = Y[val_idx, :]

            # Center using train mean only
            mu = np.mean(Y_tr, axis=0)
            Y_tr_c = Y_tr - mu[None, :]
            Y_va_c = Y_va - mu[None, :]

            # Build basis on train fold (FPCA depends on data)
            phi_Y, _ = _build_y_basis_and_scores(Y_tr_c, grid_Y, Ky, basis_y, degree_y)
            # _build_y_basis_and_scores returns phi_Y as (K, m) (rows = basis functions).
            # _project_weighted_coeffs expects phi as (m, K). Convert here.
            if phi_Y.ndim != 2:
                raise ValueError("cv_select_Ky_yonly: phi_Y must be 2D.")
            if phi_Y.shape[0] == Ky and phi_Y.shape[1] == m:
                phi_Y = phi_Y.T  # (m, Ky)
            elif phi_Y.shape[0] == m and phi_Y.shape[1] == Ky:
                pass  # already (m, Ky)
            else:
                raise ValueError(
                    f"cv_select_Ky_yonly: unexpected phi_Y shape {phi_Y.shape}, expected (K,m)=({Ky},{m}) or (m,K)=({m},{Ky})."
                )
            # Weighted projection + reconstruction on val fold
            C_va = _project_weighted_coeffs(Y_va_c, grid_Y, phi_Y)      # (n_va, Ky)
            Y_hat_va_c = C_va @ phi_Y.T                                 # (n_va, m)
            risk = _imse_discrete(Y_va_c, Y_hat_va_c, grid_Y)
            fold_risks.append(risk)

        fold_risks = np.asarray(fold_risks, dtype=float)
        cv_means.append(float(np.mean(fold_risks)))
        cv_stds.append(float(np.std(fold_risks, ddof=1)) if fold_risks.size > 1 else 0.0)

    # Choose smallest Ky with minimal mean risk (tie-break deterministic)
    cv_means_arr = np.asarray(cv_means, dtype=float)
    Ky_star = int(Ky_values[int(np.argmin(cv_means_arr))])

    log = {
        "Ky_values": Ky_values,
        "cv_mean": cv_means,
        "cv_std": cv_stds,
        "Ky_max": int(Ky_max),
        "Ky_max_grid": int(Ky_max_grid_eff),
        "Ky_max_sample": int(Ky_max_sample_eff),
        "Ky_max_fpca": (int(Ky_max_fpca) if Ky_max_fpca is not None else None),
    }
    return Ky_star, log

from typing import Optional


def cv_select_Kx_regression(
    *,
    mode: str,
    target_type: str,
    X_O_list,
    grid_X_O_list,
    Y_O,
    grid_Y_O: Optional[np.ndarray],
    X_A_list=None,
    grid_X_A_list=None,
    Y_A=None,
    grid_Y_A: Optional[np.ndarray] = None,
    basis_list=None,
    degree_list=None,
    K_y: Optional[int] = None,
    basis_y: Optional[str] = None,
    degree_y=None,
    gamma: float = 1.0,
    F: int = 5,
    shuffle: bool = True,
    seed: int = 42,
    stratify_by_environment: bool = True,
    alpha_sample: float = 0.5,
    Kx_max_grid: Optional[int] = None,
    Kx_max_sample: Optional[int] = None,
    tol_mode=None,
    tol_by_covariate=None,
):
    """
    Select Kx via regression CV.
    In CV-mode we use a single common Kx across all covariates (K_list = [Kx]*p).
    Manual mode in GUI is untouched.

    Returns
    -------
    Kx_star : int
    log : dict with keys:
      - 'Kx_values', 'cv_mean', 'cv_std'
      - 'Kx_max', 'Kx_max_grid', 'Kx_max_sample'
      - 'F', 'shuffle', 'seed', 'mode', 'target_type'
    """
    mode = str(mode).strip().lower()
    target_type = str(target_type).strip().lower()
    if mode not in {"classical", "robust", "synthetic"}:
        raise ValueError("cv_select_Kx_regression: mode must be 'classical', 'robust', or 'synthetic'.")
    if target_type not in {"scalar", "functional"}:
        raise ValueError("cv_select_Kx_regression: target_type must be 'scalar' or 'functional'.")

    if not isinstance(X_O_list, list) or len(X_O_list) == 0:
        raise ValueError("cv_select_Kx_regression: X_O_list must be a non-empty list.")
    p = len(X_O_list)

    if not isinstance(grid_X_O_list, list) or len(grid_X_O_list) != p:
        raise ValueError("cv_select_Kx_regression: grid_X_O_list length mismatch with X_O_list.")

    if basis_list is None or degree_list is None:
        raise ValueError("cv_select_Kx_regression: basis_list and degree_list must be provided.")
    if len(basis_list) != p or len(degree_list) != p:
        raise ValueError("cv_select_Kx_regression: basis_list/degree_list length mismatch with p.")

    # Basic shapes
    n_O = int(np.asarray(X_O_list[0]).shape[0])
    for j in range(p):
        if np.asarray(X_O_list[j]).shape[0] != n_O:
            raise ValueError("cv_select_Kx_regression: all X_O covariates must have same n.")
    Y_O = np.asarray(Y_O, dtype=float)
    if target_type == "scalar":
        yO = Y_O.ravel()
        if yO.size != n_O:
            raise ValueError("cv_select_Kx_regression: Y_O length mismatch with X_O.")
    else:
        if Y_O.ndim != 2 or Y_O.shape[0] != n_O:
            raise ValueError("cv_select_Kx_regression: Y_O must be (n_O, mY).")
        if grid_Y_O is None:
            raise ValueError("cv_select_Kx_regression: grid_Y_O required for functional target.")
        grid_Y_O = np.asarray(grid_Y_O, dtype=float).ravel()
        if grid_Y_O.size != Y_O.shape[1]:
            raise ValueError("cv_select_Kx_regression: grid_Y_O length mismatch with Y_O columns.")
        if K_y is None or basis_y is None:
            raise ValueError("cv_select_Kx_regression: K_y and basis_y must be provided for functional target.")

    # Robust/synthetic requirements
    if mode in {"robust", "synthetic"}:
        if X_A_list is None or Y_A is None:
            raise ValueError("cv_select_Kx_regression: X_A_list and Y_A required in robust/synthetic mode.")
        if not isinstance(X_A_list, list) or len(X_A_list) != p:
            raise ValueError("cv_select_Kx_regression: X_A_list must be a list of length p.")
        if grid_X_A_list is None or len(grid_X_A_list) != p:
            raise ValueError("cv_select_Kx_regression: grid_X_A_list length mismatch with p.")
        n_A = int(np.asarray(X_A_list[0]).shape[0])
        for j in range(p):
            if np.asarray(X_A_list[j]).shape[0] != n_A:
                raise ValueError("cv_select_Kx_regression: all X_A covariates must have same n.")
        Y_A = np.asarray(Y_A, dtype=float)
        if target_type == "scalar":
            yA = Y_A.ravel()
            if yA.size != n_A:
                raise ValueError("cv_select_Kx_regression: Y_A length mismatch with X_A.")
        else:
            if Y_A.ndim != 2 or Y_A.shape[0] != n_A:
                raise ValueError("cv_select_Kx_regression: Y_A must be (n_A, mY).")
            if grid_Y_A is None:
                raise ValueError("cv_select_Kx_regression: grid_Y_A required for functional target.")
            grid_Y_A = np.asarray(grid_Y_A, dtype=float).ravel()
            if grid_Y_A.size != Y_A.shape[1]:
                raise ValueError("cv_select_Kx_regression: grid_Y_A length mismatch with Y_A columns.")
            if not np.allclose(grid_Y_O, grid_Y_A):
                raise ValueError("cv_select_Kx_regression: requires grid_Y_O == grid_Y_A for now.")

    # F validation
    F = int(F)
    if F < 2:
        raise ValueError("cv_select_Kx_regression: F must be >= 2.")
    if F > n_O:
        raise ValueError("cv_select_Kx_regression: F must be <= n_O.")
    if mode in {"robust", "synthetic"}:
        if F > n_A:
            raise ValueError("cv_select_Kx_regression: F must be <= n_A in robust/synthetic mode.")

    # Kx_max_grid: min over covariate grid sizes (O side defines basis resolution)
    if Kx_max_grid is None:
        grid_caps = []
        for j in range(p):
            gj = np.asarray(grid_X_O_list[j], dtype=float).ravel()
            grid_caps.append(int(gj.size))
        Kx_max_grid_eff = int(min(grid_caps))
    else:
        Kx_max_grid_eff = int(Kx_max_grid)

    # Kx_max_sample: avoid p*K >> n
    if Kx_max_sample is None:
        n_min = n_O if mode == "classical" else min(n_O, n_A)
        alpha = float(alpha_sample)
        if not (0.0 < alpha <= 1.0):
            raise ValueError("cv_select_Kx_regression: alpha_sample must be in (0,1].")
        Kx_max_sample_eff = int(np.floor(alpha * n_min / max(1, p)))
    else:
        Kx_max_sample_eff = int(Kx_max_sample)
    # FPCA cap: in CV folds, FPCA requires K <= min(n_train, m) for each FPCA covariate.
    # We cap Kx_max using the smallest training-fold size and each FPCA covariate's grid size.
    Kx_max_fpca_eff = None
    if any(str(b).strip().lower() == "fpca" for b in basis_list):
        # Smallest possible training size across folds (conservative worst-case):
        n_min_env = n_O if mode == "classical" else min(n_O, n_A)
        n_train_min = int(n_min_env - int(np.ceil(n_min_env / float(F))))
        n_train_min = max(1, n_train_min)

        fpca_caps = []
        for j in range(p):
            if str(basis_list[j]).strip().lower() == "fpca":
                m_j = int(np.asarray(grid_X_O_list[j], dtype=float).ravel().size)
                fpca_caps.append(int(min(n_train_min, m_j)))

        if len(fpca_caps) > 0:
            Kx_max_fpca_eff = int(max(1, min(fpca_caps)))
    # Numeric SVD cap (optional but recommended)
    Kx_max_numeric_eff = None
    r_kept_by_cov = None

    K_probe = int(max(1, min(Kx_max_grid_eff, Kx_max_sample_eff)))

    if (tol_by_covariate is not None) and (tol_mode is not None):
        try:
            Kx_max_numeric_eff, r_kept_by_cov = _kx_max_numeric_from_svd_per_covariate(
                X_O_list,
                grid_X_O_list,
                basis_list,
                degree_list,
                K_probe,
                tol_mode=tol_mode,
                tol_by_covariate=tol_by_covariate,
            )
        except Exception:
            # If numeric probe fails, fall back to dimension/sample caps
            Kx_max_numeric_eff = None
            r_kept_by_cov = None

    if Kx_max_numeric_eff is None:
        if Kx_max_fpca_eff is None:
            Kx_max = max(1, min(Kx_max_grid_eff, Kx_max_sample_eff))
        else:
            Kx_max = max(1, min(Kx_max_grid_eff, Kx_max_sample_eff, int(Kx_max_fpca_eff)))
    else:
        if Kx_max_fpca_eff is None:
            Kx_max = max(
                1,
                min(
                    Kx_max_grid_eff,
                    Kx_max_sample_eff,
                    int(Kx_max_numeric_eff),
                ),
            )
        else:
            Kx_max = max(
                1,
                min(
                    Kx_max_grid_eff,
                    Kx_max_sample_eff,
                    int(Kx_max_numeric_eff),
                    int(Kx_max_fpca_eff),
                ),
            )
    Kx_values = list(range(1, Kx_max + 1))
    cv_means = []
    cv_stds = []

    # Build folds
    if mode == "classical":
        folds_O = make_folds(n_O, F, shuffle=shuffle, seed=seed)
        folds_A = None
    else:
        if stratify_by_environment:
            folds_O, folds_A = make_stratified_folds(n_O, n_A, F, shuffle=shuffle, seed=seed)
        else:
            # Not recommended, but allowed: same fold indices length must match both n_O and n_A
            folds_O = make_folds(n_O, F, shuffle=shuffle, seed=seed)
            folds_A = make_folds(n_A, F, shuffle=shuffle, seed=seed + 1000003)
    # ------------------------------------------------------------
    # Hard cap Kx_values by *actual* smallest training-fold size
    # for FPCA covariates. This avoids rare fold-size edge cases
    # (incl. stratified folds / uneven splits) where the earlier
    # conservative n_train_min calculation can still be too large.
    # ------------------------------------------------------------
    fpca_idx = [j for j in range(p) if str(basis_list[j]).strip().lower() == "fpca"]
    if len(fpca_idx) > 0:
        fold_caps = []
        for f in range(F):
            # O-side training size for this fold
            n_tr_O = int(n_O - int(np.asarray(folds_O[f]).size))

            if mode == "classical":
                # cap determined by O only
                cap_f = None
                for j in fpca_idx:
                    m_j = int(np.asarray(grid_X_O_list[j], dtype=float).ravel().size)
                    cap_j = int(min(n_tr_O, m_j))
                    cap_f = cap_j if cap_f is None else min(cap_f, cap_j)
                fold_caps.append(int(cap_f if cap_f is not None else 1))
            else:
                # robust/synthetic: must be feasible in BOTH O and A folds
                n_tr_A = int(n_A - int(np.asarray(folds_A[f]).size))
                cap_f = None
                for j in fpca_idx:
                    mO_j = int(np.asarray(grid_X_O_list[j], dtype=float).ravel().size)
                    mA_j = int(np.asarray(grid_X_A_list[j], dtype=float).ravel().size)
                    cap_j = int(min(n_tr_O, mO_j, n_tr_A, mA_j))
                    cap_f = cap_j if cap_f is None else min(cap_f, cap_j)
                fold_caps.append(int(cap_f if cap_f is not None else 1))

        Kx_max_fold_fpca = int(max(1, min(fold_caps))) if len(fold_caps) > 0 else 1

        # Apply fold-based FPCA cap to the global Kx_max and rebuild grid
        Kx_max = int(max(1, min(int(Kx_max), int(Kx_max_fold_fpca))))
        Kx_values = list(range(1, Kx_max + 1))
    for Kx in Kx_values:
        fold_risks = []

        for f in range(F):
            val_O = folds_O[f]
            tr_O = _complement_idx(n_O, val_O)

            X_O_tr = _subset_X_list(X_O_list, tr_O)
            X_O_va = _subset_X_list(X_O_list, val_O)
            Y_O_tr = _subset_rows(Y_O, tr_O)
            Y_O_va = _subset_rows(Y_O, val_O)

            if mode == "classical":
                # Build per-covariate K_list (FPCA requires K <= min(n_train, m))
                K_list = []
                for j in range(p):
                    Kj = int(Kx)
                    if str(basis_list[j]).strip().lower() == "fpca":
                        n_tr_j, m_tr_j = np.asarray(X_O_tr[j]).shape
                        Kj = min(Kj, int(min(n_tr_j, m_tr_j)))
                    K_list.append(int(Kj))

                if target_type == "scalar":
                    beta, info = classical_scalar_regression(
                        X_O_tr, grid_X_O_list, Y_O_tr.ravel(),
                        K_list, basis_list, degree_list,
                        tol_mode=tol_mode,
                        tol_by_covariate=tol_by_covariate,
                    )
                    muX_list = None
                    if isinstance(info, dict) and ("muX_list" in info):
                        muX_list = info.get("muX_list", None)
                    if muX_list is None:
                        muX_list = [np.mean(Xi, axis=0) for Xi in X_O_tr]
                    y_hat = predict_scalar(
                        X_O_va, grid_X_O_list, beta,
                        K_list, basis_list, degree_list,
                        center=True, muX_list=muX_list,
                    )
                    mse = compute_metrics_scalar(Y_O_va.ravel(), y_hat, p_effective=sum(K_list))["mse"]
                    fold_risks.append(float(mse))
                else:
                    B, _kern, info, _pd = classical_functional_regression(
                        X_O_tr, grid_X_O_list,
                        Y_O_tr, grid_Y_O,
                        K_list, basis_list, degree_list,
                        int(K_y), str(basis_y), degree_y
                    )
                    muX_list = None
                    muY = None
                    phi_Y = None
                    if isinstance(info, dict):
                        muX_list = info.get("muX_list", None)
                        muY = info.get("muY", None)
                        phi_Y = info.get("phi_Y", None)
                        phi_X_list = info.get("phi_X_list", None)
                    if muX_list is None:
                        muX_list = [np.mean(Xi, axis=0) for Xi in X_O_tr]
                    if muY is None:
                        muY = np.mean(Y_O_tr, axis=0)

                    Y_hat = predict_functional(
                        X_O_va, grid_X_O_list,
                        B, grid_Y_O,
                        K_list, basis_list, degree_list,
                        int(K_y), str(basis_y), degree_y,
                        center=True, muX_list=muX_list, muY=muY, phi_Y=phi_Y
                    )
                    imse = compute_metrics_functional(Y_O_va, Y_hat, grid_Y_O)["imse"]
                    fold_risks.append(float(imse))

            else:
                # robust / synthetic: folds for A too
                val_A = folds_A[f]
                tr_A = _complement_idx(n_A, val_A)

                X_A_tr = _subset_X_list(X_A_list, tr_A)
                X_A_va = _subset_X_list(X_A_list, val_A)
                Y_A_tr = _subset_rows(Y_A, tr_A)
                Y_A_va = _subset_rows(Y_A, val_A)

                # Build per-covariate K_list (FPCA requires K <= min(n_train, m) in BOTH envs)
                K_list = []
                for j in range(p):
                    Kj = int(Kx)
                    if str(basis_list[j]).strip().lower() == "fpca":
                        nO, mO = np.asarray(X_O_tr[j]).shape
                        nA, mA = np.asarray(X_A_tr[j]).shape
                        Kj_cap = int(min(min(nO, mO), min(nA, mA)))
                        Kj = min(Kj, Kj_cap)
                    K_list.append(int(Kj))
                gamma_used = float(gamma) if mode == "robust" else 1.0
                # ----------------------------------------------------------
                # IMPORTANT: Disable SVD score truncation during CV.
                # Rationale: truncation can change effective X-score dimension
                # inside a fold, which may break modular prediction checks.
                # Final fit after CV (in GUI) will still use the user cutoffs.
                # ----------------------------------------------------------
                tol_mode_cv = tol_mode
                tol_by_covariate_cv = tol_by_covariate
                if target_type == "functional":
                    tol_mode_cv = None
                    tol_by_covariate_cv = None
                if target_type == "scalar":
                    beta, info = robust_scalar_worstrisk(
                        X_O_tr, grid_X_O_list,
                        X_A_tr, grid_X_A_list,
                        Y_O_tr.ravel(), Y_A_tr.ravel(),
                        K_list, basis_list, degree_list,
                        gamma_used,
                        tol_mode=tol_mode_cv,
                        tol_by_covariate=tol_by_covariate_cv,
                    )

                    muX_O = None
                    muX_A = None
                    if isinstance(info, dict):
                        # robust may store different keys depending on your implementation
                        muX_O = info.get("muX_list_O", info.get("muX_list", None))
                        muX_A = info.get("muX_list_A", info.get("muX_list", None))
                    if muX_O is None:
                        muX_O = [np.mean(Xi, axis=0) for Xi in X_O_tr]
                    if muX_A is None:
                        muX_A = [np.mean(Xi, axis=0) for Xi in X_A_tr]

                    y_hat_O = predict_scalar(
                        X_O_va, grid_X_O_list, beta,
                        K_list, basis_list, degree_list,
                        center=True, muX_list=muX_O
                    )
                    y_hat_A = predict_scalar(
                        X_A_va, grid_X_A_list, beta,
                        K_list, basis_list, degree_list,
                        center=True, muX_list=muX_A
                    )
                    mse_O = compute_metrics_scalar(Y_O_va.ravel(), y_hat_O, p_effective=sum(K_list))["mse"]
                    mse_A = compute_metrics_scalar(Y_A_va.ravel(), y_hat_A, p_effective=sum(K_list))["mse"]
                    risk = gamma_used * float(mse_A) + (1.0 - gamma_used) * float(mse_O)
                    fold_risks.append(float(risk))

                else:
                    B, _kern, info, _pd = robust_functional_worstrisk(
                        X_O_tr, grid_X_O_list,
                        X_A_tr, grid_X_A_list,
                        Y_O_tr, Y_A_tr, grid_Y_O,
                        K_list, basis_list, degree_list,
                        int(K_y), str(basis_y), degree_y,
                        gamma_used,
                        tol_mode=tol_mode_cv,
                        tol_by_covariate=tol_by_covariate_cv,
                    )

                    muX_O = None
                    muX_A = None
                    muY_O = None
                    muY_A = None
                    phi_Y = None
                    if isinstance(info, dict):
                        muX_O = info.get("muX_list_O", info.get("muX_list", None))
                        muX_A = info.get("muX_list_A", info.get("muX_list", None))
                        muY_O = info.get("muY_O", info.get("muY", None))
                        muY_A = info.get("muY_A", info.get("muY", None))
                        phi_Y = info.get("phi_Y", None)

                    if muX_O is None:
                        muX_O = [np.mean(Xi, axis=0) for Xi in X_O_tr]
                    if muX_A is None:
                        muX_A = [np.mean(Xi, axis=0) for Xi in X_A_tr]
                    if muY_O is None:
                        muY_O = np.mean(Y_O_tr, axis=0)
                    if muY_A is None:
                        muY_A = np.mean(Y_A_tr, axis=0)
                    K_list_pred = K_list
                    if isinstance(info, dict) and ("K_list_eff" in info) and (info["K_list_eff"] is not None):
                        K_list_pred = [int(k) for k in info["K_list_eff"]]
                    phi_X_pred = None
                    if isinstance(info, dict):
                        phi_X_pred = info.get("phi_X_list", None)

                    Y_hat_O = predict_functional(
                        X_O_va, grid_X_O_list, B, grid_Y_O,
                        K_list_pred, basis_list, degree_list,
                        int(K_y), str(basis_y), degree_y,
                        center=True, muX_list=muX_O, muY=muY_O, phi_Y=phi_Y,
                        phi_X_list=phi_X_pred,
                    )

                    Y_hat_A = predict_functional(
                        X_A_va, grid_X_A_list, B, grid_Y_O,
                        K_list_pred, basis_list, degree_list,
                        int(K_y), str(basis_y), degree_y,
                        center=True, muX_list=muX_A, muY=muY_A, phi_Y=phi_Y,
                        phi_X_list=phi_X_pred,
                    )
                    imse_O = compute_metrics_functional(Y_O_va, Y_hat_O, grid_Y_O)["imse"]
                    imse_A = compute_metrics_functional(Y_A_va, Y_hat_A, grid_Y_O)["imse"]
                    risk = gamma_used * float(imse_A) + (1.0 - gamma_used) * float(imse_O)
                    fold_risks.append(float(risk))

        fold_risks = np.asarray(fold_risks, dtype=float)
        cv_means.append(float(np.mean(fold_risks)))
        cv_stds.append(float(np.std(fold_risks, ddof=1)) if fold_risks.size > 1 else 0.0)

    # Choose minimizer
    means = np.asarray(cv_means, dtype=float)
    best_idx = int(np.argmin(means))
    Kx_star = int(Kx_values[best_idx])

    log = {
        "Kx_values": Kx_values,
        "cv_mean": cv_means,
        "cv_std": cv_stds,
        "Kx_max": int(Kx_max),
        "Kx_max_grid": int(Kx_max_grid_eff),
        "Kx_max_sample": int(Kx_max_sample_eff),
        "Kx_max_fpca": (int(Kx_max_fpca_eff) if Kx_max_fpca_eff is not None else None),
        "F": int(F),
        "shuffle": bool(shuffle),
        "seed": int(seed),
        "mode": mode,
        "target_type": target_type,
        "stratify_by_environment": bool(stratify_by_environment),
        "gamma": float(gamma),
        "Kx_max_numeric": (int(Kx_max_numeric_eff) if Kx_max_numeric_eff is not None else None),
        "r_kept_by_covariate": (list(r_kept_by_cov) if r_kept_by_cov is not None else None),
    }
    return Kx_star, log