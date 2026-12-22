# -*- coding: utf-8 -*-
"""
Numerical tools for the Bachelor's thesis
"Application of Finite Difference Method to Improve the Inference of
Hydrostatic Plasma Pressure in Sunspots" (J. A. Mittnacht, Freiburg 2026).

The functions correspond to the listings in Appendix A of the thesis:

    A.1  gaus                                  Gaussian elimination with partial pivoting
    A.2  berechne_gradient_2nd_order           first derivative, equidistant grid
    A.3  berechne_gradient_2nd_order_variable  first derivative, variable grid
    A.4  berechne_integration                  cumulative trapezoidal rule
    A.5  Stencil_Poisson_DC                    matrix assembly, equidistant grid
    A.6  Stencil_Poisson_DC_variable           matrix assembly, variable grid

@author: Jannik Mittnacht
"""
import numpy as np


# =============================================================================
# A.1 Gaussian elimination
# =============================================================================
def gaus(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting.

    A : matrix (n x n), b : right-hand side (n). Returns the solution x.
    """
    n = len(b)
    # Create augmented matrix [A|b]
    M = np.column_stack((A.astype(float), b.astype(float)))

    for i in range(n):
        # 1. Pivoting: search for the maximum entry in the current column
        max_row = np.argmax(np.abs(M[i:, i])) + i
        M[[i, max_row]] = M[[max_row, i]]

        # 2. Forward elimination
        for j in range(i + 1, n):
            faktor = M[j, i] / M[i, i]
            M[j, i:] -= faktor * M[i, i:]

    # 3. Backward substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, n] - np.dot(M[i, i+1:n], x[i+1:n])) / M[i, i]

    return x


# =============================================================================
# A.2 Numerical differentiation on equidistant grids
# =============================================================================
def berechne_gradient_2nd_order(P, Gitter):
    """First derivative of P on an equidistant grid, second order.

    Central differences in the interior, one-sided three-point stencils
    at both boundaries (Sections 3.1 and 3.5.1).
    """
    n = len(Gitter)
    dz = Gitter[1] - Gitter[0]
    grad = np.zeros(n)

    # 1. Forward boundary stencil (2nd order)
    grad[0] = (-3*P[0] + 4*P[1] - P[2]) / (2*dz)

    # 2. Interior domain (central, 2nd order)
    for i in range(1, n-1):
        grad[i] = (P[i+1] - P[i-1]) / (2*dz)

    # 3. Backward boundary stencil (2nd order)
    grad[-1] = (3*P[-1] - 4*P[-2] + P[-3]) / (2*dz)

    return grad


# =============================================================================
# A.3 Numerical differentiation on variable grids
# =============================================================================
def berechne_gradient_2nd_order_variable(P, Gitter):
    """First derivative of P on a variable grid, second order.

    Asymmetric three-point formula in the interior (Eq. 3.28) and
    one-sided three-point stencils at both boundaries (Section 3.5.2).
    """
    n = len(Gitter)
    grad = np.zeros(n)
    h = np.diff(Gitter)
    h_l = h[:-1]  # steps to the left  (i = 1 to n-2)
    h_r = h[1:]   # steps to the right (i = 1 to n-2)

    Nenner = h_l * h_r * (h_l + h_r)
    grad[1:-1] = (h_l**2 * P[2:] + (h_r**2 - h_l**2) * P[1:-1] - h_r**2 * P[:-2]) / Nenner

    # Boundary layer start
    h1 = h[0]
    h2 = h[1]
    w0 = (-2 * h1 - h2) / (h1 * (h1 + h2))
    w1 = (h1 + h2) / (h1 * h2)
    w2 = -h1 / (h2 * (h1 + h2))
    grad[0] = w0 * P[0] + w1 * P[1] + w2 * P[2]

    # Boundary layer end
    hA = h[-1]
    hB = h[-2]
    w_last = (2 * hA + hB) / (hA * (hA + hB))
    w_prev1 = -(hA + hB) / (hA * hB)
    w_prev2 = hA / (hB * (hA + hB))
    grad[-1] = w_last * P[-1] + w_prev1 * P[-2] + w_prev2 * P[-3]

    return grad


# =============================================================================
# A.4 Cumulative numerical integration
# =============================================================================
def berechne_integration(Werte_ueber_die_Integriert_wird, Gitter):
    """Cumulative integral with the composite trapezoidal rule (Section 3.6).

    The integral is accumulated in the order of the given points, starting
    with 0 at the first point; step sizes are taken as |x_{i+1} - x_i|,
    so variable grids are supported.
    """
    x = Gitter
    y = Werte_ueber_die_Integriert_wird
    l_kum = len(y)
    tau = np.zeros(l_kum)

    # Initial value
    tau[0] = 0.0

    # Iterative summation over subintervals
    for i in range(0, l_kum - 1):
        # Dynamic step size for variable grids
        dx = np.abs(x[i+1] - x[i])
        # Area of the local trapezoid
        Flaeche = 0.5 * (y[i] + y[i+1]) * dx
        # Cumulative summation
        tau[i+1] = tau[i] + Flaeche

    return tau


# =============================================================================
# A.5 Matrix assembly for uniform grids
# =============================================================================
def Stencil_Poisson_DC(Anzahl_Stuetzstellen, Abstand_der_Stuetzstellen,
                       Anfangswert_Druck, Endwert_Druck, quellterm):
    """Linear system for u'' = S on an equidistant grid (Sections 3.3 and 3.7).

    Dirichlet conditions u_0 = Anfangswert_Druck (bottom) and
    u_{n-1} = Endwert_Druck (top); interior rows
    u_{i-1} - 2 u_i + u_{i+1} = S_i dz^2. Returns (A, b).
    """
    size = Anzahl_Stuetzstellen
    dz = Abstand_der_Stuetzstellen
    A = np.zeros((size, size))
    b = np.zeros(size)

    # Dirichlet boundary condition at the lower boundary (i = 0)
    A[0, 0] = 1.0
    b[0] = Anfangswert_Druck

    # Dirichlet boundary condition at the upper boundary (i = n-1)
    A[-1, -1] = 1.0
    b[-1] = Endwert_Druck

    # Assembly of the interior nodes via a 3-point central stencil
    for i in range(1, size - 1):
        A[i, i-1] = 1.0
        A[i, i] = -2.0
        A[i, i+1] = 1.0
        b[i] = quellterm[i] * (dz**2)

    return A, b


# =============================================================================
# A.6 Matrix assembly for non-uniform variable grids
# =============================================================================
def Stencil_Poisson_DC_variable(Anzahl_Stuetzstellen, Stuetzstellen_Gitter,
                                Anfangswert_Druck, Endwert_Druck, quellterm):
    """Linear system for u'' = S on a variable grid (Section 3.8, Eq. 3.27).

    Dirichlet conditions at both ends as in Stencil_Poisson_DC; the
    interior rows use the asymmetric three-point stencil. Returns (A, b).
    """
    size = Anzahl_Stuetzstellen
    A = np.zeros((size, size))
    b = np.zeros(size)

    # Dirichlet boundary condition at the lower boundary (i = 0)
    A[0, 0] = 1.0
    b[0] = Anfangswert_Druck

    # Dirichlet boundary condition at the upper boundary (i = n-1)
    A[-1, -1] = 1.0
    b[-1] = Endwert_Druck

    # Dynamic assembly of the interior nodes for variable step sizes
    for i in range(1, size - 1):
        dz_1 = Stuetzstellen_Gitter[i] - Stuetzstellen_Gitter[i-1]
        dz_2 = Stuetzstellen_Gitter[i+1] - Stuetzstellen_Gitter[i]

        # Computation of asymmetric second-order weights
        A[i, i-1] = 2.0 / (dz_1 * (dz_1 + dz_2))
        A[i, i] = -2.0 / (dz_1 * dz_2)
        A[i, i+1] = 2.0 / (dz_2 * (dz_1 + dz_2))

        b[i] = quellterm[i]

    return A, b
