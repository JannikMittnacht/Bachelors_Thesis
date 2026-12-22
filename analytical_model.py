# -*- coding: utf-8 -*-
"""
Pressure stratification of the Quiet Sun and a sunspot umbra for the
analytical (rational) temperature model, and the resulting Wilson
depression (Section 4.3.1 and Figure 7 of the thesis).

Both temperature profiles have the form T(z) = D0 / (z + D1). The equation
(ln P)'' = S(z) (Eq. 2.12) is solved with the finite-difference method and
Dirichlet boundary conditions at both ends:

* Quiet Sun: boundary values from hydrostatic integration, starting at
  P = 1.5e5 dyn/cm^2 at z = 0.
* Umbra: bottom value = Quiet-Sun value minus the magnetic pressure
  B^2 / (8 pi) with B = 3000 G, top value = Quiet-Sun top value.

The optical depth is computed from the continuum opacity at 5000 A
(cont_opac.py) and the Wilson depression is the height difference of
the tau = 1 levels.

@author: Jannik Mittnacht
"""
# =============================================================================
# External modules / credits:
# The continuum opacity module (cont_opac.py) was kindly provided by
# Andreu (https://andreuva.com/cv.html) in the framework of the
# research at the Institute for Solar Physics (KIS).
# =============================================================================
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

import cont_opac
import numerical_tools as nt

# =============================================================================
# Constants (cgs)
# =============================================================================
g = 2.74E04     # solar surface gravity
K_B = 1.38E-16  # Boltzmann constant
m_H = 1.67E-24  # mass of a hydrogen atom
mu = 1.3        # mean molecular weight
lambda0 = 5000  # wavelength for the continuum opacity [Angstrom]

# =============================================================================
# Grid
# =============================================================================
z_min_km = -500
z_max_km = 500
n_points = 1000

z_km = np.linspace(z_min_km, z_max_km, n_points)
z_cm = z_km * 1E5
dz = z_cm[1] - z_cm[0]
n = len(z_cm)
z_max_cm = z_cm[-1]

# Reference gas pressure of the Quiet Sun at the visible surface z = 0
P_surface_QS = 1.5E05

# =============================================================================
# Temperature profiles T(z) = D0 / (z + D1)
# =============================================================================
# Quiet Sun
T_bottom_QS = 7000
T_top_QS = 4000
D_1_QS = z_max_cm * ((T_top_QS) / (T_bottom_QS - T_top_QS))
D_0_QS = T_bottom_QS * D_1_QS
T_QS = D_0_QS / (z_cm + D_1_QS)

# Umbra
T_bottom_U = 4000
T_top_U = 3000
D_1_U = z_max_cm * ((T_top_U) / (T_bottom_U - T_top_U))
D_0_U = T_bottom_U * D_1_U
T_U = D_0_U / (z_cm + D_1_U)

# =============================================================================
# Boundary values
# =============================================================================
C = - (mu * m_H * g) / K_B   # d ln P / dz = C / T

# Magnetic pressure in the umbra
B = 3000
P_mag = (B**2) / (8 * np.pi)

# Quiet Sun: hydrostatic integration from z = 0 down to the bottom and up to the top
integrand = C / T_QS
idx_z0 = np.argmin(np.abs(z_km))

integral_bottom = np.trapezoid(integrand[0:idx_z0+1], z_cm[0:idx_z0+1])
P_0_QS = P_surface_QS * np.exp(-integral_bottom)

integral_top = np.trapezoid(integrand[idx_z0:], z_cm[idx_z0:])
P_N_QS = P_surface_QS * np.exp(integral_top)

# Umbra: horizontal pressure balance at the bottom, same value at the top
P_0_U = P_0_QS - P_mag
P_N_U = P_N_QS

# =============================================================================
# Finite-difference solution of (ln P)'' = S
# =============================================================================
# Source terms from the analytical temperature profiles
source_QS = C * nt.berechne_gradient_2nd_order((1 / T_QS), z_cm)
source_U = C * nt.berechne_gradient_2nd_order((1 / T_U), z_cm)

# Quiet Sun
A_QS, b_QS = nt.Stencil_Poisson_DC(n, dz, np.log(P_0_QS), np.log(P_N_QS), source_QS)
P_QS = np.exp(nt.gaus(A_QS, b_QS))

# Umbra
A_U, b_U = nt.Stencil_Poisson_DC(n, dz, np.log(P_0_U), np.log(P_N_U), source_U)
P_U = np.exp(nt.gaus(A_U, b_U))

print("\n=== Pressure check ===")
print(f"Target P_gas_QS (z = 0):           {P_surface_QS:.2e} dyn/cm²")
print(f"P_umbra at the bottom (z = -500 km): {P_U[0]:.2e} dyn/cm²")
print(f"P_umbra at the top    (z =  500 km): {P_U[-1]:.2e} dyn/cm²")

# Height at which the umbra reaches the Quiet-Sun surface pressure
# (arrays reversed because np.interp needs increasing values)
z_surface_umbra = np.interp(P_surface_QS, P_U[::-1], z_km[::-1])
print(f"Umbra reaches P_gas_QS(z = 0) at z = {z_surface_umbra:.1f} km")

# =============================================================================
# Optical depth from the continuum opacity
# =============================================================================
opacity_QS = np.zeros(n)
opacity_U = np.zeros(n)

for c in range(0, n):
    opacity_QS[c] = cont_opac.get_continuum_opacity(T_QS[c], P_QS[c], lambda0)[0]
    opacity_U[c] = cont_opac.get_continuum_opacity(T_U[c], P_U[c], lambda0)[0]

# Integrate from the top downwards, starting with tau_top at the upper boundary
tau_top = 10**-4
z_cm_rev = z_cm[::-1]

tau_QS = cumulative_trapezoid(opacity_QS[::-1], z_cm_rev)
tau_profile_QS = np.concatenate(([tau_top], tau_top - tau_QS))[::-1]

tau_U = cumulative_trapezoid(opacity_U[::-1], z_cm_rev)
tau_profile_U = np.concatenate(([tau_top], tau_top - tau_U))[::-1]

# Heights of the tau = 1 levels
tau_target = 1.0
z_tau1_QS = np.interp(tau_target, tau_profile_QS[::-1], z_km[::-1])
z_tau1_U = np.interp(tau_target, tau_profile_U[::-1], z_km[::-1])

wilson_depression_tau = z_tau1_QS - z_tau1_U

print("\n=== Optical surfaces (tau = 1) ===")
print(f"Quiet Sun: z = {z_tau1_QS:.2f} km")
print(f"Umbra:     z = {z_tau1_U:.2f} km")
print(f"Wilson depression: {wilson_depression_tau:.1f} km\n")

# =============================================================================
# Figure 7
# =============================================================================
plt.figure(figsize=(14, 6))

# Left: pressure profiles (log scale)
plt.subplot(1, 2, 1)
plt.plot(z_km, P_QS, 'r-', label="Quiet Sun (QS)", linewidth=2)
plt.plot(z_km, P_U, 'b--', label="Sunspot (Umbra)", linewidth=2)

plt.scatter(0, P_surface_QS, color='salmon', s=30, zorder=5)
plt.scatter(x=z_surface_umbra, y=P_surface_QS, color='blue', s=30, zorder=5)
plt.axvline(x=z_tau1_QS, color='red', linestyle=':', alpha=0.5, label=f'Visible QS-Surface ({z_tau1_QS:.1f} km)')
plt.axvline(x=0, color='salmon', linestyle=':', alpha=0.5, label='Visible QS-Surface ($P_{gas}(z=0)$)')
plt.axvline(x=z_surface_umbra, color='blue', linestyle=':', alpha=0.5, label=f'Visible Umbra-Surface ({z_surface_umbra:.1f} km)')
plt.axhline(y=P_surface_QS, color='gray', linestyle=':', alpha=0.5)

P_tau1_QS = np.interp(z_tau1_QS, z_km, P_QS)
P_tau1_U = np.interp(z_tau1_U, z_km, P_U)
plt.scatter(z_tau1_QS, P_tau1_QS, color='darkred', marker='X', s=50, zorder=6, label=r'$\tau=1$ (QS)')
plt.scatter(z_tau1_U, P_tau1_U, color='darkblue', marker='X', s=50, zorder=6, label=r'$\tau=1$ (Umbra)')

plt.xlabel(r'Height $z$ [km]', fontsize=18)
plt.ylabel(r'Pressure $P$ [dyn cm$^{-2}$]', fontsize=18)
plt.yscale('log')
plt.grid(True, which="both", ls="-", alpha=0.1)
plt.legend(fontsize=14, loc="lower left")
plt.tick_params(axis='both', which='major', labelsize=14)

# Right: temperature profiles
plt.subplot(1, 2, 2)
plt.plot(z_km, T_QS, 'r-', label="Quiet Sun (QS)", linewidth=2)
plt.plot(z_km, T_U, 'b--', label="Sunspot (Umbra)", linewidth=2)

plt.axvline(x=z_tau1_QS, color='darkred', linestyle=':', alpha=0.7, label=fr'QS $ \tau = 1$ ({z_tau1_QS:.1f} km)')
plt.axvline(x=z_tau1_U, color='darkblue', linestyle=':', alpha=0.7, label=fr'Umbra $ \tau = 1$ ({z_tau1_U:.1f} km)')
plt.axhline(y=T_top_QS, color='gray', linestyle=':', alpha=0.5)

T_tau1_QS = np.interp(z_tau1_QS, z_km, T_QS)
T_tau1_U = np.interp(z_tau1_U, z_km, T_U)
plt.scatter(z_tau1_QS, T_tau1_QS, color='darkred', marker='X', s=60, zorder=5)
plt.scatter(z_tau1_U, T_tau1_U, color='darkblue', marker='X', s=60, zorder=5)

plt.xlabel(r'Height $z$ [km]', fontsize=18)
plt.ylabel(r'Temperature $T$ [K]', fontsize=18)
plt.grid(True, which="both", alpha=0.2)
plt.legend(fontsize=18, loc="upper right")
plt.tick_params(axis='both', which='major', labelsize=14)

plt.tight_layout()
plt.show()
