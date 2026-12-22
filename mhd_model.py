# -*- coding: utf-8 -*-
"""
Quiet-Sun and umbral pressure profiles based on the 3D MHD sunspot
simulation of Rempel (2012) (Section 4.3.2 and Figures 1b and 8 of the thesis).

Temperature, pressure, optical depth and magnetic field are averaged
horizontally over a Quiet-Sun and an umbral region. The height axis is
shifted so that z = 0 is the tau = 1 level of the averaged Quiet Sun.
Two umbral pressure profiles are computed:

* "Integrated": hydrostatic equilibrium integrated downwards from the
  Quiet-Sun pressure at the top of the box.
* "Model": (ln P)'' = S solved with the finite-difference method and
  Dirichlet conditions, bottom = Quiet-Sun pressure minus B^2 / (8 pi),
  top = Quiet-Sun pressure.

The simulation files (*.dat, unformatted Fortran binaries) are not part of
the repository; the script reads them from the current working directory.

@author: Jannik Mittnacht
"""
import glob
import os

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.io import FortranFile

import numerical_tools as nt

# =============================================================================
# Constants (cgs)
# =============================================================================
g = 2.74E04     # solar surface gravity
K_B = 1.38E-16  # Boltzmann constant
m_H = 1.67E-24  # mass of a hydrogen atom
mu = 1.3        # mean molecular weight

PIXEL_TO_KM = 8.0
N_Z_PIXELS = 192
FORTRAN_SHAPE = (512, 512, 192)   # (nx, ny, nz) in Fortran order

# =============================================================================
# Load the Fortran binaries
# =============================================================================
data_files = glob.glob("*.dat")   # all .dat files in the current folder
all_data = {}

for data_file in data_files:
    name = os.path.splitext(data_file)[0]
    try:
        with FortranFile(data_file, 'r') as f:
            flat_data = f.read_reals(dtype=np.float32)
            # arrays are indexed as [z, y, x] after the transposition
            all_data[name] = flat_data.reshape(FORTRAN_SHAPE, order='F').transpose(2, 1, 0)
    except Exception as e:
        print(f"Error reading binary file {data_file}: {e}")

T = all_data["temp_f90_binned_noz_nx512_ny512_nz192"]
P = all_data["pres_f90_binned_noz_nx512_ny512_nz192"]
tau = all_data["tau5_f90_binned_noz_nx512_ny512_nz192"]
Bx = all_data["magx_f90_binned_noz_nx512_ny512_nz192"]
By = all_data["magy_f90_binned_noz_nx512_ny512_nz192"]
Bz = all_data["magz_f90_binned_noz_nx512_ny512_nz192"]

B_sq = Bx**2 + By**2 + Bz**2

# =============================================================================
# Horizontally averaged profiles
# =============================================================================
z_km = np.arange(N_Z_PIXELS) * PIXEL_TO_KM

# Quiet Sun (QS)
T_QS = np.mean(T[:, 482:512, 0:30], axis=(1, 2))
tau_QS = np.mean(tau[:, 482:512, 0:30], axis=(1, 2))
P_log10_QS = np.log10(P[:, 482:512, 0:30])
P_QS = 10 ** np.mean(P_log10_QS, axis=(1, 2))

# Sunspot umbra (SP)
T_SP = np.mean(T[:, 241:271, 241:271], axis=(1, 2))
tau_SP = np.mean(tau[:, 241:271, 241:271], axis=(1, 2))
P_log10_SP = np.log10(P[:, 241:271, 241:271])
P_SP_data = 10 ** np.mean(P_log10_SP, axis=(1, 2))
B_sq_SP = np.mean(B_sq[:, 241:271, 241:271], axis=(1, 2))
P_mag_profile = B_sq_SP / (8 * np.pi)

# =============================================================================
# Zero point of the height axis: tau = 1 of the Quiet Sun
# =============================================================================
tau_target = 1   # visible surface

# arrays reversed because np.interp needs increasing values
z_raw_tau1_QS = np.interp(tau_target, tau_QS[::-1], z_km[::-1])
z_raw_tau1_SP = np.interp(tau_target, tau_SP[::-1], z_km[::-1])

z_km_0 = z_km - z_raw_tau1_QS

z_tau1_QS = 0                                # by definition
# The umbral tau = 1 level (and thus the Wilson depression) is taken
# from the optical depth of the simulation itself.
z_tau1_SP = z_raw_tau1_SP - z_raw_tau1_QS    # minus the Wilson depression

z_cm = z_km_0 * 1E5
dz = z_cm[1] - z_cm[0]

idx_z0 = np.argmin(np.abs(z_km_0))                 # QS surface
idx_SP_0 = np.argmin(np.abs(z_km_0 - z_tau1_SP))   # umbral surface

P_surface_QS = P_QS[idx_z0]

print("\n================== Input data ==================")
print(f"Height axis shifted by:                  {z_raw_tau1_QS:.1f} km")
print(f"QS pressure at z = 0 (tau = 1):          {P_surface_QS:.2E}")

# =============================================================================
# Boundary values
# =============================================================================
C = - (mu * m_H * g) / K_B   # d ln P / dz = C / T

P_0_QS = P_QS[idx_SP_0]      # bottom of the grid (umbral tau = 1)
P_N_QS = P_QS[-1]            # top of the grid

P_mag = P_mag_profile[idx_SP_0]

P_0_SP = P_0_QS - P_mag
P_N_SP = P_N_QS

print(f"QS pressure at the grid bottom:          {P_0_QS:.2E}")
print(f"Magnetic pressure (P_mag):               {P_mag:.2E}")
print(f"Umbral pressure at the grid bottom:      {P_0_SP:.2E}")
print("================================================")

# =============================================================================
# Umbral pressure profiles
# =============================================================================
z_cm_cut = z_cm[idx_SP_0:]

# "Integrated": hydrostatic equilibrium integrated downwards from the top
integrand_SP = C / T_SP[idx_SP_0:]
integral = - nt.berechne_integration(integrand_SP[::-1], z_cm_cut[::-1])
P_SP_integrated = (P_N_QS * np.exp(integral))[::-1]

# "Model": finite-difference solution of (ln P)'' = S
source_SP = C * nt.berechne_gradient_2nd_order((1 / T_SP), z_cm)
source_SP_cut = source_SP[idx_SP_0:]
n_SP = len(z_cm_cut)

# NOTE: The source term enters with a minus sign here, whereas Eq. (2.12)
# and analytical_model.py use +source. This sign was used for Figure 8 of
# the thesis and is kept for reproducibility. With +source the boundary
# value problem reproduces hydrostatic equilibrium (see README, Errata).
A_SP, b_SP = nt.Stencil_Poisson_DC(n_SP, dz, np.log(P_0_SP), np.log(P_N_SP), -source_SP_cut)
P_SP_model = np.exp(nt.gaus(A_SP, b_SP))

# Height at which the integrated profile reaches the umbral pressure of the
# simulation at the umbral tau = 1 level
target_pressure = P_SP_data[idx_SP_0]
idx_match = np.argmin(np.abs(P_SP_integrated - target_pressure))
z_tau1_SP_integrated = z_km_0[idx_SP_0 + idx_match]

# =============================================================================
# Figure 8: pressure and temperature profiles
# =============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Left: pressure profiles
ax1.plot(z_km_0[idx_SP_0:], P_QS[idx_SP_0:], color="red", lw=2.5, label="Quiet Sun")
ax1.plot(z_km_0[idx_SP_0:], P_SP_integrated, color="cyan", lw=2.5, label="Sunspot Integrated 1st Order")
ax1.plot(z_km_0[idx_SP_0:], P_SP_model, color="blue", lw=2.5, label="Sunspot Integrated 2nd Order")
ax1.set_yscale("log")

ax1.scatter(z_tau1_QS, np.interp(z_tau1_QS, z_km_0, P_QS), color="darkred", marker="X", s=60, zorder=5,
            label=r"$\tau=1$ QS (0 km)")
ax1.scatter(z_tau1_SP_integrated, P_SP_integrated[idx_match], color="darkturquoise", marker="X", s=60, zorder=5,
            label=fr"$\tau=1$ SP {z_tau1_SP_integrated:.1f} km")
ax1.scatter(z_tau1_SP, P_SP_model[0], color="darkblue", marker="X", s=60, zorder=5,
            label=fr"$\tau=1$ SP {z_tau1_SP:.1f} km")

ax1.axvline(x=0, color="gray", linestyle=":", alpha=0.4)
ax1.axvline(x=z_tau1_SP, color="gray", linestyle=":", alpha=0.4)
ax1.axvline(x=z_tau1_SP_integrated, color="gray", linestyle=":", alpha=0.4)
ax1.set_xlabel("$z$ (km)", fontsize=18)
ax1.set_ylabel("Average pressure (dyn/cm²)", fontsize=18)
ax1.grid(True, which="both", linestyle=":", alpha=0.6)
ax1.tick_params(axis='both', which='major', labelsize=14)
ax1.legend(fontsize=14, loc="best")

# Right: temperature profiles
ax2.plot(z_km_0, T_QS, color="red", lw=2, linestyle="-", label="Quiet Sun")
ax2.plot(z_km_0, T_SP, color="blue", lw=2.5, label="Sunspot (Umbra)")

ax2.scatter(z_tau1_QS, np.interp(z_tau1_QS, z_km_0, T_QS), color="darkred", marker="X", s=50, zorder=5)
ax2.scatter(z_tau1_SP, np.interp(z_tau1_SP, z_km_0, T_SP), color="darkblue", marker="X", s=50, zorder=5)

ax2.axvline(x=0, color="gray", linestyle=":", alpha=0.4)
ax2.axvline(x=z_tau1_SP, color="gray", linestyle=":", alpha=0.4)
ax2.set_xlabel("$z$ (km)", fontsize=18)
ax2.set_ylabel("Average temperature (K)", fontsize=18)
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.tick_params(axis='both', which='major', labelsize=14)
ax2.legend(fontsize=14, loc="best")

plt.tight_layout()

# =============================================================================
# Figure 1b: horizontal cut (x-y plane) at the QS surface z = 0
# =============================================================================
z_index = idx_z0

T_xy = T[z_index, :, :]
P_mag_xy = B_sq[z_index, :, :] / (8 * np.pi)

x_km = np.arange(512) * PIXEL_TO_KM
y_km = np.arange(512) * PIXEL_TO_KM

fig_xy, (ax_T, ax_B) = plt.subplots(1, 2, figsize=(14, 6))

# Left: temperature
im_T = ax_T.imshow(T_xy, origin='lower', cmap='hot',
                   extent=[x_km[0], x_km[-1], y_km[0], y_km[-1]])
ax_T.set_xlabel("$x$ (km)", fontsize=18)
ax_T.set_ylabel("$y$ (km)", fontsize=18)
cax_T = make_axes_locatable(ax_T).append_axes("right", size="5%", pad=0.1)
fig_xy.colorbar(im_T, cax=cax_T).set_label("Temperature (K)", fontsize=18)

# Right: magnetic pressure
im_B = ax_B.imshow(P_mag_xy, origin='lower', cmap='viridis',
                   extent=[x_km[0], x_km[-1], y_km[0], y_km[-1]])
ax_B.set_xlabel("$x$ (km)", fontsize=18)
ax_B.set_ylabel("$y$ (km)", fontsize=18)
cax_B = make_axes_locatable(ax_B).append_axes("right", size="5%", pad=0.1)
fig_xy.colorbar(im_B, cax=cax_B).set_label("Magnetic Pressure (dyn/cm²)", fontsize=18)

plt.tight_layout()
plt.savefig("horizontal_slice_z0.pdf", format="pdf", bbox_inches="tight")

plt.show()
