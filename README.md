# Bachelor's Thesis: Hydrostatic and Magnetohydrostatic Modelling of the Wilson Depression in Sunspots

This repository contains the code developed for my Bachelor's thesis in Mathematics at the University of Freiburg, written at the **Institute for Solar Physics (KIS)**, Freiburg.

The thesis itself is available here: **[Application of Finite Difference Method to Improve the Inference of Hydrostatic Plasma Pressure in Sunspots](Bachelorarbeit_Jannik_Mittnacht.pdf)** (PDF).

The vertical pressure stratification of the Quiet Sun and of a sunspot umbra is computed from temperature profiles by solving the hydrostatic equation for ln P as a second-order boundary value problem with finite differences. The magnetic field enters through horizontal pressure balance at the lower boundary. The optical depth τ follows from the continuum opacity, and the Wilson depression is the height difference of the τ = 1 levels.

---

## Repository Structure

```text
├── numerical_tools.py                  # Finite-difference tools (Appendix A of the thesis)
├── analytical_model.py                 # Analytical temperature model (Section 4.3.1, Figure 7)
├── mhd_model.py                        # Profiles from the 3D MHD simulation (Section 4.3.2, Figures 1b and 8)
├── cont_opac.py                        # Continuum opacity routine (see Acknowledgments)
├── Bachelorarbeit_Jannik_Mittnacht.pdf # The thesis (PDF)
└── README.md
```

### `numerical_tools.py`

The six functions listed in Appendix A of the thesis, with the same names:

| Function | Appendix | Purpose |
|---|---|---|
| `gaus` | A.1 | Gaussian elimination with partial pivoting |
| `berechne_gradient_2nd_order` | A.2 | First derivative, equidistant grid, second order |
| `berechne_gradient_2nd_order_variable` | A.3 | First derivative, variable grid, second order |
| `berechne_integration` | A.4 | Cumulative trapezoidal rule |
| `Stencil_Poisson_DC` | A.5 | Matrix assembly for u'' = S with Dirichlet conditions, equidistant grid |
| `Stencil_Poisson_DC_variable` | A.6 | Same for variable grids |

### `analytical_model.py`

Quiet Sun and umbra with the rational temperature profile T(z) = D0 / (z + D1). Computes the pressure profiles, the optical depth and the Wilson depression (133.8 km) shown in Figure 7.

### `mhd_model.py`

Horizontally averaged Quiet-Sun and umbral profiles from the 3D MHD sunspot simulation of Rempel (2012). Produces Figure 8 and the horizontal cut of Figure 1b. The simulation files (`*.dat`, unformatted Fortran binaries) are not included in this repository; the script reads them from the current working directory.

---

## Requirements

* Python 3
* NumPy (≥ 2.0)
* SciPy
* Matplotlib

## Usage

```bash
python analytical_model.py
python mhd_model.py        # requires the simulation files in the same folder
```

---

## Acknowledgments

* **Continuum opacity (`cont_opac.py`):** The routine for calculating continuum opacities was provided by [Andreu](https://andreuva.com/cv.html) as part of the research collaboration at the Institute for Solar Physics (KIS). It is a Python adaptation of the continuum opacity package of the [FIRTEZ-dz](https://www.leibniz-kis.de/de/forschung/sonnenphysik/service-1/firtez-dz/) code (Pastor Yabar, Borrero & Ruiz Cobo 2019, A&A 629, A24). All other code was developed by me.
* **AI assistance:** The code was cleaned up and documented after submission (translation of comments, removal of unused code, README) with the help of Claude (Anthropic). The numerical methods and their implementation are my own work.

---

## Errata

The following corrections apply to the submitted thesis:

* **Wilson (1774)** should read: Wilson, A. 1774, *Observations on the solar spots*, Philosophical Transactions of the Royal Society of London, 64, 1–30.
* **Figure 8 (Section 4.3.2):** The umbral profile labelled "Sunspot Integrated 2nd Order" was computed with the opposite sign of the source term of Eq. (2.12) (see the note in `mhd_model.py`). With the correct sign, the boundary value problem reproduces hydrostatic equilibrium. The umbral τ = 1 level at −383.6 km is taken from the optical depth of the MHD simulation itself and is therefore not a result of the boundary value problem.

---

## License

This project is licensed under the GNU General Public License v2.0 (see `LICENSE`), consistent with the license of FIRTEZ-dz.

---

## Author

**Jannik Alexander Mittnacht**
[GitHub Profile](https://github.com/JannikMittnacht)
