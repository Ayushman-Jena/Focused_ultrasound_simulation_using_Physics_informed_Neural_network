"""
Module 03: Westervelt Equation — Nonlinear Acoustic Propagation
===============================================================
The Westervelt equation describes nonlinear acoustic wave propagation:

  ∇²p - (1/c²) ∂²p/∂t² + (δ/c⁴) ∂³p/∂t³ + (β/ρc⁴) ∂²p²/∂t² = 0

In frequency domain (harmonic expansion at n·ω):
  P_n(x,y,z) solved via KZK (Khokhlov-Zabolotskaya-Kuznetsov) approximation
  for focused beams in the paraxial limit.

KZK equation (parabolic approximation, propagation along z):
  ∂p/∂z = c/(2) ∫∫ ∂²p/∂τ² dt  (diffraction)
          + (δ/2c³) ∂²p/∂τ²     (absorption)
          + (β/ρc³) p ∂p/∂τ     (nonlinearity)

Implemented via:
1. Finite Difference frequency-domain solver (KZK quasi-linear)
2. Harmonic cascade (fundamental + 2nd + 3rd harmonic)
3. Tissue absorption with power-law frequency dependence
"""

import numpy as np
from scipy.fft import fft, ifft, fftfreq
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mod_1 import (
    AcousticMaterial,
    build_acoustic_database,
    DEFAULT_HEAD,
    DEFAULT_TRANSDUCER,
    get_layer_interfaces
)


# ---------------------------------------------------------------------------
# Absorption model: power-law frequency dependence
# ---------------------------------------------------------------------------

def absorption_Np_m(mat: AcousticMaterial, f: float) -> float:
    """
    Frequency-dependent absorption coefficient [Np/m].
    Uses power-law: α(f) = α₀ · f^y
    """
    f_MHz = f / 1e6
    return mat.alpha_Np_per_m_per_MHz * (f_MHz ** mat.alpha_power)


def thermoviscous_coefficient(mat: AcousticMaterial, f: float) -> float:
    """
    Thermoviscous diffusivity δ [m²/s]:
    δ = 2 α c³ / ω²
    """
    omega = 2 * np.pi * f
    alpha = absorption_Np_m(mat, f)
    return 2 * alpha * mat.c**3 / omega**2


# ---------------------------------------------------------------------------
# 1D Westervelt (quasi-linear, frequency domain, layered medium)
# ---------------------------------------------------------------------------

def westervelt_1d_layered(
    z_arr: np.ndarray,
    p0_Pa: float,
    f0: float,
    layer_stack: list,
    n_harmonics: int = 3
) -> dict:
    """
    Solve the Westervelt equation in 1D through layered media.
    Uses harmonic balance: P = Σ P_n exp(i n ω t)

    For each harmonic n, solves the Helmholtz-like ODE:
      d²P_n/dz² + k_n² P_n = -Q_n (source from nonlinear coupling)

    where k_n = n·ω/c(z) + i·n·α(z) (complex wavenumber)

    Parameters
    ----------
    z_arr       : spatial grid [m]
    p0_Pa       : source pressure amplitude [Pa]
    f0          : fundamental frequency [Hz]
    layer_stack : list of (AcousticMaterial, z_start, z_end)
    n_harmonics : number of harmonics to compute

    Returns
    -------
    dict: {'z': array, 'P1':array, 'P2':array, ..., 'P_total':array}
    """
    omega0 = 2 * np.pi * f0
    Nz = len(z_arr)
    dz = z_arr[1] - z_arr[0] if Nz > 1 else 1e-3

    # Map each z point to a material
    def get_material_at_z(z_val):
        z_cumulative = 0.0
        for (mat, thickness) in layer_stack:
            z_cumulative += thickness
            if z_val <= z_cumulative + 1e-10:
                return mat
        return layer_stack[-1][0]

    # Build material arrays
    c_arr   = np.array([get_material_at_z(z).c for z in z_arr])
    rho_arr = np.array([get_material_at_z(z).rho for z in z_arr])
    beta_arr= np.array([get_material_at_z(z).beta() for z in z_arr])
    alpha_arr = np.array([absorption_Np_m(get_material_at_z(z), f0) for z in z_arr])

    # Harmonic solutions P_n(z)
    P_harmonics = {}

    P_prev = None  # previous harmonic for nonlinear source

    for n in range(1, n_harmonics + 1):
        fn = n * f0
        omega_n = n * omega0

        # Complex wavenumber: k_n = n·ω/c + i·n^y · α (power law)
        alpha_n = alpha_arr * (n ** layer_stack[0][0].alpha_power)
        k_n = omega_n / c_arr + 1j * alpha_n

        # Nonlinear source term (convolution of lower harmonics)
        if n == 1:
            Q_n = np.zeros(Nz, dtype=complex)
        else:
            # Second harmonic source from P1²
            if n == 2 and 1 in P_harmonics:
                P1 = P_harmonics[1]
                beta_eff = beta_arr / (rho_arr * c_arr**4)
                Q_n = -beta_eff * omega_n**2 * P1**2 / (2 * c_arr**2)
            elif n == 3 and 1 in P_harmonics and 2 in P_harmonics:
                P1 = P_harmonics[1]
                P2 = P_harmonics[2]
                beta_eff = beta_arr / (rho_arr * c_arr**4)
                Q_n = -beta_eff * omega_n**2 * P1 * P2 / c_arr**2
            else:
                Q_n = np.zeros(Nz, dtype=complex)

        # Solve Helmholtz ODE with FDM:
        # (P_{j+1} - 2P_j + P_{j-1})/dz² + k_n²(z_j) P_j = Q_n(z_j)
        # Boundary conditions: P_n(0) = p0 (n=1), 0 (n>1)
        #                      dP_n/dz (end) = -ik_n P_n (radiation BC)

        # Build tridiagonal system
        k2 = k_n**2
        diag_main = -2.0 / dz**2 + k2
        diag_up   = np.ones(Nz - 1) / dz**2
        diag_down = np.ones(Nz - 1) / dz**2

        A = (diags(diag_main, 0, format='csc') +
             diags(diag_up,    1, format='csc') +
             diags(diag_down, -1, format='csc'))

        # Convert to dense for small systems
        A_dense = A.toarray()

        # Source vector
        b = Q_n.copy()

        # BC: Left — Dirichlet P_n(z=0) = p0 (n=1) or 0
        A_dense[0, :] = 0.0
        A_dense[0, 0] = 1.0
        b[0] = p0_Pa if n == 1 else 0.0

        # BC: Right — radiation (absorbing)
        # dP/dz + ik P = 0 => (P_N - P_{N-1})/dz + ik_N P_N = 0
        A_dense[-1, :] = 0.0
        A_dense[-1, -1] = 1.0 / dz + 1j * k_n[-1]
        A_dense[-1, -2] = -1.0 / dz
        b[-1] = 0.0

        P_n = np.linalg.solve(A_dense, b)
        P_harmonics[n] = P_n

    # Total pressure (sum of harmonics, real part)
    P_total = np.zeros(Nz)
    for n, Pn in P_harmonics.items():
        P_total += np.abs(Pn)

    return {
        'z': z_arr,
        'c': c_arr,
        'alpha': alpha_arr,
        'beta': beta_arr,
        **{f'P{n}': P_harmonics[n] for n in P_harmonics},
        'P_total': P_total,
        'rho': rho_arr
    }


# ---------------------------------------------------------------------------
# Intensity from pressure field (time-averaged)
# ---------------------------------------------------------------------------

def intensity_from_pressure(p_Pa: np.ndarray, rho: np.ndarray,
                              c: np.ndarray) -> np.ndarray:
    """
    Time-averaged acoustic intensity [W/m²].
    I = |P|² / (2 ρ c)
    """
    return np.abs(p_Pa)**2 / (2 * rho * c)


# ---------------------------------------------------------------------------
# Acoustic absorption power density Q_abs [W/m³]
# ---------------------------------------------------------------------------

def acoustic_absorption_power(
    p_Pa: np.ndarray, alpha: np.ndarray,
    rho: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """
    Acoustic power absorbed per unit volume [W/m³].
    Q_abs = 2·α·I = 2·α·|P|²/(2ρc) = α·|P|²/(ρ·c)
    This is the source term for the Penne's bioheat equation.
    """
    I = intensity_from_pressure(p_Pa, rho, c)
    return 2 * alpha * I


# ---------------------------------------------------------------------------
# 2D KZK numerical solver (axisymmetric, operator splitting)
# ---------------------------------------------------------------------------

def kzk_2d_axisymmetric(
    r_arr: np.ndarray,   # radial grid [m]
    z_arr: np.ndarray,   # axial grid [m]
    p0_profile: np.ndarray,  # source pressure profile p(r, z=0) [Pa]
    f0: float,
    mat: AcousticMaterial,
    n_harmonics: int = 2,
    step_fraction: float = 0.1
) -> dict:
    """
    2D axisymmetric KZK solver using operator-splitting scheme.

    KZK equation (retarded frame τ = t - z/c):
        ∂p/∂z = c/2 · ∂⁻¹/∂τ [∂²p/∂r² + (1/r)∂p/∂r]    (diffraction)
               + δ/(2c³) · ∂²p/∂τ²                          (absorption)
               + β/(ρc³) · p · ∂p/∂τ                        (nonlinearity)

    Uses TDFD (time-domain finite difference) with operator splitting:
    Step 1: Diffraction (Crank-Nicolson in frequency domain)
    Step 2: Absorption (exact in frequency domain)
    Step 3: Nonlinearity (upwind finite difference in time)
    """
    omega = 2 * np.pi * f0
    k = omega / mat.c
    Nr = len(r_arr)
    Nz = len(z_arr)
    dr = r_arr[1] - r_arr[0] if Nr > 1 else 1e-3
    dz = z_arr[1] - z_arr[0] if Nz > 1 else 1e-3

    # Diffusivity and nonlinearity
    delta = thermoviscous_coefficient(mat, f0)
    beta  = mat.beta()

    # Initialize pressure field: P(r, z) for each harmonic
    P_field = {}
    for n in range(1, n_harmonics + 1):
        if n == 1:
            P_field[n] = p0_profile.copy().astype(complex)
        else:
            P_field[n] = np.zeros(Nr, dtype=complex)

    P_z_history = {n: [P_field[n].copy()] for n in range(1, n_harmonics + 1)}

    # Step through z
    for iz in range(1, Nz):
        z = z_arr[iz]

        for n in range(1, n_harmonics + 1):
            fn = n * f0
            omega_n = n * omega
            kn = omega_n / mat.c
            alpha_n = absorption_Np_m(mat, fn)

            P = P_field[n].copy()

            # --- Step 1: Diffraction (Crank-Nicolson, frequency-domain) ---
            # Laplacian in cylindrical coords: ∂²/∂r² + (1/r)∂/∂r
            # For n=0 (axisymmetric), no ∂²/∂φ² term
            # Build matrix: (1/ik_n) · Lap
            coeff_diff = 1j * dz / (2 * kn)

            # Interior points
            r = r_arr
            # Finite difference Laplacian (cylindrical)
            dr2 = dr**2
            lap_diag = -2 / dr2 * np.ones(Nr)
            lap_upper = (1 / dr2 + 1 / (2 * r[:-1] * dr)) * np.ones(Nr - 1)
            lap_lower = (1 / dr2 - 1 / (2 * r[1:] * dr)) * np.ones(Nr - 1)

            # Axis: L'Hopital -> ∂²p/∂r²|_{r=0} = 2·∂²p/∂r²
            lap_diag[0] = -2 / dr2
            if Nr > 1:
                lap_upper[0] = 2 / dr2  # symmetry

            # Edge: free radiation BC (dP/dr = 0 at r_max)
            lap_diag[-1] = -1 / dr2
            if Nr > 1:
                lap_lower[-1] = 1 / dr2

            L = (diags(lap_diag, 0, format='csc') +
                 diags(lap_upper, 1, format='csc') +
                 diags(lap_lower, -1, format='csc'))

            # CN: (I - coeff·L/2) P_new = (I + coeff·L/2) P_old
            I_mat = diags(np.ones(Nr), 0, format='csc')
            A_lhs = (I_mat - coeff_diff * L / 2).toarray()
            A_rhs = (I_mat + coeff_diff * L / 2).toarray()
            P_diff = np.linalg.solve(A_lhs, A_rhs @ P)

            # --- Step 2: Absorption ---
            P_abs = P_diff * np.exp(-alpha_n * dz)

            # --- Step 3: Nonlinear coupling (weak, perturbative) ---
            if n == 2 and 1 in P_field:
                P1 = P_field[1]
                nl_coeff = -1j * omega_n * beta / (2 * mat.rho * mat.c**3)
                # Source: β/(ρc³) · P1² → step in z
                P_nl = P_abs + nl_coeff * P1**2 * dz
            else:
                P_nl = P_abs

            P_field[n] = P_nl
            P_z_history[n].append(P_nl.copy())

    # Stack z-history
    result = {'r': r_arr, 'z': z_arr}
    for n in range(1, n_harmonics + 1):
        result[f'P{n}'] = np.array(P_z_history[n])  # (Nz, Nr)

    # Total pressure map
    P_total = np.zeros((Nz, Nr))
    for n in range(1, n_harmonics + 1):
        P_total += np.abs(result[f'P{n}'])
    result['P_total'] = P_total

    return result


# ---------------------------------------------------------------------------
# Main: Run Acoustic simulation
# ---------------------------------------------------------------------------

def run_acoustic_simulation(transducer=DEFAULT_TRANSDUCER):
    """Run complete Westervelt nonlinear acoustic simulation."""
    f0 = transducer.frequency
    f_MHz = f0/1e6
    omega = 2 * np.pi * f0

    print(f"\n{'='*60}")
    print(f"Westervelt/KZK Nonlinear Acoustic Simulation — {f_MHz} MHz")
    print(f"{'='*60}")

    # Build layer material list
    ac_db = build_acoustic_database()
    layer_stack = []
    for ldata in DEFAULT_HEAD.build_layer_stack():
        name = ldata["name"]
        mat  = ac_db.get(name, ac_db["gray_matter"])
        d    = ldata["thickness_mm"] * 1e-3
        layer_stack.append((mat, d))

    # 1D solution through all head layers
    interfaces = get_layer_interfaces()
    z_total = interfaces[-1]
    z_arr = np.linspace(0, z_total, 500)

    p0_Pa = 1e5
    result_1d = westervelt_1d_layered(z_arr, p0_Pa, f0, layer_stack, n_harmonics=3)

    # 2D axisymmetric KZK in brain only
    r_max = 15e-3  # 15mm
    z_brain = 60e-3
    Nr = 80; Nz_brain = 100
    r_arr = np.linspace(1e-6, r_max, Nr)
    z_arr_2d = np.linspace(0, z_brain, Nz_brain)

    # Gaussian source profile
    a = transducer.aperture/2
    p_brain_in = result_1d['P1'][np.argmin(np.abs(z_arr - interfaces[7]))]
    source_field = rayleigh_source_field(...)

    brain_mat = ac_db["gray_matter"]
    result_2d = kzk_2d_axisymmetric(r_arr, z_arr_2d, p0_2d, f0, brain_mat, n_harmonics=2)

    # --- Compute absorption power ---
    rho_1d = result_1d['rho']
    c_1d   = result_1d['c']
    alpha_1d = result_1d['alpha']
    Q_abs = acoustic_absorption_power(result_1d['P_total'], alpha_1d, rho_1d, c_1d)

    print(f"\nPeak pressure (total, 1D): {result_1d['P_total'].max()/1e3:.1f} kPa")
    print(f"Peak P2/P1 ratio: "
          f"{np.abs(result_1d['P2']).max()/np.abs(result_1d['P1']).max():.4f}")
    print(f"Peak absorption Q_abs: {Q_abs.max():.1f} W/m³")

    # Intensity
    I_1d = intensity_from_pressure(result_1d['P_total'], rho_1d, c_1d)
    print(f"Peak intensity (1D): {I_1d.max():.1f} W/m²  ({I_1d.max()/1e4:.2f} W/cm²)")

    # --- Plots ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"Westervelt Equation — Nonlinear Acoustic Propagation ({f_MHz} MHz)", fontsize=13)

    # 1. Pressure harmonics through head
    ax = axes[0, 0]
    ax.plot(z_arr*1e3, np.abs(result_1d['P1'])/1e3, 'b-', label='P₁ (fund)', lw=1.8)
    ax.plot(z_arr*1e3, np.abs(result_1d['P2'])/1e3, 'r--', label='P₂ (2nd harmonic)', lw=1.5)
    ax.plot(z_arr*1e3, np.abs(result_1d['P3'])/1e3, 'g:', label='P₃ (3rd harmonic)', lw=1.5)
    for zint in interfaces[1:-1]:
        ax.axvline(zint*1e3, color='k', ls='--', alpha=0.3, lw=0.8)
    ax.set_xlabel("Depth z [mm]"); ax.set_ylabel("Pressure [kPa]")
    ax.set_title("Harmonic Cascade Through Head")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 2. Total pressure + absorption
    ax = axes[0, 1]
    ax2 = ax.twinx()
    ax.plot(z_arr*1e3, result_1d['P_total']/1e3, 'b-', lw=1.8, label='P_total')
    ax2.plot(z_arr*1e3, Q_abs, 'r-', alpha=0.7, lw=1.5, label='Q_abs')
    ax.set_xlabel("Depth z [mm]"); ax.set_ylabel("Pressure [kPa]", color='b')
    ax2.set_ylabel("Q_abs [W/m³]", color='r')
    ax.set_title("Pressure & Acoustic Absorption Power")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)

    # 3. Material properties along depth
    ax = axes[0, 2]
    ax.plot(z_arr*1e3, result_1d['c'], 'b-', label='c [m/s]')
    ax2_ = ax.twinx()
    ax2_.plot(z_arr*1e3, result_1d['alpha'], 'r-', label='α [Np/m]')
    ax.set_xlabel("Depth [mm]"); ax.set_ylabel("Sound Speed [m/s]", color='b')
    ax2_.set_ylabel("Attenuation [Np/m]", color='r')
    ax.set_title("Acoustic Properties Along Depth")
    ax.legend(loc='upper left', fontsize=8); ax2_.legend(loc='upper right', fontsize=8)

    # 4. 2D KZK fundamental
    ax = axes[1, 0]
    P1_2d = np.abs(result_2d['P1'])
    im = ax.contourf(r_arr*1e3, z_arr_2d*1e3, P1_2d/1e3,
                      levels=40, cmap='hot')
    ax.set_xlabel("Radial r [mm]"); ax.set_ylabel("Axial z [mm]")
    ax.set_title("2D KZK: Fundamental Pressure [kPa]")
    plt.colorbar(im, ax=ax)

    # 5. 2D KZK 2nd harmonic
    ax = axes[1, 1]
    P2_2d = np.abs(result_2d['P2'])
    im2 = ax.contourf(r_arr*1e3, z_arr_2d*1e3, P2_2d/1e3,
                       levels=40, cmap='YlOrRd')
    ax.set_xlabel("Radial r [mm]"); ax.set_ylabel("Axial z [mm]")
    ax.set_title("2D KZK: 2nd Harmonic [kPa]")
    plt.colorbar(im2, ax=ax)

    # 6. Axial and lateral beam profiles
    ax = axes[1, 2]
    P_total_2d = result_2d['P_total']
    # On-axis (r≈0)
    P_axial = P_total_2d[:, 0]
    ax.plot(z_arr_2d*1e3, P_axial/1e3, 'b-', label='On-axis (r=0)', lw=1.8)
    # Lateral at focus
    iz_focus = np.argmax(P_axial)
    P_lateral = P_total_2d[iz_focus, :]
    ax_r = ax.twiny()
    ax_r.plot(r_arr*1e3, P_lateral/1e3, 'r--', label=f'Lateral @ z={z_arr_2d[iz_focus]*1e3:.0f}mm', lw=1.5)
    ax.set_xlabel("Axial z [mm]"); ax.set_ylabel("Pressure [kPa]")
    ax.set_title("Beam Profiles")
    ax.legend(loc='upper left', fontsize=8)
    ax_r.set_xlabel("Radial r [mm]", color='r')
    ax_r.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    import os
    output_dir="outputs"
    os.makedirs(output_dir,exist_ok=True)
    out=os.path.join(output_dir,"m03_westervelt_simulation.png")
    plt.savefig(out,dpi=150,bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved: {out}")

    return result_1d, result_2d, Q_abs


if __name__ == "__main__":
    run_acoustic_simulation(transducer=DEFAULT_TRANSDUCER)
