"""
Module 02: Piezoelectric Stress-Strain Simulation
==================================================
Implements the full piezoelectric constitutive equations in Voigt notation:

  Stress form (strain-charge form):
    T = C^E · S - e^T · E_field        [Pa]
    D = e · S + ε^S · E_field          [C/m²]

  where:
    T  : stress vector [6]  (Voigt: σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy)
    S  : strain vector [6]  (Voigt: ε_xx, ε_yy, ε_zz, 2ε_yz, 2ε_xz, 2ε_xy)
    E_field : electric field [3] [V/m]
    D  : electric displacement [3] [C/m²]
    C^E: stiffness at const E [6x6] [Pa]
    e  : piezo stress tensor [3x6] [C/m²]
    ε^S: permittivity at const S [3x3] [F/m]

Solves a 1D layered model for the transducer operating at resonance,
computing spatial distribution of acoustic pressure from electrical excitation.
"""

import numpy as np
from scipy.linalg import solve
from dataclasses import dataclass
from typing import Tuple, List
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mod_1 import (
    build_pzt4_material,
    PiezoMaterial,
    AcousticMaterial,
    build_acoustic_database,
    DEFAULT_HEAD,
    DEFAULT_TRANSDUCER,
    get_layer_interfaces
)


# ---------------------------------------------------------------------------
# Constitutive equations in Voigt notation
# ---------------------------------------------------------------------------

def compute_piezo_stress(
    S_voigt: np.ndarray,
    E_field: np.ndarray,
    pzt: PiezoMaterial
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute stress T and electric displacement D using strain-charge form.

    Constitutive relations (strain-charge / e-form):
        T = C^E · S - e^T · E        (6,)
        D = e · S + ε^S · E          (3,)

    Parameters
    ----------
    S_voigt : (6,) strain vector in Voigt notation [engineering strains]
    E_field : (3,) electric field vector [V/m]
    pzt     : PiezoMaterial instance

    Returns
    -------
    T : (6,) stress [Pa]
    D : (3,) electric displacement [C/m²]
    """
    # T = C^E · S - e^T · E
    T = pzt.C_voigt @ S_voigt - pzt.e_voigt.T @ E_field
    # D = e · S + ε^S · E
    D = pzt.e_voigt @ S_voigt + pzt.eps @ E_field
    return T, D


def compute_piezo_strain(
    T_voigt: np.ndarray,
    E_field: np.ndarray,
    pzt: PiezoMaterial
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inverse piezoelectric form (stress-charge / d-form):
        S = s^E · T + d^T · E
        D = d · T + ε^T · E

    where s^E = (C^E)^{-1}, d = e · s^E
    """
    s_E = pzt.compliance_voigt()  # (6x6) [1/Pa]
    d_tensor = pzt.d_tensor()     # (3x6)

    # ε^T = ε^S + d · e^T  (permittivity at const stress)
    eps_T = pzt.eps + d_tensor @ pzt.e_voigt.T  # (3x3)

    S = s_E @ T_voigt + d_tensor.T @ E_field
    D = d_tensor @ T_voigt + eps_T @ E_field
    return S, D


# ---------------------------------------------------------------------------
# 1D Transfer Matrix Method for layered piezo-acoustic stack
# ---------------------------------------------------------------------------

@dataclass
class PiezoLayer:
    """Single layer in the 1D piezoelectric stack."""
    name: str
    thickness: float    # [m]
    rho: float          # density [kg/m³]
    c_s: float          # longitudinal wave speed [m/s]
    Z_ac: float         # acoustic impedance [Rayl]
    eta: float          # viscous loss coefficient
    is_piezo: bool      # whether this layer is piezoelectric
    e33: float = 0.0    # effective e33 [C/m²]
    eps33: float = 1e-9 # permittivity [F/m]
    C33: float = 1e11   # stiffness c33 [Pa]


def build_piezo_stack(
    transducer=DEFAULT_TRANSDUCER,
    head_model=DEFAULT_HEAD ) -> List[PiezoLayer]:
    """
    Build the 1D piezo-acoustic stack for 1D transfer matrix analysis.
    f : operating frequency [Hz]
    """
    pzt = build_pzt4_material()
    ac  = build_acoustic_database()

    # PZT properties from full tensor (z-polarized)
    c_pzt = np.sqrt(pzt.C_voigt[2, 2] / pzt.rho)
    Z_pzt = pzt.rho * c_pzt

    # Effective complex stiffness with viscoelastic loss
    f = transducer.frequency
    omega = transducer.omega

    layers = []
    for ldata in head_model.build_layer_stack():
        name = ldata["name"]
        d = ldata["thickness_mm"] * 1e-3

        if name == "pzt4":
            layer = PiezoLayer(
                name="PZT-4", thickness=d,
                rho=pzt.rho, c_s=c_pzt, Z_ac=Z_pzt,
                eta=pzt.eta, is_piezo=True,
                e33=pzt.e_voigt[2, 2],
                eps33=pzt.eps[2, 2],
                C33=pzt.C_voigt[2, 2]
            )
        else:
            mat = ac.get(name, ac["gray_matter"])
            layer = PiezoLayer(
                name=mat.name, thickness=d,
                rho=mat.rho, c_s=mat.c,
                Z_ac=mat.Z, eta=0.0, is_piezo=False
            )
        layers.append(layer)
    return layers


def transfer_matrix_acoustic_layer(
    Z_ac: float, k: complex, d: float
) -> np.ndarray:
    """
    2x2 transfer matrix for a homogeneous acoustic layer.
    State vector: [P, V] (pressure, particle velocity).
    """
    M = np.array([
        [np.cos(k * d),          1j * Z_ac * np.sin(k * d)],
        [1j * np.sin(k * d) / Z_ac, np.cos(k * d)]
    ], dtype=complex)
    return M


def compute_transmission_coefficient(
    layers: List[PiezoLayer], f: float, V_drive: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute acoustic pressure distribution through layered stack
    using Transfer Matrix Method (TMM).

    Returns
    -------
    z_arr : spatial positions [m]
    p_arr : complex pressure amplitude [Pa]
    """
    omega = 2 * np.pi * f

    # Build global transfer matrix
    M_total = np.eye(2, dtype=complex)
    interface_matrices = []

    for layer in layers:
        # Complex wavenumber with loss
        alpha_Np = layer.Z_ac * 0.0 if not hasattr(layer, 'alpha_dB') else 0.0
        k_real = omega / layer.c_s
        # Small viscous loss
        k_c = complex(k_real, -0.01 * k_real)  # 1% loss per wavelength
        M_layer = transfer_matrix_acoustic_layer(layer.Z_ac, k_c, layer.thickness)
        interface_matrices.append((M_layer, layer, k_c))
        M_total = M_total @ M_layer

    # Boundary conditions: radiation from last layer into brain
    # Back boundary: PZT radiates into gel (free front face)
    Z_load = layers[-1].Z_ac  # brain impedance
    # Source: velocity from piezo drive
    U0 = V_drive / layers[0].C33  # simplified: U ~ V/c33 for thickness mode

    # Source pressure and velocity
    P_in = layers[0].Z_ac * U0

    # Solve for transmission
    # [P_out, V_out]^T = M_total · [P_in, V_in]^T
    # At load: P_out = Z_load * V_out
    # => (M[0,0] - Z_load*M[1,0]) * P_in = (Z_load*M[1,1] - M[0,1]) * V_in
    a = M_total[0, 0] - Z_load * M_total[1, 0]
    b = Z_load * M_total[1, 1] - M_total[0, 1]

    if abs(b) < 1e-30:
        V_in = 0.0
    else:
        V_in = a * P_in / b

    state = np.array([P_in, V_in], dtype=complex)

    # Propagate through layers to get spatial pressure
    z_positions = [0.0]
    pressures = [P_in]
    z = 0.0

    for M_layer, layer, k_c in interface_matrices:
        n_pts = max(10, int(layer.thickness / (layer.c_s / f) * 20))
        z_pts = np.linspace(0, layer.thickness, n_pts)
        for dz in z_pts[1:]:
            M_sub = transfer_matrix_acoustic_layer(layer.Z_ac, k_c, dz)
            state_sub = M_sub @ np.array([P_in, V_in])
            z_positions.append(z + dz)
            pressures.append(state_sub[0])
        # Update state at end of layer
        state = M_layer @ state
        P_in, V_in = state[0], state[1]
        z += layer.thickness

    return np.array(z_positions), np.array(pressures)


# ---------------------------------------------------------------------------
# Resonance frequency calculation for PZT thickness mode
# ---------------------------------------------------------------------------

def pzt_resonance_frequency( pzt: PiezoMaterial, transducer=DEFAULT_TRANSDUCER ) -> float:
    """
    Fundamental thickness-mode resonance of a PZT disc.
    f_r = c33_D / (2 * thickness)
    where c33_D = c33_E + e33²/ε33_S (stiffened by piezo coupling)
    """
    layer_stack = DEFAULT_HEAD.build_layer_stack()
    thickness = layer_stack[0]["thickness_mm"] * 1e-3
    e33 = pzt.e_voigt[2, 2]
    c33_E = pzt.C_voigt[2, 2]
    eps33 = pzt.eps[2, 2]
    c33_D = c33_E + e33**2 / eps33
    v_D = np.sqrt(c33_D / pzt.rho)
    return v_D / (2 * thickness)


# ---------------------------------------------------------------------------
# 3D Acoustic Pressure from Focused Transducer (Rayleigh integral)
# ---------------------------------------------------------------------------

def focused_transducer_pressure(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    f: float, P0: float, a: float, F: float,
    rho0: float = 1000.0, c0: float = 1540.0
) -> np.ndarray:
    """
    Approximate focal pressure field from a spherically focused transducer
    using the paraxial (Fresnel) approximation.

    Parameters
    ----------
    x, y, z : observation point coordinates [m]
    f  : frequency [Hz]
    P0 : source pressure [Pa]
    a  : transducer radius [m]
    F  : focal length [m]
    """
    k = 2 * np.pi * f / c0
    # Fresnel number
    N = a**2 / (F / k * 2 * np.pi)

    # Distance from focus
    r_focus = np.sqrt(x**2 + y**2 + (z - F)**2)

    # Near-axis approximation: sinc-like lateral and axial profiles
    r_trans = np.sqrt(x**2 + y**2)
    u_lateral = k * a * r_trans / F
    u_axial   = k * (z - F) * a**2 / (2 * F**2)

    # Lateral: Airy-like (approx as sinc for speed)
    with np.errstate(invalid='ignore', divide='ignore'):
        lateral_profile = np.where(
            u_lateral < 1e-10,
            1.0,
            2 * np.abs(np.sin(u_lateral) / u_lateral)
        )
    axial_profile = np.sinc(u_axial / np.pi)

    P = P0 * lateral_profile * np.abs(axial_profile)
    return P


# ---------------------------------------------------------------------------
# Radiation Acoustic Power
# ---------------------------------------------------------------------------

def acoustic_power_from_voltage(
    V_rms: float, pzt: PiezoMaterial,
    f: float, a_radius: float,
    Z_load: float
) -> float:
    """
    Acoustic power radiated by a PZT transducer into a load.
    Uses the radiation resistance approach.

    P_ac = |V|² · R_rad / (R_rad² + X²)

    where R_rad ≈ ρ·c·π·a² · [1 - J1(2ka)/(ka)] (piston in baffle)
    """
    from scipy.special import j1
    omega = 2 * np.pi * f
    k = omega / layers_speed_of_sound(pzt)
    ka = k * a_radius

    # Radiation resistance of circular piston (real part)
    if ka < 1e-6:
        R_r_norm = (ka)**2 / 2
    else:
        R_r_norm = 1 - j1(2 * ka) / ka
    R_rad = Z_load * np.pi * a_radius**2 * R_r_norm

    # Electrical impedance of PZT (simplified)
    e33 = pzt.e_voigt[2, 2]
    eps33 = pzt.eps[2, 2]
    thickness = 2e-3
    C0 = eps33 * np.pi * a_radius**2 / thickness  # clamped capacitance
    X_e = -1 / (omega * C0)

    # Power delivered to radiation resistance
    P_ac = V_rms**2 * R_rad / (R_rad**2 + X_e**2)
    return P_ac


def layers_speed_of_sound(pzt: PiezoMaterial) -> float:
    """Effective speed of sound in PZT (open-circuit, D-mode)."""
    e33 = pzt.e_voigt[2, 2]
    c33_D = pzt.C_voigt[2, 2] + e33**2 / pzt.eps[2, 2]
    return np.sqrt(c33_D / pzt.rho)


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------

def run_piezo_simulation( transducer=DEFAULT_TRANSDUCER, V_drive: float = 100.0 ):
    """
    Run full piezoelectric simulation at given frequency.
    """
    f = transducer.frequency
    f_MHz = f / 1e6
    pzt = build_pzt4_material()
    f_res = pzt_resonance_frequency(pzt)
    print(f"\nPZT-4 Resonance Frequency: {f_res/1e6:.3f} MHz")
    print(f"Operating Frequency:        {f_MHz:.3f} MHz")
    print(f"Coupling Factor k33:        {pzt.coupling_factor_k33():.4f}")
    print(f"d33:                        {pzt.d_tensor()[2,2]*1e12:.1f} pC/N")

    # Constitutive relation demo: strain from 1 kV/m field (thickness mode)
    E_field = np.array([0.0, 0.0, 1000.0])  # [V/m] along z
    T_zero = np.zeros(6)
    S_demo, D_demo = compute_piezo_strain(T_zero, E_field, pzt)
    print(f"\nConverse piezo: E_z=1kV/m -> ε_zz = {S_demo[2]*1e9:.3f} nm/m")
    print(f"  Electric displacement D_z = {D_demo[2]*1e3:.4f} mC/m²")

    # Transfer matrix pressure field
    layers = build_piezo_stack( transducer=transducer, head_model=DEFAULT_HEAD )
    z_arr, p_arr = compute_transmission_coefficient(layers, f, V_drive)
    p_mag = np.abs(p_arr)

    # Acoustic power
    a_radius = transducer.aperture / 2
    ac = build_acoustic_database()
    Z_load = ac["gray_matter"].Z
    P_ac = acoustic_power_from_voltage(V_drive / np.sqrt(2), pzt, f, a_radius, Z_load)
    print(f"\nAcoustic Power Radiated: {P_ac:.2f} W")
    print(f"Intensity at transducer: {P_ac / (np.pi * a_radius**2):.1f} W/m²")

    # 2D focal pressure map
    xv = np.linspace(-20e-3, 20e-3, 150)
    zv = np.linspace(0, 120e-3, 300)
    XX, ZZ = np.meshgrid(xv, zv)
    YY = np.zeros_like(XX)
    P_map = focused_transducer_pressure(XX, YY, ZZ, f,
                                         P0=p_mag.max(),
                                         a=a_radius, F = transducer.focal_length,
                                         c0=1562.0)

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Piezoelectric Stress-Strain & Acoustic Simulation — {f_MHz} MHz", fontsize=13)

    # 1. Stiffness matrix heat-map
    ax = axes[0]
    im = ax.imshow(np.log10(np.abs(pzt.C_voigt) + 1), cmap='viridis', aspect='auto')
    ax.set_title("PZT-4 Stiffness C (Voigt) log₁₀|C|")
    ax.set_xlabel("Voigt column index")
    ax.set_ylabel("Voigt row index")
    ax.set_xticks(range(6)); ax.set_yticks(range(6))
    ax.set_xticklabels(['xx','yy','zz','yz','xz','xy'])
    ax.set_yticklabels(['xx','yy','zz','yz','xz','xy'])
    plt.colorbar(im, ax=ax, label="log₁₀|C| [Pa]")

    # 2. Pressure vs depth
    ax = axes[1]
    ax.plot(z_arr * 1e3, p_mag / 1e3, 'b-', lw=1.5)
    # Add layer boundaries
    interfaces = get_layer_interfaces()
    for zint in interfaces[1:-1]:
        ax.axvline(zint * 1e3, color='gray', ls='--', alpha=0.5, lw=0.8)
    ax.set_xlabel("Depth z [mm]")
    ax.set_ylabel("Pressure Amplitude [kPa]")
    ax.set_title("1D Acoustic Pressure Through Head Layers")
    ax.grid(True, alpha=0.3)

    # 3. 2D focal pressure map
    ax = axes[2]
    P_dB = 20 * np.log10(P_map / (P_map.max() + 1e-12) + 1e-6)
    cmap = ax.contourf(XX * 1e3, ZZ * 1e3, P_dB,
                        levels=np.linspace(-20, 0, 40), cmap='hot')
    ax.set_xlabel("Lateral x [mm]")
    ax.set_ylabel("Axial z [mm]")
    ax.set_title("2D Focal Pressure Map [dB re max]")
    plt.colorbar(cmap, ax=ax, label="dB")
    ax.set_xlim(-20, 20)

    plt.tight_layout()
    import os

    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "m02_piezo_simulation.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nFigure saved: {out}")
    return z_arr, p_arr, P_map


if __name__ == "__main__":
    run_piezo_simulation( transducer=DEFAULT_TRANSDUCER, V_drive=100.0 )
