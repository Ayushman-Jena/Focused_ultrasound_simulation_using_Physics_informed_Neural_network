"""
Module 01: Material Properties for TFUS Modeling
=================================================
Defines acoustic, thermal, mechanical, and piezoelectric material properties
for all layers of the human head: PZT transducer, coupling gel, scalp,
skull (cortical + trabecular), dura mater, CSF, brain (gray + white matter).

Voigt notation is used throughout for elasticity tensors.
Reference: Voigt 6-component notation maps 3x3x3x3 -> 6x6 matrix.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List


# ---------------------------------------------------------------------------
# Voigt index mapping: (i,j) -> p   (0-based)
# ---------------------------------------------------------------------------
VOIGT_MAP = {
    (0, 0): 0,  # xx -> 1
    (1, 1): 1,  # yy -> 2
    (2, 2): 2,  # zz -> 3
    (1, 2): 3, (2, 1): 3,  # yz -> 4
    (0, 2): 4, (2, 0): 4,  # xz -> 5
    (0, 1): 5, (1, 0): 5,  # xy -> 6
}

VOIGT_FACTOR = {
    (0, 0): 1.0, (1, 1): 1.0, (2, 2): 1.0,
    (1, 2): 2.0, (2, 1): 2.0,
    (0, 2): 2.0, (2, 0): 2.0,
    (0, 1): 2.0, (1, 0): 2.0,
}


def full_to_voigt(C_full: np.ndarray) -> np.ndarray:
    """Convert 3x3x3x3 stiffness tensor to 6x6 Voigt matrix."""
    C_voigt = np.zeros((6, 6))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    p = VOIGT_MAP[(i, j)]
                    q = VOIGT_MAP[(k, l)]
                    C_voigt[p, q] += C_full[i, j, k, l]
    # Normalize off-diagonal blocks
    for p in range(6):
        for q in range(6):
            fi = 1.0 if p < 3 else 0.5
            fj = 1.0 if q < 3 else 0.5
            C_voigt[p, q] *= fi * fj
    return C_voigt


def isotropic_stiffness_voigt(E: float, nu: float) -> np.ndarray:
    """
    Build 6x6 Voigt stiffness matrix for isotropic linear elastic material.
    E  : Young's modulus [Pa]
    nu : Poisson's ratio [-]
    """
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))  # Lame lambda
    mu  = E / (2 * (1 + nu))                   # shear modulus
    C = np.zeros((6, 6))
    # Normal-normal block
    for i in range(3):
        C[i, i] = lam + 2 * mu
    for i in range(3):
        for j in range(3):
            if i != j:
                C[i, j] = lam
    # Shear block (Voigt: indices 3,4,5)
    C[3, 3] = C[4, 4] = C[5, 5] = mu
    return C


def transversely_isotropic_stiffness_voigt(
    E_p: float, E_z: float,
    nu_pp: float, nu_pz: float,
    G_pz: float
) -> np.ndarray:
    """
    Voigt stiffness for a transversely isotropic material (axis z).
    E_p  : in-plane Young's modulus
    E_z  : axial Young's modulus
    nu_pp: in-plane Poisson's ratio
    nu_pz: out-of-plane Poisson's ratio
    G_pz : out-of-plane shear modulus
    """
    nu_zp = nu_pz * E_z / E_p
    denom = 1 - nu_pp**2 - 2 * nu_pz * nu_zp
    C = np.zeros((6, 6))
    C[0, 0] = C[1, 1] = E_p * (1 - nu_pz * nu_zp) / (E_p * denom)
    C[2, 2] = E_z * (1 - nu_pp**2) / (E_p * denom)
    C[0, 1] = C[1, 0] = E_p * (nu_pp + nu_pz * nu_zp) / (E_p * denom)
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = E_z * nu_pz / (E_p * denom)
    C[3, 3] = C[4, 4] = G_pz
    C[5, 5] = 0.5 * E_p / (1 + nu_pp)  # G_pp
    return C


# ---------------------------------------------------------------------------
# Piezoelectric coupling tensor e_ip [C/m²] in Voigt form (3x6)
# and dielectric permittivity eps [F/m] (3x3)
# For PZT-4 (poled in z-direction, 6mm symmetry)
# ---------------------------------------------------------------------------
def pzt4_piezo_tensors():
    """
    Returns (e_voigt [3x6], eps [3x3]) for PZT-4.
    Values from standard literature (IEEE Std 176-1987).
    e31 = -4.1, e33 = 14.1, e15 = 10.5  [C/m²]
    """
    e31 = -4.1   # C/m²
    e33 = 14.1
    e15 = 10.5

    # e_ip matrix in Voigt: rows = polarization direction (i), cols = strain (p)
    e_voigt = np.zeros((3, 6))
    # e_i1 = stress -> polarization
    e_voigt[0, 3] = e15       # e_14 in full notation: e_1,23
    e_voigt[1, 4] = e15       # e_2,13
    e_voigt[0, 0] = e31       # e_1,11 -> actually e_311
    e_voigt[1, 1] = e31       # e_322
    e_voigt[2, 0] = e31       # e_311
    e_voigt[2, 1] = e31       # e_322
    e_voigt[2, 2] = e33       # e_333

    # Permittivity tensor [F/m]
    eps0 = 8.854e-12
    eps11 = 1475 * eps0
    eps33 = 1300 * eps0
    eps = np.diag([eps11, eps11, eps33])
    return e_voigt, eps


@dataclass
class AcousticMaterial:
    """Acoustic properties for a tissue/material layer."""
    name: str
    rho: float          # density [kg/m³]
    c: float            # speed of sound [m/s]
    alpha_dB: float     # attenuation coefficient [dB/(MHz·cm)]
    alpha_power: float  # frequency power law exponent [-]
    B_over_A: float     # nonlinearity parameter [-]

    @property
    def Z(self) -> float:
        """Acoustic impedance [Pa·s/m = Rayl]."""
        return self.rho * self.c

    @property
    def alpha_Np_per_m_per_MHz(self) -> float:
        """Convert attenuation from dB/(MHz·cm) to Np/(m·MHz)."""
        return self.alpha_dB * 0.1 / 8.686

    def alpha(self, f_MHz: float) -> float:
        """Frequency-dependent attenuation [Np/m]."""
        return self.alpha_Np_per_m_per_MHz * (f_MHz ** self.alpha_power)

    def beta(self) -> float:
        """Nonlinearity coefficient β = 1 + B/(2A)."""
        return 1.0 + self.B_over_A / 2.0


@dataclass
class ThermalMaterial:
    """Thermal properties of tissue/material layer."""
    name: str
    k_th: float     # thermal conductivity [W/(m·K)]
    rho_cp: float   # volumetric heat capacity ρ·c_p [J/(m³·K)]
    omega_b: float  # blood perfusion rate [1/s]  (0 for non-tissue)
    W_met: float    # metabolic heat generation [W/m³]

    @property
    def alpha_th(self) -> float:
        """Thermal diffusivity [m²/s]."""
        return self.k_th / self.rho_cp


@dataclass
class MechanicalMaterial:
    """Mechanical elastic properties in Voigt notation."""
    name: str
    C_voigt: np.ndarray  # 6x6 stiffness matrix [Pa]
    rho: float           # density [kg/m³]
    eta: float           # viscous damping coefficient [Pa·s]

    def compliance_voigt(self) -> np.ndarray:
        """S = C^{-1}  (6x6) [1/Pa]."""
        return np.linalg.inv(self.C_voigt)


@dataclass
class PiezoMaterial(MechanicalMaterial):
    """Piezoelectric material with electromechanical coupling."""
    e_voigt: np.ndarray  # piezo stress tensor [3x6] [C/m²]
    eps: np.ndarray      # dielectric permittivity [3x3] [F/m]

    def d_tensor(self) -> np.ndarray:
        """Piezo strain tensor d = e · S  [3x6] [C/N = m/V]."""
        return self.e_voigt @ self.compliance_voigt()

    def coupling_factor_k33(self) -> float:
        """Electromechanical coupling factor k33."""
        e33 = self.e_voigt[2, 2]
        c33 = self.C_voigt[2, 2]
        eps33 = self.eps[2, 2]
        return e33 / np.sqrt(c33 * eps33)


# ---------------------------------------------------------------------------
# Head Layer Database
# ---------------------------------------------------------------------------

def build_acoustic_database() -> Dict[str, AcousticMaterial]:
    """
    Acoustic properties of human head layers.
    Sources: Duck (1990), Selfridge (1985), Szabo (2004).
    """
    return {
        "pzt4": AcousticMaterial(
            name="PZT-4 Transducer",
            rho=7500.0, c=3300.0,
            alpha_dB=0.04, alpha_power=1.0,
            B_over_A=0.0
        ),
        "gel": AcousticMaterial(
            name="Coupling Gel",
            rho=1040.0, c=1540.0,
            alpha_dB=0.002, alpha_power=1.5,
            B_over_A=6.0
        ),
        "scalp": AcousticMaterial(
            name="Scalp",
            rho=1109.0, c=1624.0,
            alpha_dB=0.5, alpha_power=1.0,
            B_over_A=7.4
        ),
        "skull_cortical": AcousticMaterial(
            name="Cortical Bone",
            rho=1975.0, c=2700.0,
            alpha_dB=22.0, alpha_power=1.0,
            B_over_A=9.9
        ),
        "skull_trabecular": AcousticMaterial(
            name="Trabecular Bone",
            rho=1178.0, c=2100.0,
            alpha_dB=11.5, alpha_power=1.0,
            B_over_A=8.5
        ),
        "dura": AcousticMaterial(
            name="Dura Mater",
            rho=1130.0, c=1550.0,
            alpha_dB=2.1, alpha_power=1.0,
            B_over_A=7.0
        ),
        "csf": AcousticMaterial(
            name="Cerebrospinal Fluid",
            rho=1000.0, c=1505.0,
            alpha_dB=0.002, alpha_power=2.0,
            B_over_A=5.2
        ),
        "gray_matter": AcousticMaterial(
            name="Gray Matter",
            rho=1040.0, c=1562.0,
            alpha_dB=0.58, alpha_power=1.3,
            B_over_A=6.8
        ),
        "white_matter": AcousticMaterial(
            name="White Matter",
            rho=1041.0, c=1556.0,
            alpha_dB=0.52, alpha_power=1.3,
            B_over_A=6.5
        ),
    }


def build_thermal_database() -> Dict[str, ThermalMaterial]:
    """
    Thermal properties of head layers.
    Blood: rho=1060, c_b=3600 J/(kg·K), T_b=37°C.
    Sources: Pennes (1948), IT'IS Foundation ViP model.
    """
    rho_b_cb = 1060.0 * 3600.0  # blood heat capacity [J/(m³·K)]
    return {
        "scalp": ThermalMaterial(
            name="Scalp",
            k_th=0.42, rho_cp=3.4e6,
            omega_b=0.00036 * rho_b_cb,  # [W/(m³·K)]
            W_met=363.0
        ),
        "skull": ThermalMaterial(
            name="Skull",
            k_th=0.32, rho_cp=1.6e6,
            omega_b=0.0, W_met=0.0
        ),
        "dura": ThermalMaterial(
            name="Dura Mater",
            k_th=0.50, rho_cp=3.2e6,
            omega_b=0.0, W_met=0.0
        ),
        "csf": ThermalMaterial(
            name="CSF",
            k_th=0.60, rho_cp=4.0e6,
            omega_b=0.0, W_met=0.0
        ),
        "gray_matter": ThermalMaterial(
            name="Gray Matter",
            k_th=0.565, rho_cp=3.7e6,
            omega_b=0.0128 * rho_b_cb,
            W_met=16900.0
        ),
        "white_matter": ThermalMaterial(
            name="White Matter",
            k_th=0.503, rho_cp=3.6e6,
            omega_b=0.0072 * rho_b_cb,
            W_met=5900.0
        ),
    }


def build_mechanical_database() -> Dict[str, MechanicalMaterial]:
    """
    Mechanical properties in Voigt notation for head layers.
    """
    # Scalp: isotropic soft tissue
    E_scalp, nu_scalp = 3e4, 0.49
    C_scalp = isotropic_stiffness_voigt(E_scalp, nu_scalp)

    # Cortical bone: transversely isotropic
    C_cortical = transversely_isotropic_stiffness_voigt(
        E_p=16e9, E_z=25e9,
        nu_pp=0.22, nu_pz=0.16,
        G_pz=4.5e9
    )

    # Trabecular bone: isotropic porous
    C_trabecular = isotropic_stiffness_voigt(E=2e9, nu=0.30)

    # Dura mater: isotropic
    C_dura = isotropic_stiffness_voigt(E=3e7, nu=0.45)

    # CSF: fluid (near-zero shear)
    C_csf = isotropic_stiffness_voigt(E=2.25e9, nu=0.4999)

    # Brain (gray/white): near-incompressible soft tissue
    C_gray = isotropic_stiffness_voigt(E=8e3, nu=0.48)
    C_white = isotropic_stiffness_voigt(E=6e3, nu=0.48)

    layers = {
        "scalp": MechanicalMaterial("Scalp", C_scalp, 1109.0, 1.0),
        "skull_cortical": MechanicalMaterial("Cortical Bone", C_cortical, 1975.0, 50.0),
        "skull_trabecular": MechanicalMaterial("Trabecular Bone", C_trabecular, 1178.0, 30.0),
        "dura": MechanicalMaterial("Dura Mater", C_dura, 1130.0, 5.0),
        "csf": MechanicalMaterial("CSF", C_csf, 1000.0, 1e-3),
        "gray_matter": MechanicalMaterial("Gray Matter", C_gray, 1040.0, 10.0),
        "white_matter": MechanicalMaterial("White Matter", C_white, 1041.0, 8.0),
    }
    return layers


def build_pzt4_material() -> PiezoMaterial:
    """PZT-4 piezoelectric material with full Voigt notation."""
    # Stiffness from IEEE Standard, poled along z
    C = np.zeros((6, 6))
    # Values in GPa: c11=139, c12=77.8, c13=74.3, c33=115, c44=25.6
    c11, c12, c13, c33, c44 = 139e9, 77.8e9, 74.3e9, 115e9, 25.6e9
    C[0, 0] = C[1, 1] = c11
    C[0, 1] = C[1, 0] = c12
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = c13
    C[2, 2] = c33
    C[3, 3] = C[4, 4] = c44
    C[5, 5] = (c11 - c12) / 2

    e_voigt, eps = pzt4_piezo_tensors()

    return PiezoMaterial(
        name="PZT-4",
        C_voigt=C, rho=7500.0, eta=100.0,
        e_voigt=e_voigt, eps=eps
    )


# ---------------------------------------------------------------------------
# Head Model
# ---------------------------------------------------------------------------
@dataclass
class HeadModel:
    scalp: float = 5.0
    cortical: float = 3.0
    trabecular: float = 4.0
    dura: float = 0.5
    csf: float = 2.5
    gray: float = 30.0
    white: float = 50.0

    pzt: float = 2.0
    gel: float = 1.0

    def build_layer_stack(self):

        return [
            {"name":"pzt4","thickness_mm":self.pzt,"type":"piezo"},
            {"name":"gel","thickness_mm":self.gel,"type":"acoustic"},
            {"name":"scalp","thickness_mm":self.scalp,"type":"tissue"},
            {"name":"skull_cortical","thickness_mm":self.cortical,"type":"bone"},
            {"name":"skull_trabecular","thickness_mm":self.trabecular,"type":"bone"},
            {"name":"skull_cortical","thickness_mm":self.cortical,"type":"bone"},
            {"name":"dura","thickness_mm":self.dura,"type":"tissue"},
            {"name":"csf","thickness_mm":self.csf,"type":"fluid"},
            {"name":"gray_matter","thickness_mm":self.gray,"type":"tissue"},
            {"name":"white_matter","thickness_mm":self.white,"type":"tissue"},
        ]
    
# ---------------------------------------------------------------------------
# TFUS Transducer Definition
# ---------------------------------------------------------------------------

@dataclass
class Transducer:
    """
    Defines the focused ultrasound transducer geometry and operating parameters.
    """

    frequency: float = 500e3          # Hz
    aperture: float = 60e-3           # m
    focal_length: float = 75e-3       # m
    radius_of_curvature: float = 75e-3
    pressure: float = 1e5             # Pa

    duty_cycle: float = 1.0
    pulse_duration: float = 30e-3     # s

    piezo_material: str = "pzt4"
    coupling_medium: str = "gel"

    @property
    def omega(self):
        return 2*np.pi*self.frequency

    @property
    def wavelength(self):
        c = build_acoustic_database()[self.coupling_medium].c
        return c / self.frequency

    @property
    def f_number(self):
        return self.focal_length/self.aperture
    
DEFAULT_HEAD = HeadModel()

DEFAULT_TRANSDUCER = Transducer()


def get_layer_interfaces(head_model: HeadModel = DEFAULT_HEAD) -> np.ndarray:
    """Return cumulative z-positions of layer interfaces [m]."""

    layer_stack = head_model.build_layer_stack()

    thicknesses = [
        layer["thickness_mm"] * 1e-3
        for layer in layer_stack
    ]

    return np.cumsum([0.0] + thicknesses)

interfaces = get_layer_interfaces()


def print_material_summary():
    """Print a summary table of material properties."""
    ac = build_acoustic_database()
    th = build_thermal_database()
    pzt = build_pzt4_material()

    print("=" * 70)
    print("TFUS HEAD MODEL — MATERIAL PROPERTIES SUMMARY")
    print("=" * 70)
    print(f"\n{'Layer':<22} {'ρ[kg/m³]':>10} {'c[m/s]':>8} {'Z[MRayl]':>9} {'α[dB/MHz/cm]':>14}")
    print("-" * 68)
    for key, mat in ac.items():
        print(f"{mat.name:<22} {mat.rho:>10.0f} {mat.c:>8.0f} "
              f"{mat.Z/1e6:>9.2f} {mat.alpha_dB:>14.3f}")

    print(f"\n{'Layer':<22} {'k_th[W/mK]':>12} {'α_th[m²/s]':>12} {'ωb[1/s]':>10}")
    print("-" * 60)
    for key, mat in th.items():
        omega_b_s = mat.omega_b / (1060 * 3600) if mat.omega_b > 0 else 0
        print(f"{mat.name:<22} {mat.k_th:>12.3f} {mat.alpha_th:>12.2e} {omega_b_s:>10.5f}")

    print(f"\nPZT-4 Coupling Factor k33 = {pzt.coupling_factor_k33():.3f}")
    print(f"PZT-4 d33 = {pzt.d_tensor()[2, 2]*1e12:.1f} pC/N")
    print("=" * 70)


if __name__ == "__main__":
    print_material_summary()
    print(f"\nDefault Head Interfaces (mm): {interfaces*1000}")
