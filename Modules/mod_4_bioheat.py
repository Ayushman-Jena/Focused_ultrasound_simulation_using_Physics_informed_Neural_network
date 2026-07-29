"""
Module 04: Bioheat Transfer Solver for Transcranial Focused Ultrasound
=======================================================================
Implements the Pennes Bioheat Transfer Equation (PBHE):

  ρ·cp · ∂T/∂t = ∇·(k∇T) - ωb·ρb·cb·(T - Tb) + Qmet + Qus

where:
  T       : tissue temperature [K or °C]
  ρ·cp    : volumetric heat capacity [J/(m³·K)]
  k       : thermal conductivity [W/(m·K)]
  ωb      : blood perfusion rate [1/s]
  ρb·cb   : blood heat capacity density (~3.8e6 J/(m³·K))
  Tb      : arterial blood temperature (37°C)
  Qmet    : metabolic heat generation [W/m³]
  Qus     : ultrasound acoustic absorption power density [W/m³]

Steady-state form (∂T/∂t = 0):
  ∇·(k∇T) - ωb·ρb·cb·(T - Tb) + Qmet + Qus = 0

1D Layered Transient Solver:
  Crank–Nicolson finite difference (unconditionally stable)

2D Axisymmetric Transient Solver:
  Operator splitting: radial CN + axial CN + source

Thermal Dose (CEM43):
  CEM43 = ∫ R^(43-T(t)) dt   (R = 0.5 for T > 43°C, R = 0.25 below)
  Thermal lesion threshold: CEM43 ≥ 240 min (brain)

Focal volume and safety metrics:
  - ISPTA (spatial-peak temporal-average intensity) [W/cm²]
  - MI (mechanical index) = P_neg_peak / sqrt(f_MHz)  [MPa/sqrt(MHz)]
  - TI  (thermal index) = total acoustic power / (40 mW)  [dimensionless]
"""

import numpy as np
from scipy.sparse import diags, lil_matrix
from scipy.sparse.linalg import spsolve
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m01_material_properties import (
    build_acoustic_database, build_thermal_database,
    LAYER_STACK, get_layer_interfaces, AcousticMaterial, ThermalMaterial
)
from m03_westervelt import (
    westervelt_1d_layered, acoustic_absorption_power,
    intensity_from_pressure, kzk_2d_axisymmetric, absorption_Np_m
)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

RHO_B   = 1060.0   # blood density  [kg/m³]
C_B     = 3600.0   # blood specific heat  [J/(kg·K)]
RHO_B_CB = RHO_B * C_B   # 3.816e6  [J/(m³·K)]
T_BLOOD = 37.0     # arterial blood temp  [°C]
T_BODY  = 37.0     # baseline body temp   [°C]


# ─────────────────────────────────────────────────────────────────────────────
# Helper: map z coordinate → thermal layer
# ─────────────────────────────────────────────────────────────────────────────

def _build_thermal_arrays(
    z_arr: np.ndarray,
    interfaces: np.ndarray,
    layer_keys: List[str],
    th_db: Dict[str, ThermalMaterial]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return point-wise arrays of thermal properties for a z grid.

    Parameters
    ----------
    z_arr      : (Nz,) spatial grid [m]
    interfaces : (N+1,) cumulative interface positions [m]
    layer_keys : list of thermal DB keys per layer (len == N)
    th_db      : thermal material database

    Returns
    -------
    k_arr    : thermal conductivity [W/(m·K)]
    rho_cp   : volumetric heat capacity [J/(m³·K)]
    wb_arr   : blood perfusion × ρb·cb [W/(m³·K)]
    Qmet_arr : metabolic heat [W/m³]
    """
    Nz = len(z_arr)
    k_arr    = np.zeros(Nz)
    rho_cp   = np.zeros(Nz)
    wb_arr   = np.zeros(Nz)
    Qmet_arr = np.zeros(Nz)

    for iz, z in enumerate(z_arr):
        for il, (z0, z1) in enumerate(zip(interfaces[:-1], interfaces[1:])):
            if z0 - 1e-10 <= z <= z1 + 1e-10:
                key = layer_keys[il]
                mat = th_db.get(key)
                if mat is not None:
                    k_arr[iz]    = mat.k_th
                    rho_cp[iz]   = mat.rho_cp
                    wb_arr[iz]   = mat.omega_b   # already [W/(m³·K)] from DB
                    Qmet_arr[iz] = mat.W_met
                else:
                    # Defaults for non-tissue layers (PZT, gel)
                    k_arr[iz]    = 1.0
                    rho_cp[iz]   = 3.5e6
                    wb_arr[iz]   = 0.0
                    Qmet_arr[iz] = 0.0
                break
        else:
            # Beyond last interface
            mat = th_db.get(layer_keys[-1])
            k_arr[iz]    = mat.k_th if mat else 0.5
            rho_cp[iz]   = mat.rho_cp if mat else 3.7e6

    return k_arr, rho_cp, wb_arr, Qmet_arr


# ─────────────────────────────────────────────────────────────────────────────
# 1D Transient Bioheat Solver (Crank–Nicolson)
# ─────────────────────────────────────────────────────────────────────────────

class BioheatSolver1D:
    """
    1D Pennes PBHE solver through the layered head model.

    Spatial domain: z in [0, z_max]  (depth from transducer face)
    Time domain:    t in [0, t_end]

    Crank–Nicolson discretisation:
      (ρcp/dt) (T_new - T_old) = θ·L(T_new) + (1-θ)·L(T_old) + S

    where L(T) = ∂/∂z(k ∂T/∂z) - wb(T - Tb) + Qmet
          S    = Qus (ultrasound heat source)
          θ    = 0.5 (Crank–Nicolson)
    """

    def __init__(
        self,
        z_arr: np.ndarray,
        Qus: np.ndarray,
        interfaces: np.ndarray,
        layer_keys: List[str],
        th_db: Dict[str, ThermalMaterial],
        dt: float = 0.1,          # time step [s]
        T_init: float = 37.0,     # initial temperature [°C]
        theta: float = 0.5        # CN parameter (0.5 = CN, 1.0 = fully implicit)
    ):
        self.z   = z_arr
        self.Nz  = len(z_arr)
        self.dz  = z_arr[1] - z_arr[0]
        self.dt  = dt
        self.theta = theta

        # Thermal property arrays
        self.k, self.rho_cp, self.wb, self.Qmet = _build_thermal_arrays(
            z_arr, interfaces, layer_keys, th_db
        )

        # Ultrasound source [W/m³]
        self.Qus = Qus

        # Temperature field
        self.T = np.full(self.Nz, T_init)

        # Thermal dose accumulator [s] (equivalent minutes later)
        self.CEM43 = np.zeros(self.Nz)

        # Build FD matrices (time-invariant coefficients)
        self._build_matrices()

    def _build_matrices(self):
        """
        Build LHS and RHS finite-difference matrices for CN scheme.

        Interior points (i=1..N-2):
          a_i T_{i-1} + b_i T_i + c_i T_{i+1} = RHS

        where:
          a_i = -θ · k_{i-1/2} / dz²
          c_i = -θ · k_{i+1/2} / dz²
          b_i = ρcp/dt + θ(k_{i-1/2}+k_{i+1/2})/dz² + θ·wb_i

        Boundary conditions: Dirichlet T=T_body at both ends
        """
        N  = self.Nz
        dz = self.dz
        dt = self.dt
        θ  = self.theta

        k    = self.k
        rc   = self.rho_cp
        wb   = self.wb

        # Interface conductivities (harmonic mean for stability at discontinuities)
        k_half = np.zeros(N)       # k_{i+1/2}
        for i in range(N - 1):
            h1 = k[i]; h2 = k[i + 1]
            k_half[i] = 2 * h1 * h2 / (h1 + h2) if (h1 + h2) > 0 else 0.0
        k_half[-1] = k[-1]

        k_half_m = np.zeros(N)    # k_{i-1/2}
        k_half_m[1:] = k_half[:-1]
        k_half_m[0]  = k[0]

        # Diagonal coefficients
        main  = rc / dt + θ * (k_half_m + k_half) / dz**2 + θ * wb
        upper = -θ * k_half[:-1] / dz**2
        lower = -θ * k_half_m[1:] / dz**2

        # LHS matrix (implicit side)
        self.A_lhs = (
            diags(main,   0, format='csc') +
            diags(upper,  1, format='csc') +
            diags(lower, -1, format='csc')
        )

        # RHS operator (explicit side): coefficients have opposite sign
        main_rhs  = rc / dt - (1 - θ) * (k_half_m + k_half) / dz**2 - (1 - θ) * wb
        upper_rhs = (1 - θ) * k_half[:-1] / dz**2
        lower_rhs = (1 - θ) * k_half_m[1:] / dz**2

        self.A_rhs = (
            diags(main_rhs,  0, format='csc') +
            diags(upper_rhs, 1, format='csc') +
            diags(lower_rhs,-1, format='csc')
        )

        # Precompute perfusion baseline: wb * T_blood + Qmet
        self.source_steady = self.wb * T_BLOOD + self.Qmet

        # Boundary rows: Dirichlet
        self.A_lhs = self.A_lhs.tolil()
        self.A_lhs[0, :] = 0; self.A_lhs[0, 0] = 1.0
        self.A_lhs[-1, :] = 0; self.A_lhs[-1, -1] = 1.0
        self.A_lhs = self.A_lhs.tocsc()

    def step(self, us_on: bool = True):
        """Advance one time step dt."""
        T = self.T
        Qus = self.Qus if us_on else np.zeros_like(self.Qus)

        # RHS vector
        b = self.A_rhs @ T + self.source_steady + Qus

        # Boundary conditions
        b[0]  = T_BODY   # surface (skin/transducer face)
        b[-1] = T_BODY   # deep tissue

        # Solve
        self.T = spsolve(self.A_lhs, b)

        # Accumulate thermal dose (CEM43)
        self._accumulate_cem43()

    def _accumulate_cem43(self):
        """
        Update CEM43 thermal dose [cumulative equivalent minutes at 43°C].
        CEM43 += dt/60 · R^(43-T)
        R = 0.5 for T ≥ 43°C, R = 0.25 for T < 43°C
        """
        T = self.T
        R = np.where(T >= 43.0, 0.5, 0.25)
        self.CEM43 += (self.dt / 60.0) * R ** (43.0 - T)

    def run(
        self, t_end: float, us_on_time: float = None
    ) -> Dict:
        """
        Run transient simulation.

        Parameters
        ----------
        t_end      : total simulation time [s]
        us_on_time : duration of US exposure [s] (None = full duration)

        Returns
        -------
        dict with time history and final fields
        """
        n_steps = int(np.ceil(t_end / self.dt))
        if us_on_time is None:
            us_on_time = t_end

        T_history = [self.T.copy()]
        t_arr = [0.0]
        T_peak_history = [np.max(self.T)]

        for i in range(n_steps):
            t_now = (i + 1) * self.dt
            us_on = (t_now <= us_on_time)
            self.step(us_on=us_on)
            T_history.append(self.T.copy())
            t_arr.append(t_now)
            T_peak_history.append(np.max(self.T))

        return {
            'z': self.z,
            't': np.array(t_arr),
            'T_history': np.array(T_history),  # (n_steps+1, Nz)
            'T_final': self.T.copy(),
            'CEM43': self.CEM43.copy(),
            'T_peak_history': np.array(T_peak_history),
            'delta_T_max': np.max(self.T) - T_BODY,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2D Axisymmetric Bioheat Solver
# ─────────────────────────────────────────────────────────────────────────────

class BioheatSolver2D:
    """
    2D axisymmetric Pennes PBHE in the brain focal region.

    Domain: r ∈ [0, r_max], z ∈ [0, z_max]  (brain coordinates)
    Operator splitting: alternating-direction implicit (ADI)

    Each half-step:
      Radial sweep   (CN in r, explicit in z)
      Axial sweep    (CN in z, explicit in r)
    """

    def __init__(
        self,
        r_arr: np.ndarray,
        z_arr: np.ndarray,
        Qus_2d: np.ndarray,         # (Nz, Nr) [W/m³]
        th_mat: ThermalMaterial,    # uniform brain material
        dt: float = 0.1,
        T_init: float = 37.0
    ):
        self.r   = r_arr
        self.z   = z_arr
        self.Nr  = len(r_arr)
        self.Nz  = len(z_arr)
        self.dr  = r_arr[1] - r_arr[0]
        self.dz  = z_arr[1] - z_arr[0]
        self.dt  = dt

        self.k    = th_mat.k_th
        self.rc   = th_mat.rho_cp
        self.wb   = th_mat.omega_b
        self.Qmet = th_mat.W_met

        self.Qus  = Qus_2d
        self.T    = np.full((self.Nz, self.Nr), T_init)
        self.CEM43 = np.zeros((self.Nz, self.Nr))

    def _radial_sweep(self, T_old: np.ndarray) -> np.ndarray:
        """CN sweep in radial direction, explicit in z."""
        k  = self.k; rc = self.rc; wb = self.wb
        dr = self.dr; dt = self.dt; r = self.r
        Nr = self.Nr; Nz = self.Nz

        T_new = T_old.copy()
        θ = 0.5

        for iz in range(Nz):
            # Build 1D CN system in r for this z slice
            # ∂/∂r(r·∂T/∂r) / r  contribution
            r_half = r + dr / 2       # r_{i+1/2}
            r_half_m = np.maximum(r - dr / 2, dr / 4)  # r_{i-1/2}

            coeff_p = k * r_half / (r * dr**2)
            coeff_m = k * r_half_m / (r * dr**2)

            main  = rc / (dt * 2) + θ * (coeff_p + coeff_m) + θ * wb
            upper = -θ * coeff_p[:-1]
            lower = -θ * coeff_m[1:]

            A = (diags(main,   0, format='csc') +
                 diags(upper,  1, format='csc') +
                 diags(lower, -1, format='csc')).tolil()

            # Axis BC: symmetry (∂T/∂r = 0)
            A[0, :] = 0; A[0, 0] = 1.0; A[0, 1] = -1.0
            # Outer BC: Dirichlet T = T_body
            A[-1, :] = 0; A[-1, -1] = 1.0
            A = A.tocsc()

            T_row = T_old[iz]
            main_rhs  = rc / (dt * 2) - (1 - θ) * (coeff_p + coeff_m) - (1 - θ) * wb
            upper_rhs = (1 - θ) * coeff_p[:-1]
            lower_rhs = (1 - θ) * coeff_m[1:]

            A_rhs = (diags(main_rhs,  0, format='csc') +
                     diags(upper_rhs, 1, format='csc') +
                     diags(lower_rhs,-1, format='csc'))

            b = A_rhs @ T_row + self.wb * T_BLOOD + self.Qmet + self.Qus[iz]
            b[0]  = 0.0         # axis symmetry rhs
            b[-1] = T_BODY

            T_new[iz] = spsolve(A, b)

        return T_new

    def _axial_sweep(self, T_old: np.ndarray) -> np.ndarray:
        """CN sweep in axial direction, explicit in r."""
        k  = self.k; rc = self.rc; wb = self.wb
        dz = self.dz; dt = self.dt
        Nr = self.Nr; Nz = self.Nz

        T_new = T_old.copy()
        θ = 0.5

        for ir in range(Nr):
            coeff = k / dz**2
            main  = rc / (dt * 2) + θ * 2 * coeff + θ * wb
            upper = -θ * coeff * np.ones(Nz - 1)
            lower = -θ * coeff * np.ones(Nz - 1)

            A = (diags(np.full(Nz, main), 0, format='csc') +
                 diags(upper,  1, format='csc') +
                 diags(lower, -1, format='csc')).tolil()

            A[0, :] = 0; A[0, 0] = 1.0
            A[-1, :] = 0; A[-1, -1] = 1.0
            A = A.tocsc()

            T_col = T_old[:, ir]
            main_rhs  = rc / (dt * 2) - (1 - θ) * 2 * coeff - (1 - θ) * wb

            A_rhs = (diags(np.full(Nz, main_rhs), 0, format='csc') +
                     diags((1 - θ) * coeff * np.ones(Nz - 1),  1, format='csc') +
                     diags((1 - θ) * coeff * np.ones(Nz - 1), -1, format='csc'))

            b = A_rhs @ T_col + self.wb * T_BLOOD + self.Qmet + self.Qus[:, ir]
            b[0]  = T_BODY
            b[-1] = T_BODY

            T_new[:, ir] = spsolve(A, b)

        return T_new

    def step(self, us_on: bool = True):
        """One ADI time step."""
        Qus_eff = self.Qus if us_on else np.zeros_like(self.Qus)
        _Qus_save = self.Qus
        self.Qus  = Qus_eff

        T_half = self._radial_sweep(self.T)
        self.T  = self._axial_sweep(T_half)

        self.Qus = _Qus_save

        # CEM43
        R = np.where(self.T >= 43.0, 0.5, 0.25)
        self.CEM43 += (self.dt / 60.0) * R ** (43.0 - self.T)

    def run(self, t_end: float, us_on_time: float = None) -> Dict:
        """Run full transient simulation."""
        n_steps = int(np.ceil(t_end / self.dt))
        if us_on_time is None:
            us_on_time = t_end

        T_history_peak = [np.max(self.T)]
        t_arr = [0.0]

        for i in range(n_steps):
            t_now = (i + 1) * self.dt
            self.step(us_on=(t_now <= us_on_time))
            T_history_peak.append(np.max(self.T))
            t_arr.append(t_now)

        return {
            'r': self.r, 'z': self.z,
            't': np.array(t_arr),
            'T_final': self.T.copy(),
            'CEM43': self.CEM43.copy(),
            'T_peak_history': np.array(T_history_peak),
            'delta_T_max': np.max(self.T) - T_BODY,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Steady-State 1D Bioheat (direct solve)
# ─────────────────────────────────────────────────────────────────────────────

def steady_state_1d(
    z_arr: np.ndarray,
    Qus: np.ndarray,
    interfaces: np.ndarray,
    layer_keys: List[str],
    th_db: Dict[str, ThermalMaterial]
) -> np.ndarray:
    """
    Solve the steady-state PBHE directly:
      d/dz(k dT/dz) - wb(T - Tb) + Qmet + Qus = 0
    ↔  -d/dz(k dT/dz) + wb·T = wb·Tb + Qmet + Qus

    Returns temperature array T(z) [°C].
    """
    k, rc, wb, Qmet = _build_thermal_arrays(z_arr, interfaces, layer_keys, th_db)
    Nz = len(z_arr)
    dz = z_arr[1] - z_arr[0]

    # Interface conductivities
    k_half = np.zeros(Nz)
    for i in range(Nz - 1):
        h1 = k[i]; h2 = k[i + 1]
        k_half[i] = 2 * h1 * h2 / (h1 + h2 + 1e-30)
    k_half[-1] = k[-1]
    k_half_m    = np.zeros(Nz)
    k_half_m[1:] = k_half[:-1]
    k_half_m[0]  = k[0]

    main  = (k_half_m + k_half) / dz**2 + wb
    upper = -k_half[:-1] / dz**2
    lower = -k_half_m[1:] / dz**2

    A = (diags(main,   0, format='csc') +
         diags(upper,  1, format='csc') +
         diags(lower, -1, format='csc')).tolil()

    # Dirichlet BCs
    A[0, :] = 0; A[0, 0] = 1.0
    A[-1, :] = 0; A[-1, -1] = 1.0
    A = A.tocsc()

    b = wb * T_BLOOD + Qmet + Qus
    b[0]  = T_BODY
    b[-1] = T_BODY

    return spsolve(A, b)


# ─────────────────────────────────────────────────────────────────────────────
# Safety Metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SafetyMetrics:
    """FDA and clinical safety metrics for tFUS."""
    ISPTA_W_cm2: float      # spatial-peak temporal-average intensity [W/cm²]
    MI: float               # mechanical index [-]
    TI: float               # thermal index [-]
    CEM43_max: float        # peak thermal dose [min]
    delta_T_max: float      # peak temperature rise [°C]
    lesion_volume_mm3: float # volume where CEM43 >= 240 min [mm³]

    def print_report(self):
        print("\n" + "=" * 55)
        print("  tFUS SAFETY METRICS REPORT")
        print("=" * 55)
        print(f"  ISPTA          : {self.ISPTA_W_cm2:.3f} W/cm²   (FDA limit: 720 mW/cm²)")
        print(f"  MI             : {self.MI:.3f}           (FDA limit: 1.9)")
        print(f"  TI             : {self.TI:.3f}           (guideline: < 6)")
        print(f"  Peak ΔT        : {self.delta_T_max:.3f} °C")
        print(f"  Peak CEM43     : {self.CEM43_max:.4f} min")
        print(f"  Lesion volume  : {self.lesion_volume_mm3:.3f} mm³")

        status = []
        if self.ISPTA_W_cm2 > 0.72:
            status.append("⚠ ISPTA exceeds FDA limit")
        if self.MI > 1.9:
            status.append("⚠ MI exceeds FDA limit")
        if self.delta_T_max > 1.0:
            status.append("⚠ ΔT > 1°C (significant heating)")
        if not status:
            print("  Status         : ✓ All metrics within safe range")
        else:
            for s in status:
                print(f"  Status         : {s}")
        print("=" * 55)


def compute_safety_metrics(
    P_peak_Pa: float,
    f_Hz: float,
    I_spta_W_m2: float,
    P_total_acoustic_W: float,
    CEM43: np.ndarray,
    delta_T_max: float,
    dV_m3: float = 1e-9  # voxel volume [m³]
) -> SafetyMetrics:
    """Compute standard tFUS safety metrics."""
    f_MHz = f_Hz / 1e6

    ISPTA = I_spta_W_m2 * 1e-4   # W/m² -> W/cm²
    MI    = (P_peak_Pa * 1e-6) / np.sqrt(f_MHz)  # [MPa/sqrt(MHz)]
    TI    = P_total_acoustic_W / 0.040             # reference: 40 mW

    # Thermal lesion: CEM43 >= 240 min threshold (brain)
    lesion_voxels = np.sum(CEM43 >= 240.0)
    lesion_volume_mm3 = lesion_voxels * dV_m3 * 1e9  # m³ -> mm³

    return SafetyMetrics(
        ISPTA_W_cm2=ISPTA,
        MI=MI,
        TI=TI,
        CEM43_max=float(np.max(CEM43)),
        delta_T_max=delta_T_max,
        lesion_volume_mm3=lesion_volume_mm3
    )


# ─────────────────────────────────────────────────────────────────────────────
# Focal Volume & -6dB Beam Metrics
# ─────────────────────────────────────────────────────────────────────────────

def focal_volume_metrics(
    T_2d: np.ndarray,
    r_arr: np.ndarray,
    z_arr: np.ndarray,
    threshold_dT: float = 0.5   # °C above baseline
) -> Dict:
    """
    Compute focal heating metrics from 2D temperature map.

    Returns
    -------
    dict: {z_focal, r_focal, FWHM_axial_mm, FWHM_lateral_mm, focal_volume_mm3}
    """
    dT = T_2d - T_BODY

    # Peak location
    iz_pk, ir_pk = np.unravel_index(np.argmax(dT), dT.shape)
    z_focal = z_arr[iz_pk]
    r_focal = r_arr[ir_pk]
    dT_peak = dT[iz_pk, ir_pk]

    if dT_peak <= 0:
        return {'z_focal': z_focal, 'r_focal': r_focal,
                'FWHM_axial_mm': 0.0, 'FWHM_lateral_mm': 0.0,
                'focal_volume_mm3': 0.0, 'dT_peak': 0.0}

    half_max = dT_peak / 2.0

    # Axial FWHM (along z at r=r_focal)
    axial_prof = dT[:, ir_pk]
    above = axial_prof >= half_max
    if above.any():
        idx_ax = np.where(above)[0]
        fwhm_axial = (idx_ax[-1] - idx_ax[0]) * (z_arr[1] - z_arr[0]) * 1e3
    else:
        fwhm_axial = 0.0

    # Lateral FWHM (along r at z=z_focal)
    lat_prof = dT[iz_pk, :]
    above_lat = lat_prof >= half_max
    if above_lat.any():
        idx_lat = np.where(above_lat)[0]
        fwhm_lat = (idx_lat[-1] - idx_lat[0]) * (r_arr[1] - r_arr[0]) * 1e3
    else:
        fwhm_lat = 0.0

    # Ellipsoidal focal volume approximation
    a_ax  = fwhm_axial / 2  # mm
    a_lat = fwhm_lat / 2
    vol_mm3 = (4 / 3) * np.pi * a_ax * a_lat**2

    return {
        'z_focal': z_focal, 'r_focal': r_focal,
        'FWHM_axial_mm': fwhm_axial,
        'FWHM_lateral_mm': fwhm_lat,
        'focal_volume_mm3': vol_mm3,
        'dT_peak': dT_peak
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_bioheat_simulation(
    f_MHz: float = 0.5,
    p0_Pa: float = 200e3,
    t_us_s: float = 30.0,
    t_cool_s: float = 30.0,
    dt: float = 0.5
):
    """
    Full tFUS bioheat pipeline:
      1. Acoustic source → Module 03 Westervelt 1D + 2D KZK
      2. Q_abs heat source computation
      3. 1D transient PBHE (full head, heating + cooling)
      4. 2D axisymmetric PBHE (brain focal region)
      5. Safety metrics and plots
    """
    print(f"\n{'='*65}")
    print(f"  tFUS Bioheat Transfer Simulation — {f_MHz} MHz, {p0_Pa/1e3:.0f} kPa, {t_us_s}s")
    print(f"{'='*65}")

    f0 = f_MHz * 1e6
    ac_db = build_acoustic_database()
    th_db = build_thermal_database()
    interfaces = get_layer_interfaces()

    # ── Step 1: Westervelt 1D acoustic solution ──────────────────────────────
    layer_stack = [(ac_db.get(l["name"], ac_db["gray_matter"]),
                    l["thickness_mm"] * 1e-3) for l in LAYER_STACK]
    z_total = interfaces[-1]
    z_arr   = np.linspace(0, z_total, 600)

    print("\n[1/5] Westervelt 1D acoustic propagation...")
    result_1d = westervelt_1d_layered(z_arr, p0_Pa, f0, layer_stack, n_harmonics=3)

    rho_1d   = result_1d['rho']
    c_1d     = result_1d['c']
    alpha_1d = result_1d['alpha']
    Q_abs_1d = acoustic_absorption_power(result_1d['P_total'], alpha_1d, rho_1d, c_1d)

    # ── Step 2: 2D KZK in brain ──────────────────────────────────────────────
    print("[2/5] 2D KZK focal field in brain...")
    r_max = 12e-3; z_brain = 50e-3
    Nr = 60; Nz_brain = 80
    r_arr_2d = np.linspace(1e-6, r_max, Nr)
    z_arr_2d = np.linspace(0, z_brain, Nz_brain)

    iz_brain_entry = np.argmin(np.abs(z_arr - interfaces[7]))
    p_entry = np.abs(result_1d['P1'][iz_brain_entry])
    a_eff = 10e-3
    p0_2d = p_entry * np.exp(-r_arr_2d**2 / (2 * (a_eff / 3)**2))

    brain_ac = ac_db["gray_matter"]
    result_2d = kzk_2d_axisymmetric(r_arr_2d, z_arr_2d, p0_2d, f0, brain_ac, n_harmonics=2)

    # Acoustic absorption power density in 2D [W/m³]
    P_tot_2d = result_2d['P_total']   # (Nz, Nr)
    alpha_brain = absorption_Np_m(brain_ac, f0)
    rho_brain = brain_ac.rho; c_brain = brain_ac.c
    Q_abs_2d = 2 * alpha_brain * P_tot_2d**2 / (2 * rho_brain * c_brain)

    # ── Step 3: 1D transient bioheat ──────────────────────────────────────────
    print(f"[3/5] 1D transient bioheat ({t_us_s}s on + {t_cool_s}s cool)...")

    layer_keys_1d = [l["name"] if l["name"] in th_db else
                     ("skull" if "skull" in l["name"] else "gray_matter")
                     for l in LAYER_STACK]

    solver_1d = BioheatSolver1D(
        z_arr=z_arr, Qus=Q_abs_1d,
        interfaces=interfaces, layer_keys=layer_keys_1d, th_db=th_db,
        dt=dt
    )
    result_heat = solver_1d.run(t_end=t_us_s, us_on_time=t_us_s)

    # Cooling phase (US off)
    result_cool = solver_1d.run(t_end=t_cool_s, us_on_time=0.0)

    T_final_1d = solver_1d.T.copy()
    CEM43_1d   = solver_1d.CEM43.copy()

    print(f"    Peak ΔT (1D): {result_heat['delta_T_max']:.3f} °C")
    print(f"    Peak CEM43 : {CEM43_1d.max():.4f} min")

    # ── Step 4: 2D transient bioheat ──────────────────────────────────────────
    print(f"[4/5] 2D axisymmetric bioheat (brain focal region)...")

    brain_th = th_db["gray_matter"]
    solver_2d = BioheatSolver2D(
        r_arr=r_arr_2d, z_arr=z_arr_2d,
        Qus_2d=Q_abs_2d, th_mat=brain_th, dt=dt
    )
    res_2d = solver_2d.run(t_end=t_us_s, us_on_time=t_us_s)
    T_final_2d = res_2d['T_final']
    CEM43_2d   = res_2d['CEM43']

    # Focal metrics
    fv = focal_volume_metrics(T_final_2d, r_arr_2d, z_arr_2d)
    print(f"    Peak ΔT (2D): {fv['dT_peak']:.3f} °C")
    print(f"    FWHM axial  : {fv['FWHM_axial_mm']:.2f} mm")
    print(f"    FWHM lateral: {fv['FWHM_lateral_mm']:.2f} mm")
    print(f"    Focal volume: {fv['focal_volume_mm3']:.3f} mm³")

    # ── Step 5: Safety metrics ────────────────────────────────────────────────
    print("[5/5] Computing safety metrics...")

    I_peak = np.max(result_1d['P_total']**2 / (2 * rho_1d * c_1d))
    P_total_ac = np.trapz(Q_abs_1d, z_arr) * np.pi * (10e-3)**2

    dV = (r_arr_2d[1] - r_arr_2d[0]) * (z_arr_2d[1] - z_arr_2d[0]) * r_arr_2d.mean()
    metrics = compute_safety_metrics(
        P_peak_Pa=p0_Pa, f_Hz=f0,
        I_spta_W_m2=I_peak,
        P_total_acoustic_W=P_total_ac,
        CEM43=CEM43_2d,
        delta_T_max=fv['dT_peak'],
        dV_m3=float(dV)
    )
    metrics.print_report()

    # ── Plots ─────────────────────────────────────────────────────────────────
    _make_plots(
        z_arr, Q_abs_1d, result_heat, result_cool,
        T_final_1d, CEM43_1d,
        r_arr_2d, z_arr_2d, T_final_2d, CEM43_2d,
        interfaces, fv, f_MHz, t_us_s
    )

    return {
        '1d': {'z': z_arr, 'Q_abs': Q_abs_1d, 'T_final': T_final_1d, 'CEM43': CEM43_1d},
        '2d': {'r': r_arr_2d, 'z': z_arr_2d, 'T_final': T_final_2d, 'CEM43': CEM43_2d,
                'Q_abs': Q_abs_2d},
        'metrics': metrics,
        'focal': fv,
        'result_heat': result_heat,
        'result_cool': result_cool,
    }


def _make_plots(
    z_arr, Q_abs_1d, result_heat, result_cool,
    T_final_1d, CEM43_1d,
    r_arr_2d, z_arr_2d, T_final_2d, CEM43_2d,
    interfaces, fv, f_MHz, t_us_s
):
    fig = plt.figure(figsize=(20, 12))
    fig.suptitle(
        f"tFUS Bioheat Transfer — {f_MHz} MHz | {t_us_s}s exposure",
        fontsize=14, fontweight='bold'
    )
    gs = fig.add_gridspec(3, 4, hspace=0.45, wspace=0.38)

    # ── Row 0 ─────────────────────────────────────────────────────────────────
    # 0,0: Acoustic absorption power density (1D)
    ax = fig.add_subplot(gs[0, 0])
    ax.fill_between(z_arr * 1e3, Q_abs_1d, alpha=0.6, color='orangered')
    ax.set_xlabel("Depth z [mm]"); ax.set_ylabel("Q_abs [W/m³]")
    ax.set_title("Acoustic Absorption\nPower Density")
    for zi in interfaces[1:-1]:
        ax.axvline(zi * 1e3, color='gray', ls='--', lw=0.7, alpha=0.5)
    ax.grid(True, alpha=0.3)

    # 0,1: Temperature rise vs depth (steady-state & final)
    ax = fig.add_subplot(gs[0, 1])
    T_ss = result_heat['T_history'][-1]
    ax.plot(z_arr * 1e3, T_ss - 37.0, 'r-', lw=2, label=f'End of US ({t_us_s}s)')
    ax.plot(z_arr * 1e3, result_cool['T_history'][-1] - 37.0, 'b--', lw=1.8, label='After cooling')
    for zi in interfaces[1:-1]:
        ax.axvline(zi * 1e3, color='gray', ls='--', lw=0.7, alpha=0.5)
    ax.set_xlabel("Depth z [mm]"); ax.set_ylabel("ΔT [°C]")
    ax.set_title("Temperature Rise\nThrough Head")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 0,2: Peak temperature vs time (1D)
    ax = fig.add_subplot(gs[0, 2])
    t_heat = result_heat['t']
    t_cool = result_cool['t'] + t_heat[-1]
    T_pk_heat = result_heat['T_peak_history']
    T_pk_cool = result_cool['T_peak_history']
    ax.plot(t_heat, T_pk_heat - 37.0, 'r-', lw=2, label='Heating')
    ax.plot(t_cool, T_pk_cool - 37.0, 'b--', lw=1.8, label='Cooling')
    ax.axvline(t_heat[-1], color='k', ls=':', lw=1)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Peak ΔT [°C]")
    ax.set_title("Peak Temperature vs Time")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 0,3: CEM43 (1D)
    ax = fig.add_subplot(gs[0, 3])
    ax.semilogy(z_arr * 1e3, CEM43_1d + 1e-12, 'purple', lw=1.8)
    ax.axhline(240, color='r', ls='--', lw=1.2, label='Lesion threshold (240 min)')
    ax.set_xlabel("Depth z [mm]"); ax.set_ylabel("CEM43 [min]")
    ax.set_title("Thermal Dose CEM43")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # ── Row 1: 2D fields ──────────────────────────────────────────────────────
    # 1,0–1,1: ΔT map
    ax = fig.add_subplot(gs[1, 0:2])
    dT2 = T_final_2d - 37.0
    im = ax.contourf(r_arr_2d * 1e3, z_arr_2d * 1e3, dT2,
                     levels=40, cmap='hot')
    ax.contour(r_arr_2d * 1e3, z_arr_2d * 1e3, dT2,
               levels=[0.5], colors='cyan', linewidths=1.2)
    plt.colorbar(im, ax=ax, label="ΔT [°C]")
    ax.set_xlabel("Radial r [mm]"); ax.set_ylabel("Axial z [mm]")
    ax.set_title(f"2D Temperature Rise (Brain) — Peak ΔT = {fv['dT_peak']:.2f}°C")
    if fv['dT_peak'] > 0:
        ax.plot(fv['r_focal']*1e3, fv['z_focal']*1e3, 'c+', ms=12, mew=2)

    # 1,2–1,3: CEM43 2D map
    ax = fig.add_subplot(gs[1, 2:4])
    CEM_plot = np.log10(CEM43_2d + 1e-12)
    im2 = ax.contourf(r_arr_2d * 1e3, z_arr_2d * 1e3, CEM_plot,
                      levels=40, cmap='plasma')
    # Lesion contour
    ax.contour(r_arr_2d * 1e3, z_arr_2d * 1e3, CEM43_2d,
               levels=[240.0], colors='white', linewidths=2, linestyles='--')
    plt.colorbar(im2, ax=ax, label="log₁₀(CEM43 + ε) [min]")
    ax.set_xlabel("Radial r [mm]"); ax.set_ylabel("Axial z [mm]")
    ax.set_title("2D Thermal Dose log₁₀(CEM43)  [dashed = 240 min lesion threshold]")

    # ── Row 2: Profiles ───────────────────────────────────────────────────────
    # 2,0: On-axis temperature profile
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(z_arr_2d * 1e3, T_final_2d[:, 0] - 37.0, 'r-', lw=2)
    ax.set_xlabel("Axial z [mm]"); ax.set_ylabel("ΔT [°C]")
    ax.set_title("Axial ΔT Profile (r=0)")
    ax.grid(True, alpha=0.3)

    # 2,1: Lateral profile at focal plane
    ax = fig.add_subplot(gs[2, 1])
    iz_pk = np.argmax(T_final_2d[:, 0] - 37.0)
    ax.plot(r_arr_2d * 1e3, T_final_2d[iz_pk, :] - 37.0, 'b-', lw=2)
    ax.axhline((T_final_2d[iz_pk, 0] - 37.0) / 2,
               color='gray', ls='--', lw=1, label='Half-max')
    ax.set_xlabel("Radial r [mm]"); ax.set_ylabel("ΔT [°C]")
    ax.set_title(f"Lateral ΔT at Focus\n(FWHM = {fv['FWHM_lateral_mm']:.2f} mm)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 2,2: Spatial CEM43 on-axis
    ax = fig.add_subplot(gs[2, 2])
    ax.plot(z_arr_2d * 1e3, CEM43_2d[:, 0], 'purple', lw=2)
    ax.axhline(240, color='r', ls='--', lw=1.2, label='Lesion (240 min)')
    ax.set_xlabel("Axial z [mm]"); ax.set_ylabel("CEM43 [min]")
    ax.set_title("On-axis Thermal Dose")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # 2,3: Focal metrics text summary
    ax = fig.add_subplot(gs[2, 3])
    ax.axis('off')
    summary = (
        f"FOCAL HEATING SUMMARY\n"
        f"{'─'*28}\n"
        f"Peak ΔT       : {fv['dT_peak']:.3f} °C\n"
        f"FWHM axial    : {fv['FWHM_axial_mm']:.2f} mm\n"
        f"FWHM lateral  : {fv['FWHM_lateral_mm']:.2f} mm\n"
        f"Focal volume  : {fv['focal_volume_mm3']:.2f} mm³\n"
        f"{'─'*28}\n"
        f"Peak CEM43    : {CEM43_2d.max():.4f} min\n"
        f"Lesion formed : {'YES' if CEM43_2d.max() >= 240 else 'NO'}\n"
        f"{'─'*28}\n"
        f"Exposure time : {t_us_s} s\n"
        f"Frequency     : {f_MHz} MHz\n"
        f"Source press. : {200:.0f} kPa"
    )
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
            fontsize=9.5, verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    out = "/home/claude/tfus_pinn/outputs/m04_bioheat_simulation.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nFigure saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_bioheat_simulation(
        f_MHz=0.5,
        p0_Pa=200e3,
        t_us_s=30.0,
        t_cool_s=30.0,
        dt=0.5
    )
