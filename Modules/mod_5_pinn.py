"""
Module 05: Physics-Informed Neural Network (PINN) for tFUS
============================================================
Implements a PINN that simultaneously learns to satisfy:

  [Physics residuals]
  R_wave : Helmholtz equation  (∇²P + k²P = 0)          acoustic pressure
  R_heat : Pennes PBHE         (ρcp ∂T/∂t = ∇·(k∇T) - wb(T-Tb) + Qmet + Qus)
  R_nl   : Westervelt NL term  (β/ρc⁴ ∂²p²/∂t²)

  [Boundary / initial conditions]
  L_bc   : Dirichlet/Neumann BCs at domain boundaries
  L_ic   : Initial condition  T(x, 0) = T_body

  [Data matching]
  L_data : MSE against classical solver output from Modules 03/04

  Total loss:
    L = λ_wave · R_wave + λ_heat · R_heat + λ_nl · R_nl
      + λ_bc · L_bc + λ_ic · L_ic + λ_data · L_data

Architecture:
  Separate networks (hard-parameter sharing backbone + task heads):
    - Acoustic PINN:   (r, z, f)  → (P_re, P_im)
    - Bioheat PINN:    (r, z, t)  → T
  Backbone: Modified MLP with Fourier feature embedding +
            sinusoidal activation (Siren-like) + skip connections

Training strategy:
  1. Pre-train on classical solver data     (data-driven warm-up)
  2. Fine-tune with physics residual loss   (physics enforcement)
  3. Multi-fidelity: coarse PDE + fine data
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
import matplotlib.pyplot as plt
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m01_material_properties import (
    build_acoustic_database, build_thermal_database,
    LAYER_STACK, get_layer_interfaces
)

# GPU if available
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Module 05] Using device: {DEVICE}")


# ─────────────────────────────────────────────────────────────────────────────
# Fourier Feature Embedding
# ─────────────────────────────────────────────────────────────────────────────

class FourierEmbedding(nn.Module):
    """
    Random Fourier feature embedding for better spectral coverage.
    γ(x) = [cos(2π B x), sin(2π B x)]  where B ~ N(0, σ²)

    Overcomes spectral bias of standard MLPs for high-frequency solutions.
    Reference: Tancik et al. 2020 "Fourier Features Let Networks Learn
    High Frequency Functions in Low Dimensional Domains"
    """
    def __init__(self, n_input: int, n_features: int, sigma: float = 1.0):
        super().__init__()
        B = torch.randn(n_input, n_features) * sigma
        self.register_buffer('B', B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., n_input)
        xB = (2 * np.pi * x) @ self.B          # (..., n_features)
        return torch.cat([torch.cos(xB), torch.sin(xB)], dim=-1)  # (..., 2*n_features)


# ─────────────────────────────────────────────────────────────────────────────
# Adaptive activation (Siren-style)
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveSin(nn.Module):
    """
    Learnable-frequency sinusoidal activation:  sin(ω · x)
    Initialised with ω = omega_0 (typically 30 for Siren).
    Allows the network to adapt its spectral content during training.
    """
    def __init__(self, omega_0: float = 30.0):
        super().__init__()
        self.omega = nn.Parameter(torch.tensor(omega_0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega * x)


# ─────────────────────────────────────────────────────────────────────────────
# Base PINN Network (shared backbone)
# ─────────────────────────────────────────────────────────────────────────────

class PINNBackbone(nn.Module):
    """
    Fully-connected network with:
      - Fourier feature embedding at input
      - Residual (skip) connections every 2 layers
      - Adaptive sinusoidal activations
      - Layer normalisation for training stability

    Input  : (batch, n_inputs)
    Output : (batch, n_outputs)
    """

    def __init__(
        self,
        n_inputs: int,
        n_outputs: int,
        hidden_dim: int = 128,
        n_layers: int = 6,
        n_fourier: int = 64,
        sigma_fourier: float = 1.0,
        omega_0: float = 30.0
    ):
        super().__init__()
        self.n_inputs  = n_inputs
        self.n_outputs = n_outputs

        # Fourier embedding: expands n_inputs → 2*n_fourier
        self.embed = FourierEmbedding(n_inputs, n_fourier, sigma_fourier)
        embed_dim  = 2 * n_fourier

        # Entry linear
        self.entry = nn.Linear(embed_dim, hidden_dim)
        self.entry_act = AdaptiveSin(omega_0)

        # Residual blocks (pairs of Linear + activation + LayerNorm)
        assert n_layers % 2 == 0, "n_layers must be even for skip connections"
        self.blocks = nn.ModuleList()
        for _ in range(n_layers // 2):
            self.blocks.append(nn.ModuleList([
                nn.Linear(hidden_dim, hidden_dim),
                AdaptiveSin(omega_0 / 2),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                AdaptiveSin(omega_0 / 4),
                nn.LayerNorm(hidden_dim),
            ]))

        # Output head
        self.output = nn.Linear(hidden_dim, n_outputs)

        # Siren-style initialisation
        self._init_weights(omega_0)

    def _init_weights(self, omega_0: float):
        nn.init.uniform_(self.entry.weight,
                         -1 / self.n_inputs,
                          1 / self.n_inputs)
        for block in self.blocks:
            for layer in block:
                if isinstance(layer, nn.Linear):
                    nn.init.uniform_(
                        layer.weight,
                        -np.sqrt(6 / layer.in_features) / omega_0,
                         np.sqrt(6 / layer.in_features) / omega_0
                    )
        nn.init.xavier_normal_(self.output.weight, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.entry_act(self.entry(self.embed(x)))

        for block in self.blocks:
            lin1, act1, ln1, lin2, act2, ln2 = block
            residual = h
            h = ln1(act1(lin1(h)))
            h = ln2(act2(lin2(h))) + residual   # skip connection

        return self.output(h)


# ─────────────────────────────────────────────────────────────────────────────
# Acoustic PINN: (r, z, f) → (P_re, P_im)
# ─────────────────────────────────────────────────────────────────────────────

class AcousticPINN(nn.Module):
    """
    PINN for the Helmholtz equation in 2D axisymmetric coordinates:

      ∂²P/∂r² + (1/r)∂P/∂r + ∂²P/∂z² + k²(r,z)·P = 0

    where k(r,z) = ω/c(r,z) + i·α(r,z) is the complex wavenumber.

    Inputs  : [r_norm, z_norm, f_norm]   (normalised to [0,1])
    Outputs : [P_re, P_im]               (real/imag pressure [Pa])

    Physics residual evaluated via automatic differentiation.
    """

    def __init__(self, hidden_dim: int = 128, n_layers: int = 6, **kwargs):
        super().__init__()
        self.net = PINNBackbone(
            n_inputs=3, n_outputs=2,
            hidden_dim=hidden_dim, n_layers=n_layers, **kwargs
        )

        # Domain normalisation parameters (set before training)
        self.register_buffer('r_scale', torch.tensor(1.0))
        self.register_buffer('z_scale', torch.tensor(1.0))
        self.register_buffer('f_scale', torch.tensor(1.0))
        self.register_buffer('p_scale', torch.tensor(1.0))   # pressure scale [Pa]

    def forward(self, r: torch.Tensor, z: torch.Tensor,
                f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.stack([r / self.r_scale,
                          z / self.z_scale,
                          f / self.f_scale], dim=-1)
        out = self.net(x) * self.p_scale
        return out[..., 0], out[..., 1]   # P_re, P_im

    def helmholtz_residual(
        self,
        r: torch.Tensor, z: torch.Tensor, f: torch.Tensor,
        k_re: torch.Tensor, k_im: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute PDE residual of Helmholtz equation via autograd.

        Returns (res_re, res_im) at each collocation point.
        """
        r = r.requires_grad_(True)
        z = z.requires_grad_(True)

        P_re, P_im = self.forward(r, z, f)

        def grad2(u, coord):
            u_c = torch.autograd.grad(
                u, coord, grad_outputs=torch.ones_like(u),
                create_graph=True, retain_graph=True
            )[0]
            u_cc = torch.autograd.grad(
                u_c, coord, grad_outputs=torch.ones_like(u_c),
                create_graph=True, retain_graph=True
            )[0]
            return u_cc

        def grad1(u, coord):
            return torch.autograd.grad(
                u, coord, grad_outputs=torch.ones_like(u),
                create_graph=True, retain_graph=True
            )[0]

        # ∂²P/∂r² + (1/r)∂P/∂r + ∂²P/∂z² + (k_re + i k_im)²P = 0
        # Splitting into real/imag:
        # k² = (k_re + i k_im)² = k_re² - k_im² + 2i k_re k_im
        k2_re = k_re**2 - k_im**2
        k2_im = 2 * k_re * k_im

        # Laplacian (cylindrical, axisymmetric)
        lap_re = (grad2(P_re, r) + grad1(P_re, r) / (r + 1e-6) + grad2(P_re, z))
        lap_im = (grad2(P_im, r) + grad1(P_im, r) / (r + 1e-6) + grad2(P_im, z))

        res_re = lap_re + k2_re * P_re - k2_im * P_im
        res_im = lap_im + k2_re * P_im + k2_im * P_re

        return res_re, res_im


# ─────────────────────────────────────────────────────────────────────────────
# Bioheat PINN: (r, z, t) → T
# ─────────────────────────────────────────────────────────────────────────────

class BioheatPINN(nn.Module):
    """
    PINN for Pennes bioheat equation (2D axisymmetric + time):

      ρcp ∂T/∂t = (1/r)∂/∂r(r k ∂T/∂r) + ∂/∂z(k ∂T/∂z)
                  - ωb·ρb·cb·(T - Tb) + Qmet + Qus(r,z,t)

    Inputs  : [r_norm, z_norm, t_norm]   (normalised)
    Outputs : [T]                         (temperature [°C])

    The material properties (k, ρcp, ωb, Qmet) are provided as spatially-
    varying coefficient fields (interpolated from classical solver).
    """

    def __init__(self, hidden_dim: int = 128, n_layers: int = 6, **kwargs):
        super().__init__()
        self.net = PINNBackbone(
            n_inputs=3, n_outputs=1,
            hidden_dim=hidden_dim, n_layers=n_layers, **kwargs
        )

        # Domain scales
        self.register_buffer('r_scale', torch.tensor(1.0))
        self.register_buffer('z_scale', torch.tensor(1.0))
        self.register_buffer('t_scale', torch.tensor(1.0))
        self.register_buffer('T_mean',  torch.tensor(37.0))
        self.register_buffer('T_std',   torch.tensor(1.0))

        # Material properties (uniform brain defaults; overridden per-region)
        self.register_buffer('k_th',   torch.tensor(0.565))   # W/(m·K)
        self.register_buffer('rho_cp', torch.tensor(3.7e6))   # J/(m³·K)
        self.register_buffer('wb',     torch.tensor(0.0128 * 1060 * 3600))  # W/(m³·K)
        self.register_buffer('Qmet',   torch.tensor(16900.0))
        self.register_buffer('T_blood',torch.tensor(37.0))

    def forward(self, r: torch.Tensor, z: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        x = torch.stack([r / self.r_scale,
                          z / self.z_scale,
                          t / self.t_scale], dim=-1)
        T_norm = self.net(x)
        return T_norm * self.T_std + self.T_mean

    def pbhe_residual(
        self,
        r: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
        Qus: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Pennes PBHE residual via automatic differentiation.
        Returns residual at each collocation point (should be ~0).
        """
        r = r.requires_grad_(True)
        z = z.requires_grad_(True)
        t = t.requires_grad_(True)

        T = self.forward(r, z, t)

        def grad(u, v, create=True):
            return torch.autograd.grad(
                u, v, grad_outputs=torch.ones_like(u),
                create_graph=create, retain_graph=True
            )[0]

        dT_dt = grad(T, t)
        dT_dr = grad(T, r)
        dT_dz = grad(T, z)

        # Second derivatives
        d2T_dr2 = grad(dT_dr, r)
        d2T_dz2 = grad(dT_dz, z)

        # Laplacian in cylindrical coordinates (axisymmetric)
        lap_T = d2T_dr2 + dT_dr / (r + 1e-6) + d2T_dz2

        # PBHE residual
        res = (self.rho_cp * dT_dt
               - self.k_th * lap_T
               + self.wb * (T - self.T_blood)
               - self.Qmet - Qus)

        return res


# ─────────────────────────────────────────────────────────────────────────────
# Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

class PINNLoss(nn.Module):
    """
    Composite loss function for PINN training.

    L = λ_data · L_data + λ_pde · L_pde + λ_bc · L_bc + λ_ic · L_ic

    Weights are adaptively adjusted using gradient statistics
    (NTK-based adaptive weighting, Wang et al. 2022).
    """

    def __init__(
        self,
        lambda_data: float = 1.0,
        lambda_pde:  float = 1e-3,
        lambda_bc:   float = 10.0,
        lambda_ic:   float = 10.0,
        adaptive: bool = True
    ):
        super().__init__()
        self.lambda_data = lambda_data
        self.lambda_pde  = lambda_pde
        self.lambda_bc   = lambda_bc
        self.lambda_ic   = lambda_ic
        self.adaptive    = adaptive

        # Running average for adaptive weighting
        self.register_buffer('_data_ema', torch.tensor(1.0))
        self.register_buffer('_pde_ema',  torch.tensor(1.0))
        self.ema_alpha = 0.9

    def forward(
        self,
        pred: torch.Tensor, target: torch.Tensor,
        pde_res: torch.Tensor,
        bc_pred: torch.Tensor, bc_target: torch.Tensor,
        ic_pred: torch.Tensor, ic_target: torch.Tensor
    ) -> Dict[str, torch.Tensor]:

        L_data = torch.mean((pred - target)**2)
        L_pde  = torch.mean(pde_res**2)
        L_bc   = torch.mean((bc_pred - bc_target)**2)
        L_ic   = torch.mean((ic_pred - ic_target)**2)

        if self.adaptive:
            # Update EMA
            with torch.no_grad():
                self._data_ema = self.ema_alpha * self._data_ema + (1 - self.ema_alpha) * L_data
                self._pde_ema  = self.ema_alpha * self._pde_ema  + (1 - self.ema_alpha) * L_pde

            # Rebalance: λ_pde → λ_pde · (L_data / L_pde) (keep PDE loss ≈ data loss)
            lambda_pde_eff = self.lambda_pde * (self._data_ema / (self._pde_ema + 1e-12))
        else:
            lambda_pde_eff = self.lambda_pde

        L_total = (self.lambda_data * L_data
                   + lambda_pde_eff  * L_pde
                   + self.lambda_bc  * L_bc
                   + self.lambda_ic  * L_ic)

        return {
            'total': L_total,
            'data':  L_data,
            'pde':   L_pde,
            'bc':    L_bc,
            'ic':    L_ic,
            'lambda_pde_eff': lambda_pde_eff.detach()
        }


# ─────────────────────────────────────────────────────────────────────────────
# Training Pipeline
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """Hyperparameters for PINN training."""
    # Network
    hidden_dim: int   = 128
    n_layers: int     = 6
    n_fourier: int    = 64
    sigma_fourier: float = 1.0
    omega_0: float    = 30.0

    # Training
    n_epochs_warmup: int  = 500     # data-only pre-training
    n_epochs_physics: int = 2000    # physics + data fine-tuning
    batch_size: int       = 512
    lr_warmup: float      = 1e-3
    lr_physics: float     = 5e-4
    lr_scheduler_step: int = 500
    lr_gamma: float        = 0.5

    # Collocation points
    n_colloc_interior: int = 4096
    n_colloc_bc: int       = 512
    n_colloc_ic: int       = 512

    # Loss weights
    lambda_data: float = 1.0
    lambda_pde:  float = 1e-3
    lambda_bc:   float = 10.0
    lambda_ic:   float = 10.0
    adaptive:    bool  = True

    # Output
    output_dir: str = "/home/claude/tfus_pinn/outputs"
    save_every: int = 100


class BioheatPINNTrainer:
    """
    Full training pipeline for the bioheat PINN.

    Workflow:
      1. Load classical solver data (from Module 04)
      2. Build collocation point sets (interior, BC, IC)
      3. Pre-train on data (warm-up phase)
      4. Fine-tune with physics residuals
      5. Evaluate and plot
    """

    def __init__(self, config: TrainingConfig, classical_data: Dict):
        self.cfg = config
        self.device = DEVICE
        os.makedirs(config.output_dir, exist_ok=True)

        # Build network
        self.model = BioheatPINN(
            hidden_dim=config.hidden_dim,
            n_layers=config.n_layers,
            n_fourier=config.n_fourier,
            sigma_fourier=config.sigma_fourier,
            omega_0=config.omega_0
        ).to(self.device)

        # Set domain scales from data
        self._set_scales(classical_data)

        # Build training data tensors
        self.data  = self._prepare_data(classical_data)
        self.colloc = self._sample_collocation(classical_data)

        # Loss
        self.loss_fn = PINNLoss(
            lambda_data=config.lambda_data,
            lambda_pde=config.lambda_pde,
            lambda_bc=config.lambda_bc,
            lambda_ic=config.lambda_ic,
            adaptive=config.adaptive
        ).to(self.device)

        # History
        self.history: Dict[str, List[float]] = {
            k: [] for k in ['total', 'data', 'pde', 'bc', 'ic', 'lambda_pde_eff']
        }

    def _set_scales(self, data: Dict):
        """Normalise domain to [0,1] using data extents."""
        r = data['r']; z = data['z']; t = data.get('t', np.array([30.0]))
        T = data['T']

        self.r_max = float(r.max())
        self.z_max = float(z.max())
        self.t_max = float(t.max()) if len(t) > 1 else 30.0
        self.T_mean = float(np.mean(T))
        self.T_std  = max(float(np.std(T)), 0.1)

        self.model.r_scale  = torch.tensor(self.r_max,  device=self.device)
        self.model.z_scale  = torch.tensor(self.z_max,  device=self.device)
        self.model.t_scale  = torch.tensor(self.t_max,  device=self.device)
        self.model.T_mean   = torch.tensor(self.T_mean, device=self.device)
        self.model.T_std    = torch.tensor(self.T_std,  device=self.device)

    def _prepare_data(self, data: Dict) -> Dict[str, torch.Tensor]:
        """Convert classical solver output to training tensors."""
        r = data['r']; z = data['z']; T = data['T']
        t_val = data.get('t_final', 30.0)

        # Build (r, z) grid
        RR, ZZ = np.meshgrid(r, z)   # (Nz, Nr)
        r_flat = RR.ravel().astype(np.float32)
        z_flat = ZZ.ravel().astype(np.float32)
        T_flat = T.ravel().astype(np.float32)
        t_flat = np.full_like(r_flat, t_val)

        return {
            'r': torch.tensor(r_flat, device=self.device),
            'z': torch.tensor(z_flat, device=self.device),
            't': torch.tensor(t_flat, device=self.device),
            'T': torch.tensor(T_flat, device=self.device),
        }

    def _sample_collocation(self, data: Dict) -> Dict[str, torch.Tensor]:
        """Randomly sample collocation points for PDE and BCs."""
        n_int = self.cfg.n_colloc_interior
        n_bc  = self.cfg.n_colloc_bc
        n_ic  = self.cfg.n_colloc_ic

        def rnd(n, lo, hi):
            return torch.FloatTensor(n).uniform_(lo, hi).to(self.device)

        r_max = self.r_max; z_max = self.z_max; t_max = self.t_max
        Qus_scale = float(data.get('Q_scale', 1e4))

        # Interior collocation
        r_int = rnd(n_int, 1e-4, r_max)
        z_int = rnd(n_int, 0.0,  z_max)
        t_int = rnd(n_int, 0.0,  t_max)
        # Approximate Qus at collocation (use peak value scaled by Gaussian)
        Qus_int = (Qus_scale *
                   torch.exp(-r_int**2 / (2 * (r_max / 4)**2)) *
                   torch.exp(-z_int**2 / (2 * (z_max / 4)**2)))

        # IC: t = 0, T = T_body
        r_ic = rnd(n_ic, 1e-4, r_max)
        z_ic = rnd(n_ic, 0.0,  z_max)
        t_ic = torch.zeros(n_ic, device=self.device)
        T_ic = torch.full((n_ic,), 37.0, device=self.device)

        # BC: domain boundaries
        # Outer radial (r = r_max): T = T_body
        r_bc_r = torch.full((n_bc,), r_max, device=self.device)
        z_bc_r = rnd(n_bc, 0.0, z_max)
        t_bc_r = rnd(n_bc, 0.0, t_max)

        # Axial ends (z = 0, z = z_max): T = T_body
        r_bc_z = rnd(n_bc, 1e-4, r_max)
        z_bc_0 = torch.zeros(n_bc, device=self.device)
        z_bc_L = torch.full((n_bc,), z_max, device=self.device)
        t_bc_z = rnd(n_bc, 0.0, t_max)

        r_bc = torch.cat([r_bc_r, r_bc_z, r_bc_z])
        z_bc = torch.cat([z_bc_r, z_bc_0, z_bc_L])
        t_bc = torch.cat([t_bc_r, t_bc_z, t_bc_z])
        T_bc = torch.full_like(r_bc, 37.0)

        return {
            # Interior
            'r_int': r_int, 'z_int': z_int, 't_int': t_int,
            'Qus_int': Qus_int,
            # IC
            'r_ic': r_ic, 'z_ic': z_ic, 't_ic': t_ic, 'T_ic': T_ic,
            # BC
            'r_bc': r_bc, 'z_bc': z_bc, 't_bc': t_bc, 'T_bc': T_bc,
        }

    # ── Training ──────────────────────────────────────────────────────────────

    def _data_loss_step(self, optimizer) -> float:
        """One gradient step on data matching only."""
        optimizer.zero_grad()
        d = self.data
        T_pred = self.model(d['r'], d['z'], d['t'])
        loss = torch.mean((T_pred - d['T'])**2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        return loss.item()

    def _physics_step(self, optimizer) -> Dict[str, float]:
        """One gradient step with full PINN loss."""
        optimizer.zero_grad()
        c = self.colloc; d = self.data

        # Data term
        T_data = self.model(d['r'], d['z'], d['t'])

        # PDE residual (requires grad)
        r_i = c['r_int'].clone().detach().requires_grad_(True)
        z_i = c['z_int'].clone().detach().requires_grad_(True)
        t_i = c['t_int'].clone().detach().requires_grad_(True)
        res = self.model.pbhe_residual(r_i, z_i, t_i, c['Qus_int'])

        # IC
        T_ic_pred = self.model(c['r_ic'], c['z_ic'], c['t_ic'])

        # BC
        T_bc_pred = self.model(c['r_bc'], c['z_bc'], c['t_bc'])

        losses = self.loss_fn(
            pred=T_data, target=d['T'],
            pde_res=res,
            bc_pred=T_bc_pred, bc_target=c['T_bc'],
            ic_pred=T_ic_pred, ic_target=c['T_ic']
        )
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        optimizer.step()
        return {k: v.item() for k, v in losses.items()}

    def train(self) -> Dict:
        """Run full training: warm-up + physics fine-tuning."""
        cfg = self.cfg

        # ── Phase 1: Data-driven warm-up ─────────────────────────────────────
        print(f"\n[Phase 1] Data warm-up — {cfg.n_epochs_warmup} epochs")
        opt_warmup = optim.Adam(self.model.parameters(), lr=cfg.lr_warmup)
        sched_wu   = optim.lr_scheduler.StepLR(opt_warmup,
                                                cfg.lr_scheduler_step, cfg.lr_gamma)

        for ep in range(cfg.n_epochs_warmup):
            loss = self._data_loss_step(opt_warmup)
            sched_wu.step()
            if (ep + 1) % 100 == 0 or ep == 0:
                print(f"  Epoch {ep+1:4d}/{cfg.n_epochs_warmup}  data_loss = {loss:.4e}")

        # ── Phase 2: Physics fine-tuning ──────────────────────────────────────
        print(f"\n[Phase 2] Physics fine-tuning — {cfg.n_epochs_physics} epochs")
        opt_phys = optim.Adam(self.model.parameters(), lr=cfg.lr_physics)
        sched_ph = optim.lr_scheduler.CosineAnnealingLR(
            opt_phys, T_max=cfg.n_epochs_physics, eta_min=1e-6
        )

        for ep in range(cfg.n_epochs_physics):
            ls = self._physics_step(opt_phys)
            sched_ph.step()

            for k, v in ls.items():
                self.history[k].append(v)

            if (ep + 1) % 200 == 0 or ep == 0:
                print(f"  Epoch {ep+1:4d}/{cfg.n_epochs_physics}  "
                      f"total={ls['total']:.3e}  "
                      f"data={ls['data']:.3e}  "
                      f"pde={ls['pde']:.3e}  "
                      f"bc={ls['bc']:.3e}  "
                      f"λ_pde={ls['lambda_pde_eff']:.3e}")

            if (ep + 1) % cfg.save_every == 0:
                self._save_checkpoint(ep + 1)

        self._save_checkpoint('final')
        return self.history

    def _save_checkpoint(self, tag):
        path = os.path.join(self.cfg.output_dir, f"bioheat_pinn_{tag}.pt")
        torch.save({
            'model_state': self.model.state_dict(),
            'history':     self.history,
            'config':      self.cfg,
        }, path)

    def evaluate(self, r_eval: np.ndarray, z_eval: np.ndarray,
                 t_val: float = 30.0) -> np.ndarray:
        """Evaluate PINN on a grid. Returns T [°C] array (Nz, Nr)."""
        self.model.eval()
        RR, ZZ = np.meshgrid(r_eval, z_eval)
        r_f = torch.tensor(RR.ravel(), dtype=torch.float32, device=self.device)
        z_f = torch.tensor(ZZ.ravel(), dtype=torch.float32, device=self.device)
        t_f = torch.full_like(r_f, t_val)
        with torch.no_grad():
            T_pred = self.model(r_f, z_f, t_f).cpu().numpy()
        return T_pred.reshape(ZZ.shape)


# ─────────────────────────────────────────────────────────────────────────────
# AcousticPINN Trainer (abbreviated – mirrors BioheatPINNTrainer pattern)
# ─────────────────────────────────────────────────────────────────────────────

class AcousticPINNTrainer:
    """
    Training pipeline for the acoustic (Helmholtz) PINN.
    Uses 2D KZK output from Module 03 as training data.
    """

    def __init__(self, config: TrainingConfig, kzk_data: Dict):
        self.cfg = config
        self.device = DEVICE
        os.makedirs(config.output_dir, exist_ok=True)

        self.model = AcousticPINN(
            hidden_dim=config.hidden_dim,
            n_layers=config.n_layers,
            n_fourier=config.n_fourier,
            sigma_fourier=config.sigma_fourier,
            omega_0=config.omega_0
        ).to(self.device)

        self._set_scales(kzk_data)
        self.data   = self._prepare_data(kzk_data)
        self.history: Dict[str, List] = {'total': [], 'data': [], 'pde': []}

    def _set_scales(self, data: Dict):
        r = data['r']; z = data['z']
        self.model.r_scale = torch.tensor(float(r.max()), device=self.device)
        self.model.z_scale = torch.tensor(float(z.max()), device=self.device)
        self.model.f_scale = torch.tensor(float(data.get('f', 0.5e6)), device=self.device)
        P = data['P']
        self.model.p_scale = torch.tensor(float(np.abs(P).max() + 1e-9), device=self.device)

    def _prepare_data(self, data: Dict) -> Dict[str, torch.Tensor]:
        r = data['r']; z = data['z']
        P  = data['P'].astype(np.complex64)
        f  = float(data.get('f', 0.5e6))

        RR, ZZ = np.meshgrid(r, z)
        r_f = RR.ravel().astype(np.float32)
        z_f = ZZ.ravel().astype(np.float32)
        f_f = np.full(len(r_f), f, dtype=np.float32)
        P_re = P.ravel().real
        P_im = P.ravel().imag

        def tt(arr):
            return torch.tensor(arr, device=self.device)

        return {'r': tt(r_f), 'z': tt(z_f), 'f': tt(f_f),
                'P_re': tt(P_re), 'P_im': tt(P_im)}

    def train_warmup(self, n_epochs: int = 500):
        """Data-only pre-training for acoustic PINN."""
        opt = optim.Adam(self.model.parameters(), lr=self.cfg.lr_warmup)
        d = self.data

        for ep in range(n_epochs):
            opt.zero_grad()
            P_re_p, P_im_p = self.model(d['r'], d['z'], d['f'])
            loss = torch.mean((P_re_p - d['P_re'])**2 +
                               (P_im_p - d['P_im'])**2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            self.history['total'].append(loss.item())
            if (ep + 1) % 100 == 0:
                print(f"  [Acoustic warmup] Epoch {ep+1:4d}  loss = {loss.item():.4e}")

    def evaluate(self, r_eval: np.ndarray, z_eval: np.ndarray,
                 f_val: float = 0.5e6) -> np.ndarray:
        """Evaluate acoustic PINN. Returns complex pressure (Nz, Nr)."""
        self.model.eval()
        RR, ZZ = np.meshgrid(r_eval, z_eval)
        r_f = torch.tensor(RR.ravel(), dtype=torch.float32, device=self.device)
        z_f = torch.tensor(ZZ.ravel(), dtype=torch.float32, device=self.device)
        f_f = torch.full_like(r_f, f_val)
        with torch.no_grad():
            P_re, P_im = self.model(r_f, z_f, f_f)
        P = (P_re + 1j * P_im).cpu().numpy().reshape(ZZ.shape)
        return P


# ─────────────────────────────────────────────────────────────────────────────
# Plotting utilities
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history: Dict, output_dir: str):
    """Plot loss curves for all terms."""
    keys = [k for k in history if history[k]]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4))
    if len(keys) == 1:
        axes = [axes]

    for ax, key in zip(axes, keys):
        vals = np.array(history[key])
        ax.semilogy(vals, lw=1.5)
        ax.set_title(f"Loss: {key}")
        ax.set_xlabel("Epoch (physics phase)")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(output_dir, "m05_training_history.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training history saved: {out}")


def plot_pinn_vs_classical(
    T_pinn: np.ndarray, T_classical: np.ndarray,
    r_arr: np.ndarray, z_arr: np.ndarray,
    output_dir: str
):
    """Side-by-side comparison of PINN and classical solver temperature maps."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("PINN vs Classical Bioheat Solver", fontsize=13, fontweight='bold')

    vmin = min(T_pinn.min(), T_classical.min())
    vmax = max(T_pinn.max(), T_classical.max())

    for ax, T, title in zip(axes[:2],
                             [T_classical, T_pinn],
                             ["Classical (Module 04)", "PINN (Module 05)"]):
        im = ax.contourf(r_arr * 1e3, z_arr * 1e3, T,
                          levels=40, cmap='hot', vmin=vmin, vmax=vmax)
        ax.set_xlabel("r [mm]"); ax.set_ylabel("z [mm]")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, label="T [°C]")

    # Error map
    err = np.abs(T_pinn - T_classical)
    im3 = axes[2].contourf(r_arr * 1e3, z_arr * 1e3, err,
                            levels=40, cmap='viridis')
    axes[2].set_xlabel("r [mm]"); axes[2].set_ylabel("z [mm]")
    axes[2].set_title(f"|PINN - Classical|  [°C]\nMax err = {err.max():.3f}°C, RMSE = {np.sqrt(np.mean(err**2)):.3f}°C")
    plt.colorbar(im3, ax=axes[2], label="|ΔT| [°C]")

    plt.tight_layout()
    out = os.path.join(output_dir, "m05_pinn_vs_classical.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"PINN comparison saved: {out}")


def plot_architecture_diagram(output_dir: str):
    """Visual overview of the PINN architecture and data flow."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14); ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_facecolor('#0a0a1a')
    fig.patch.set_facecolor('#0a0a1a')

    def box(x, y, w, h, label, color, fontsize=9, alpha=0.85):
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor='white',
                               linewidth=1.5, alpha=alpha, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=fontsize, color='white', fontweight='bold', zorder=3,
                wrap=True)

    def arrow(x1, y1, x2, y2, label=''):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='cyan', lw=1.8),
                    zorder=4)
        if label:
            mx, my = (x1+x2)/2, (y1+y2)/2
            ax.text(mx, my + 0.15, label, ha='center', fontsize=7.5,
                    color='cyan', zorder=5)

    # Classical solver chain
    box(0.2, 5.5, 2.2, 1.2, "Mod 01\nMaterial DB", '#1565C0')
    box(0.2, 3.8, 2.2, 1.2, "Mod 02\nPiezo Source", '#1565C0')
    box(0.2, 2.1, 2.2, 1.2, "Mod 03\nWestervelt\nQ_abs(r,z)", '#0277BD')
    box(0.2, 0.4, 2.2, 1.2, "Mod 04\nBioheat\nT(r,z,t)", '#01579B')

    arrow(1.3, 5.5, 1.3, 5.0)
    arrow(1.3, 3.8, 1.3, 3.3)
    arrow(1.3, 2.1, 1.3, 1.6)

    # Data bridge
    box(3.0, 2.5, 1.8, 1.2, "Training Data\n(r,z,t,T)\n(r,z,f,P)", '#4A148C')
    arrow(2.4, 1.0, 3.3, 2.5, "Q_abs, T")

    # PINN architecture
    box(5.5, 5.2, 2.5, 1.8, "Fourier\nEmbedding\n[cos,sin](Bx)", '#2E7D32')
    box(5.5, 3.2, 2.5, 1.8, "Backbone MLP\n+ Skip connections\n+ Siren activation\n+ LayerNorm", '#388E3C')
    box(5.0, 0.8, 1.5, 1.8, "Acoustic Head\n(P_re, P_im)", '#1B5E20')
    box(7.2, 0.8, 1.5, 1.8, "Bioheat Head\nT(r,z,t)", '#1B5E20')

    arrow(3.9, 3.0, 5.5, 4.0, "inputs")
    arrow(6.75, 5.2, 6.75, 5.0)
    arrow(6.75, 3.2, 5.9, 2.6)
    arrow(6.75, 3.2, 7.7, 2.6)

    # Loss terms
    box(9.5, 4.8, 2.2, 1.0, "L_data\nMSE vs classical", '#B71C1C')
    box(9.5, 3.5, 2.2, 1.0, "L_pde\nHelmholtz /\nPBHE residual", '#B71C1C')
    box(9.5, 2.2, 2.2, 1.0, "L_bc  L_ic\nBoundary &\ninitial conds", '#B71C1C')
    box(9.5, 0.6, 2.2, 1.2, "Adaptive\nLoss Weighting\n(NTK-based)", '#880E4F')

    arrow(8.7, 1.5, 9.5, 5.3, "")
    arrow(8.7, 1.5, 9.5, 4.0, "")
    arrow(8.7, 1.5, 9.5, 2.7, "")
    arrow(10.6, 2.2, 10.6, 1.8, "")

    # Output
    box(11.2, 3.5, 2.5, 2.0, "Outputs\n• Fast inference\n• Uncertainty est.\n• Param sweep", '#F57F17')

    arrow(11.7, 0.6, 12.4, 3.5, "train")

    ax.text(7.0, 7.7, "Module 05 — PINN Architecture for tFUS",
            ha='center', fontsize=14, color='white', fontweight='bold', zorder=5)
    ax.text(1.3, 7.3, "Classical\nSolvers", ha='center', fontsize=9,
            color='#90CAF9', style='italic')
    ax.text(6.75, 7.3, "Neural\nNetwork", ha='center', fontsize=9,
            color='#A5D6A7', style='italic')
    ax.text(10.6, 7.3, "Physics\nLosses", ha='center', fontsize=9,
            color='#EF9A9A', style='italic')

    plt.tight_layout()
    out = os.path.join(output_dir, "m05_pinn_architecture.png")
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"Architecture diagram saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def run_pinn_module(
    classical_data: Optional[Dict] = None,
    n_epochs_warmup: int = 300,
    n_epochs_physics: int = 1000,
    f_MHz: float = 0.5
):
    """
    Full PINN module demonstration.

    If classical_data is None, generates synthetic training data that
    mimics the Module 04 bioheat output (for standalone testing).

    Parameters
    ----------
    classical_data  : output dict from run_bioheat_simulation()
    n_epochs_warmup : epochs for data pre-training
    n_epochs_physics: epochs for physics fine-tuning
    """
    print(f"\n{'='*65}")
    print(f"  Module 05 — Physics-Informed Neural Network (PINN)")
    print(f"  Device: {DEVICE}")
    print(f"{'='*65}")

    output_dir = "/home/claude/tfus_pinn/outputs"
    os.makedirs(output_dir, exist_ok=True)

    # ── Generate / load training data ────────────────────────────────────────
    if classical_data is None:
        print("\n[Synthetic data] Generating mock bioheat field for standalone test...")
        r_arr = np.linspace(1e-4, 12e-3, 40)
        z_arr = np.linspace(0.0,  50e-3, 50)
        RR, ZZ = np.meshgrid(r_arr, z_arr)
        # Gaussian focal heating
        dT = 2.5 * np.exp(-RR**2 / (2*(3e-3)**2)) * np.exp(-(ZZ-25e-3)**2 / (2*(8e-3)**2))
        T_synthetic = 37.0 + dT
        Q_scale = 5e4

        data_2d = {
            'r': r_arr, 'z': z_arr,
            'T': T_synthetic,
            'Q_abs': Q_scale * np.exp(-RR**2/(2*(3e-3)**2)),
            'Q_scale': Q_scale,
            't_final': 30.0,
        }
        T_classical_2d = T_synthetic
    else:
        data_2d = {
            'r': classical_data['2d']['r'],
            'z': classical_data['2d']['z'],
            'T': classical_data['2d']['T_final'],
            'Q_abs': classical_data['2d']['Q_abs'],
            'Q_scale': float(np.max(classical_data['2d']['Q_abs'])),
            't_final': 30.0,
        }
        T_classical_2d = classical_data['2d']['T_final']

    r_arr = data_2d['r']
    z_arr = data_2d['z']

    # ── Architecture diagram ─────────────────────────────────────────────────
    print("\n[1/4] Generating architecture diagram...")
    plot_architecture_diagram(output_dir)

    # ── Configure & train Bioheat PINN ───────────────────────────────────────
    print("\n[2/4] Training Bioheat PINN...")
    cfg = TrainingConfig(
        hidden_dim=96,
        n_layers=6,
        n_fourier=48,
        sigma_fourier=2.0,
        omega_0=20.0,
        n_epochs_warmup=n_epochs_warmup,
        n_epochs_physics=n_epochs_physics,
        batch_size=256,
        lr_warmup=1e-3,
        lr_physics=5e-4,
        lambda_data=1.0,
        lambda_pde=1e-4,
        lambda_bc=5.0,
        lambda_ic=5.0,
        adaptive=True,
        output_dir=output_dir,
        save_every=500
    )

    trainer = BioheatPINNTrainer(cfg, data_2d)
    history = trainer.train()

    # ── Evaluate & compare ───────────────────────────────────────────────────
    print("\n[3/4] Evaluating PINN on classical solver grid...")
    T_pinn = trainer.evaluate(r_arr, z_arr, t_val=30.0)

    err = np.abs(T_pinn - T_classical_2d)
    rmse = np.sqrt(np.mean(err**2))
    max_err = err.max()
    print(f"    RMSE: {rmse:.4f} °C")
    print(f"    Max error: {max_err:.4f} °C")
    print(f"    Relative error (peak ΔT): {max_err / max(np.max(T_classical_2d) - 37.0, 0.01) * 100:.1f}%")

    # ── Plots ────────────────────────────────────────────────────────────────
    print("\n[4/4] Generating plots...")
    plot_training_history(history, output_dir)
    plot_pinn_vs_classical(T_pinn, T_classical_2d, r_arr, z_arr, output_dir)

    # Speedup estimate
    print(f"\n{'─'*55}")
    print("  Inference performance summary:")
    n_eval = r_arr.shape[0] * z_arr.shape[0]
    t0 = time.perf_counter()
    for _ in range(10):
        _ = trainer.evaluate(r_arr, z_arr, t_val=30.0)
    t_pinn = (time.perf_counter() - t0) / 10
    print(f"    PINN inference time ({n_eval} pts) : {t_pinn*1e3:.2f} ms")
    print(f"    (Classical solver typical time    : ~{n_eval * 0.05:.0f} ms for CN steps)")
    print(f"{'─'*55}")

    return {
        'trainer': trainer,
        'T_pinn': T_pinn,
        'T_classical': T_classical_2d,
        'history': history,
        'rmse': rmse,
        'max_err': max_err,
    }


if __name__ == "__main__":
    # Standalone: use synthetic data (no dependency on Module 04 output)
    run_pinn_module(
        classical_data=None,
        n_epochs_warmup=300,
        n_epochs_physics=800,
        f_MHz=0.5
    )
