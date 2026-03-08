"""
Rayleigh-Plesset Physics-Informed Neural Network (PINN)
========================================================
Implements a PINN to solve the Rayleigh-Plesset equation for cavitation
bubble dynamics in centrifugal pumps.

NON-DIMENSIONALIZED FORMULATION:
  The network predicts R(t) = R0 * (1 + neural_net(t/T_END)).
  PDE residuals are normalized by characteristic pressure scale.
  IC losses are normalized by R0 for O(1) magnitude.

Governing PDE (dimensional):
  R*R'' + (3/2)*(R')^2 = (P_v - P_inf(t))/rho_l - 4*mu_l*R'/(rho_l*R) - 2*S/(rho_l*R)

Author: Auto-generated for research paper
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import qmc

# ==============================================================================
# Reproducibility
# ==============================================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ==============================================================================
# Physical Constants (SI Units)
# ==============================================================================
P_V = 2338.0          # Vapor pressure [Pa] at 20°C water
RHO_L = 998.0         # Liquid density [kg/m³]
MU_L = 0.001          # Dynamic viscosity [Pa·s]
S_TENSION = 0.0728    # Surface tension [N/m]
P0 = 101325.0         # Reference far-field pressure [Pa]
OMEGA = 2 * np.pi * 50  # Angular frequency [rad/s]

# Default scenario parameters
DEFAULT_A = 5000.0    # Pressure amplitude [Pa]
DEFAULT_R0 = 1e-4     # Initial bubble radius [m]
T_END = 0.1           # Time domain end [s]
GAMMA = 1.4           # Polytropic exponent (air)

# Gas pressure at equilibrium: chosen so bubble starts in static equilibrium
# At equilibrium: P_gas0 + P_V = P0 + 2*S/R0
# => P_gas0 = P0 - P_V + 2*S/R0
DEFAULT_P_GAS0 = P0 - P_V + 2 * S_TENSION / DEFAULT_R0  # ≈ 100443 Pa

# Cavitation detection
SIGMA_CRITICAL = 1.5  # Pump-specific cavitation number threshold
V_REF = 10.0          # Reference flow velocity [m/s] for sigma calculation


# ==============================================================================
# Analytical (Numerical Reference) Solution via scipy
# ==============================================================================
def solve_rayleigh_plesset_analytical(R0=DEFAULT_R0, A=DEFAULT_A,
                                       t_span=(0, T_END), n_points=2000):
    """
    Solve the extended Rayleigh-Plesset equation with gas pressure term.

    R*R'' + (3/2)*(R')^2 = [P_V + P_gas0*(R0/R)^(3*gamma) - P_inf(t)] / rho_l
                           - 4*mu*R'/(rho*R) - 2*S/(rho*R)

    The gas term P_gas0*(R0/R)^(3*gamma) stabilizes the bubble so it oscillates.

    Returns:
        t_sol: time array [s]
        R_sol: bubble radius array [m]
        Rdot_sol: bubble radius velocity array [m/s]
    """
    # Gas pressure at equilibrium for this R0
    P_gas0 = P0 - P_V + 2 * S_TENSION / R0

    def rhs(t, y):
        R, Rdot = y
        R_safe = max(abs(R), R0 * 1e-6)

        P_inf_val = P0 + A * np.sin(OMEGA * t)
        P_gas = P_gas0 * (R0 / R_safe) ** (3 * GAMMA)
        pressure_term = (P_V + P_gas - P_inf_val) / RHO_L
        viscous_term = 4 * MU_L * Rdot / (RHO_L * R_safe)
        surface_term = 2 * S_TENSION / (RHO_L * R_safe)

        Rddot = (pressure_term - viscous_term - surface_term - 1.5 * Rdot**2) / R_safe
        return [Rdot, Rddot]

    y0 = [R0, 0.0]
    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    # Use LSODA for automatic stiff/non-stiff switching; tolerances relaxed
    # for robustness with high-amplitude driving
    sol = solve_ivp(rhs, t_span, y0, method='LSODA', t_eval=t_eval,
                    rtol=1e-8, atol=1e-10, max_step=T_END / n_points)

    if sol.t.size < n_points:
        # Fallback: solve without t_eval and interpolate
        sol2 = solve_ivp(rhs, t_span, y0, method='Radau',
                         rtol=1e-6, atol=1e-8, max_step=T_END / 1000)
        if sol2.t.size > 1:
            from scipy.interpolate import interp1d
            R_interp = interp1d(sol2.t, sol2.y[0], kind='cubic', fill_value='extrapolate')
            Rdot_interp = interp1d(sol2.t, sol2.y[1], kind='cubic', fill_value='extrapolate')
            return t_eval, R_interp(t_eval), Rdot_interp(t_eval)

    return sol.t, sol.y[0], sol.y[1]


# ==============================================================================
# PINN Network Architecture (with built-in scaling)
# ==============================================================================
class RayleighPlessetPINN(nn.Module):
    """
    Physics-Informed Neural Network for the Rayleigh-Plesset equation.

    Input:  t in physical units [seconds]
    Output: R(t) in physical units [meters]

    Internal parameterization:
        R(t) = R0 * (1 + net(features(t)))
    where features = [τ, sin(ωt), cos(ωt), sin(2ωt), cos(2ωt), sin(3ωt), cos(3ωt)]
    Fourier features overcome spectral bias for oscillatory solutions.
    """

    def __init__(self, n_hidden=5, n_neurons=64, R0=DEFAULT_R0, t_end=T_END,
                 n_fourier=3):
        super().__init__()
        self.R0 = R0
        self.t_end = t_end
        self.n_fourier = n_fourier

        # Input: τ + 2*n_fourier Fourier features
        input_dim = 1 + 2 * n_fourier

        layers = []
        layers.append(nn.Linear(input_dim, n_neurons))
        layers.append(nn.Tanh())
        for _ in range(n_hidden - 1):
            layers.append(nn.Linear(n_neurons, n_neurons))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(n_neurons, 1))
        self.network = nn.Sequential(*layers)

        # Xavier initialization
        self._init_weights()

    def _init_weights(self):
        for m in self.network:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t):
        """
        Forward pass: t → R(t).
        t: physical time [s], shape [N, 1]
        returns: R [m], shape [N, 1]
        """
        tau = t / self.t_end  # Normalize to [0, 1]
        omega_t = OMEGA * t   # ω·t for Fourier features
        features = [tau]
        for k in range(1, self.n_fourier + 1):
            features.append(torch.sin(k * omega_t))
            features.append(torch.cos(k * omega_t))
        x = torch.cat(features, dim=-1)
        delta = self.network(x)
        R = self.R0 * (1.0 + delta)
        return R


# ==============================================================================
# Collocation Point Generation
# ==============================================================================
def generate_collocation_points(n_col=1000, n_boundary=50, t_end=T_END):
    """
    Generate collocation points using Latin Hypercube Sampling in physical units.
    Additional points near t=0 for boundary refinement.

    Returns:
        t_col: tensor [N, 1] in seconds
    """
    sampler = qmc.LatinHypercube(d=1, seed=SEED)
    lhs_points = sampler.random(n=n_col) * t_end

    sampler_bnd = qmc.LatinHypercube(d=1, seed=SEED + 1)
    boundary_points = sampler_bnd.random(n=n_boundary) * (t_end * 0.05)

    all_points = np.concatenate([lhs_points, boundary_points], axis=0)
    all_points = np.sort(all_points, axis=0)

    return torch.tensor(all_points, dtype=torch.float32, requires_grad=True)


# ==============================================================================
# Loss Functions
# ==============================================================================
def compute_pde_residual(model, t_col, R0=DEFAULT_R0, A=DEFAULT_A):
    """
    Compute normalized Rayleigh-Plesset PDE residual with gas term.

    R*R'' + (3/2)*(R')^2 = [P_V + P_gas0*(R0/R)^(3*gamma) - P_inf(t)] / rho_l
                           - 4*mu*R'/(rho*R) - 2*S/(rho*R)
    """
    # Gas pressure at equilibrium for this R0
    P_gas0 = P0 - P_V + 2 * S_TENSION / R0

    t_col = t_col.requires_grad_(True)
    R = model(t_col)

    # Automatic differentiation for dR/dt and d²R/dt²
    R_t = torch.autograd.grad(R, t_col,
                              grad_outputs=torch.ones_like(R),
                              create_graph=True, retain_graph=True)[0]
    R_tt = torch.autograd.grad(R_t, t_col,
                               grad_outputs=torch.ones_like(R_t),
                               create_graph=True, retain_graph=True)[0]

    # Far-field pressure
    P_inf = P0 + A * torch.sin(OMEGA * t_col)

    # Prevent division by zero
    R_safe = torch.clamp(R, min=R0 * 1e-6)

    # Gas pressure: P_gas0 * (R0/R)^(3*gamma)
    P_gas = P_gas0 * (R0 / R_safe) ** (3 * GAMMA)

    # Rayleigh-Plesset residual with gas term
    lhs = R_safe * R_tt + 1.5 * R_t**2
    rhs = ((P_V + P_gas - P_inf) / RHO_L
           - 4 * MU_L * R_t / (RHO_L * R_safe)
           - 2 * S_TENSION / (RHO_L * R_safe))

    residual = lhs - rhs

    # Normalize by characteristic scale
    char_scale = abs(P0 - P_V) / (RHO_L * R0) + 1e-10
    residual_norm = residual / char_scale

    return residual_norm


def compute_losses(model, t_col, R0=DEFAULT_R0, A=DEFAULT_A,
                   t_data=None, R_data=None):
    """
    Compute all loss components, normalized to ~O(1):
        L_PDE:     MSE of normalized PDE residual
        L_IC1:     ((R(0) - R0) / R0)^2
        L_IC2:     (R'(0) * T_END / R0)^2
        L_physics: Penalty for R < 0
        L_data:    MSE of (R_pred - R_data) / R0 at sparse sensor locations
    """
    # PDE loss
    residual = compute_pde_residual(model, t_col, R0=R0, A=A)
    L_PDE = torch.mean(residual**2)

    # IC1: R(0) = R0
    t0 = torch.zeros(1, 1, dtype=torch.float32, requires_grad=True)
    R_pred_0 = model(t0)
    L_IC1 = ((R_pred_0 - R0) / R0)**2

    # IC2: R'(0) = 0
    R_t_0 = torch.autograd.grad(R_pred_0, t0,
                                 grad_outputs=torch.ones_like(R_pred_0),
                                 create_graph=True)[0]
    # Normalize: multiply by T_END/R0 to make dimensionless
    L_IC2 = (R_t_0 * T_END / R0)**2

    # Physics: R > 0
    R_all = model(t_col)
    L_physics = torch.mean(torch.relu(-R_all / R0)**2)

    # Data loss: sparse sensor measurements
    L_data = torch.tensor(0.0)
    if t_data is not None and R_data is not None:
        R_pred_data = model(t_data)
        L_data = torch.mean(((R_pred_data - R_data) / R0)**2)

    return {
        'L_PDE': L_PDE,
        'L_IC1': L_IC1.squeeze(),
        'L_IC2': L_IC2.squeeze(),
        'L_physics': L_physics,
        'L_data': L_data,
    }


def total_loss(losses, weights):
    """Weighted sum: w1*L_PDE + w2*L_IC1 + w3*L_IC2 + w4*L_physics + w5*L_data."""
    w1, w2, w3, w4, w5 = weights
    return (w1 * losses['L_PDE']
            + w2 * losses['L_IC1']
            + w3 * losses['L_IC2']
            + w4 * losses['L_physics']
            + w5 * losses['L_data'])


def generate_sensor_data(R0=DEFAULT_R0, A=DEFAULT_A, n_sensors=30):
    """
    Generate sparse sensor data from the analytical solution.
    Simulates real-world sensor measurements from the pump.

    Returns:
        t_data: tensor [n_sensors, 1]
        R_data: tensor [n_sensors, 1]
    """
    t_ref, R_ref, _ = solve_rayleigh_plesset_analytical(R0=R0, A=A, n_points=2000)
    # Select evenly-spaced sensor locations (skip t=0 since covered by IC)
    indices = np.linspace(1, len(t_ref) - 1, n_sensors, dtype=int)
    t_sensor = t_ref[indices].reshape(-1, 1)
    R_sensor = R_ref[indices].reshape(-1, 1)
    return (torch.tensor(t_sensor, dtype=torch.float32),
            torch.tensor(R_sensor, dtype=torch.float32))


# ==============================================================================
# Training Engine
# ==============================================================================
class PINNTrainer:
    """
    Training engine: hybrid Adam + L-BFGS with checkpointing and scheduling.
    """

    def __init__(self, model, t_col, weights, R0=DEFAULT_R0, A=DEFAULT_A,
                 t_data=None, R_data=None,
                 lr=1e-3, adam_epochs=3000, lbfgs_epochs=2000,
                 log_every=100, grad_clip=1.0):
        self.model = model
        self.t_col = t_col
        self.weights = weights
        self.R0 = R0
        self.A = A
        self.t_data = t_data
        self.R_data = R_data
        self.lr = lr
        self.adam_epochs = adam_epochs
        self.lbfgs_epochs = lbfgs_epochs
        self.log_every = log_every
        self.grad_clip = grad_clip
        self.total_epochs = adam_epochs + lbfgs_epochs

        self.loss_history = {
            'total': [], 'L_PDE': [], 'L_IC1': [], 'L_IC2': [],
            'L_physics': [], 'L_data': []
        }
        self.best_loss = float('inf')
        self.best_state = None

    def _checkpoint(self, L_total):
        if L_total.item() < self.best_loss:
            self.best_loss = L_total.item()
            self.best_state = {k: v.clone() for k, v in self.model.state_dict().items()}

    def train(self, verbose=True):
        """Full training: Adam then L-BFGS."""

        # ---- Phase 1: Adam ----
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=200, factor=0.5, min_lr=1e-7
        )

        if verbose:
            print(f"\n{'='*60}")
            print(f"Phase 1: Adam (epochs 1-{self.adam_epochs})")
            print(f"{'='*60}")

        for epoch in range(self.adam_epochs):
            optimizer.zero_grad()
            losses = compute_losses(self.model, self.t_col, R0=self.R0, A=self.A,
                                    t_data=self.t_data, R_data=self.R_data)
            L = total_loss(losses, self.weights)

            if torch.isnan(L) or torch.isinf(L):
                if self.best_state is not None:
                    self.model.load_state_dict(self.best_state)
                for pg in optimizer.param_groups:
                    pg['lr'] *= 0.5
                continue

            L.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            optimizer.step()
            scheduler.step(L.item())

            self._checkpoint(L)

            if epoch % self.log_every == 0:
                self.loss_history['total'].append(L.item())
                self.loss_history['L_PDE'].append(losses['L_PDE'].item())
                self.loss_history['L_IC1'].append(losses['L_IC1'].item())
                self.loss_history['L_IC2'].append(losses['L_IC2'].item())
                self.loss_history['L_physics'].append(losses['L_physics'].item())
                self.loss_history['L_data'].append(losses['L_data'].item())

                if verbose:
                    print(f"  Epoch {epoch:5d} | L_total={L.item():.6e} "
                          f"| L_PDE={losses['L_PDE'].item():.6e} "
                          f"| L_IC1={losses['L_IC1'].item():.6e} "
                          f"| L_data={losses['L_data'].item():.6e}")

        # ---- Phase 2: L-BFGS ----
        if self.lbfgs_epochs > 0:
            if verbose:
                print(f"\n{'='*60}")
                print(f"Phase 2: L-BFGS ({self.lbfgs_epochs} steps)")
                print(f"{'='*60}")

            lbfgs_opt = torch.optim.LBFGS(
                self.model.parameters(), lr=0.5,
                max_iter=20, history_size=50,
                line_search_fn='strong_wolfe'
            )
            step_count = [0]

            def closure():
                lbfgs_opt.zero_grad()
                losses = compute_losses(self.model, self.t_col, R0=self.R0, A=self.A,
                                        t_data=self.t_data, R_data=self.R_data)
                L = total_loss(losses, self.weights)
                if torch.isnan(L) or torch.isinf(L):
                    return torch.tensor(1e10, requires_grad=True)
                L.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

                self._checkpoint(L)
                if step_count[0] % self.log_every == 0:
                    self.loss_history['total'].append(L.item())
                    self.loss_history['L_PDE'].append(losses['L_PDE'].item())
                    self.loss_history['L_IC1'].append(losses['L_IC1'].item())
                    self.loss_history['L_IC2'].append(losses['L_IC2'].item())
                    self.loss_history['L_physics'].append(losses['L_physics'].item())
                    self.loss_history['L_data'].append(losses['L_data'].item())
                    if verbose:
                        print(f"  L-BFGS step {step_count[0]:5d} | L_total={L.item():.6e}")
                step_count[0] += 1
                return L

            for _ in range(self.lbfgs_epochs):
                try:
                    lbfgs_opt.step(closure)
                except Exception:
                    break
                if step_count[0] >= self.lbfgs_epochs:
                    break

        # Restore best
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        if verbose:
            print(f"\nTraining complete. Best total loss: {self.best_loss:.6e}")

        return self.loss_history

    def quick_train(self, epochs=500, verbose=False):
        """Quick training for metaheuristic fitness evaluation."""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        final_loss = float('inf')
        for epoch in range(epochs):
            optimizer.zero_grad()
            losses = compute_losses(self.model, self.t_col, R0=self.R0, A=self.A,
                                    t_data=self.t_data, R_data=self.R_data)
            L = total_loss(losses, self.weights)
            if torch.isnan(L) or torch.isinf(L):
                return 1e10
            L.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            optimizer.step()
            final_loss = L.item()
        return final_loss


# ==============================================================================
# Evaluation Metrics
# ==============================================================================
def compute_l2_relative_error(model, t_ref, R_ref):
    """L2 relative error: ||R_pred - R_ref||_2 / ||R_ref||_2"""
    model.eval()
    with torch.no_grad():
        t_tensor = torch.tensor(t_ref.reshape(-1, 1), dtype=torch.float32)
        R_pred = model(t_tensor).numpy().flatten()
    l2_error = np.linalg.norm(R_pred - R_ref) / np.linalg.norm(R_ref)
    return l2_error, R_pred


def get_prediction(model, t_array):
    """Get PINN predictions for a given time array."""
    model.eval()
    with torch.no_grad():
        t_tensor = torch.tensor(t_array.reshape(-1, 1), dtype=torch.float32)
        R_pred = model(t_tensor).numpy().flatten()
    return R_pred


if __name__ == "__main__":
    print("Testing PINN module...")
    model = RayleighPlessetPINN(n_hidden=5, n_neurons=64)
    t_col = generate_collocation_points(n_col=100, n_boundary=10)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Collocation points: {t_col.shape}")

    losses = compute_losses(model, t_col)
    print(f"Initial losses: {', '.join(f'{k}={v.item():.4e}' for k, v in losses.items())}")

    # Quick analytical solution test
    t_ref, R_ref, _ = solve_rayleigh_plesset_analytical(n_points=100)
    print(f"Analytical: R0={R_ref[0]:.6e}, R_end={R_ref[-1]:.6e}, "
          f"R_range=[{R_ref.min():.6e}, {R_ref.max():.6e}]")
    print("PINN module OK.")
