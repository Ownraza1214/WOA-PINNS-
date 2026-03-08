"""
Whale Optimization Algorithm (WOA) for PINN Loss Weight Optimization
=====================================================================
Implements WOA from scratch to optimize the loss weights [w1, w2, w3, w4]
of the Rayleigh-Plesset PINN.

Reference:
    Mirjalili, S., & Lewis, A. (2016). The Whale Optimization Algorithm.
    Advances in Engineering Software, 95, 51-67.

Author: Auto-generated for research paper
"""

import numpy as np
import torch
import copy
from rayleigh_plesset_pinn import (
    RayleighPlessetPINN, generate_collocation_points, generate_sensor_data,
    PINNTrainer, compute_losses, DEFAULT_R0, DEFAULT_A
)

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


class WhaleOptimizationAlgorithm:
    """
    Whale Optimization Algorithm (WOA) for optimizing PINN loss weights.

    Optimizes [w1, w2, w3, w4, w5] where:
        w1 = weight for L_PDE
        w2 = weight for L_IC1
        w3 = weight for L_IC2
        w4 = weight for L_physics
        w5 = weight for L_data (sparse sensor measurements)

    Algorithm phases:
        - Encircling prey (exploitation)
        - Bubble-net attacking (spiral update)
        - Random search (exploration)
    """

    def __init__(self, population_size=20, max_iterations=50,
                 lb=0.1, ub=100.0, dim=5,
                 n_hidden=5, n_neurons=64,
                 fitness_epochs=500, R0=DEFAULT_R0, A=DEFAULT_A):
        self.pop_size = population_size
        self.max_iter = max_iterations
        self.lb = lb
        self.ub = ub
        self.dim = dim
        self.n_hidden = n_hidden
        self.n_neurons = n_neurons
        self.fitness_epochs = fitness_epochs
        self.R0 = R0
        self.A = A

        # Initialize population
        self.positions = np.random.uniform(lb, ub, (population_size, dim))
        self.fitness = np.full(population_size, np.inf)
        self.best_position = None
        self.best_fitness = np.inf
        self.convergence_curve = []

        # Precompute sensor data (reused across all fitness evaluations)
        self._t_data, self._R_data = generate_sensor_data(R0=self.R0, A=self.A, n_sensors=30)

    def evaluate_fitness(self, weights):
        """
        Evaluate fitness of a given weight vector.
        Creates a fresh PINN, trains briefly, then measures unweighted
        loss components as the fitness (avoids trivial weight-scaling trap).
        """
        torch.manual_seed(SEED)
        model = RayleighPlessetPINN(n_hidden=self.n_hidden, n_neurons=self.n_neurons, R0=self.R0)
        t_col = generate_collocation_points(n_col=500, n_boundary=25)

        trainer = PINNTrainer(
            model, t_col,
            weights=list(weights),
            R0=self.R0, A=self.A,
            t_data=self._t_data, R_data=self._R_data,
            lr=1e-3,
            adam_epochs=self.fitness_epochs,
            lbfgs_epochs=0,
            grad_clip=1.0
        )
        trainer.quick_train(epochs=self.fitness_epochs, verbose=False)

        # Evaluate model quality using UNWEIGHTED loss components
        losses = compute_losses(model, t_col, R0=self.R0, A=self.A,
                                t_data=self._t_data, R_data=self._R_data)
        fitness = (losses['L_PDE'].item() + losses['L_IC1'].item()
                   + losses['L_IC2'].item() + losses['L_data'].item())
        return fitness

    def optimize(self, verbose=True):
        """
        Run the WOA optimization loop.

        Returns:
            best_weights: optimal [w1, w2, w3, w4]
            convergence_curve: fitness history over iterations
        """
        if verbose:
            print(f"\n{'='*60}")
            print("Whale Optimization Algorithm — Loss Weight Optimization")
            print(f"{'='*60}")
            print(f"Population: {self.pop_size} | Iterations: {self.max_iter}")
            print(f"Search space: [{self.lb}, {self.ub}]^{self.dim}")
            print(f"Fitness epochs: {self.fitness_epochs}")

        # Evaluate initial population
        if verbose:
            print("\nEvaluating initial population...")
        for i in range(self.pop_size):
            self.fitness[i] = self.evaluate_fitness(self.positions[i])
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_position = self.positions[i].copy()

        self.convergence_curve.append(self.best_fitness)
        if verbose:
            print(f"  Initial best fitness: {self.best_fitness:.6e}")
            print(f"  Initial best weights: {self.best_position}")

        # Main WOA loop
        for iteration in range(self.max_iter):
            # Linearly decrease a from 2 to 0
            a = 2.0 - iteration * (2.0 / self.max_iter)
            # Spiral constant
            b = 1.0

            for i in range(self.pop_size):
                r1 = np.random.random()
                r2 = np.random.random()
                A_vec = 2 * a * r1 - a     # Coefficient vector A
                C_vec = 2 * r2              # Coefficient vector C
                l = np.random.uniform(-1, 1)  # Spiral parameter
                p = np.random.random()        # Probability for mechanism selection

                if p < 0.5:
                    if abs(A_vec) < 1:
                        # === Encircling prey (exploitation) ===
                        D = abs(C_vec * self.best_position - self.positions[i])
                        self.positions[i] = self.best_position - A_vec * D
                    else:
                        # === Random search (exploration) ===
                        rand_idx = np.random.randint(0, self.pop_size)
                        X_rand = self.positions[rand_idx]
                        D = abs(C_vec * X_rand - self.positions[i])
                        self.positions[i] = X_rand - A_vec * D
                else:
                    # === Bubble-net spiral update ===
                    D_prime = abs(self.best_position - self.positions[i])
                    self.positions[i] = (D_prime * np.exp(b * l)
                                         * np.cos(2 * np.pi * l)
                                         + self.best_position)

                # Clamp positions to search bounds
                self.positions[i] = np.clip(self.positions[i], self.lb, self.ub)

            # Evaluate fitness of updated population
            for i in range(self.pop_size):
                self.fitness[i] = self.evaluate_fitness(self.positions[i])
                if self.fitness[i] < self.best_fitness:
                    self.best_fitness = self.fitness[i]
                    self.best_position = self.positions[i].copy()

            self.convergence_curve.append(self.best_fitness)

            if verbose and (iteration + 1) % 5 == 0:
                print(f"  Iteration {iteration+1:3d}/{self.max_iter} | "
                      f"Best fitness: {self.best_fitness:.6e} | "
                      f"Weights: [{', '.join(f'{w:.2f}' for w in self.best_position)}]")

        if verbose:
            print(f"\nWOA Optimization Complete!")
            print(f"  Best weights: [{', '.join(f'{w:.4f}' for w in self.best_position)}]")
            print(f"  Best fitness: {self.best_fitness:.6e}")

        return self.best_position, self.convergence_curve


# ==============================================================================
# Particle Swarm Optimization (PSO) for Comparison
# ==============================================================================
class ParticleSwarmOptimization:
    """
    Simple PSO implementation for comparison with WOA.
    Optimizes the same [w1, w2, w3, w4] loss weights.
    """

    def __init__(self, population_size=20, max_iterations=50,
                 lb=0.1, ub=100.0, dim=5,
                 n_hidden=5, n_neurons=64,
                 fitness_epochs=500, R0=DEFAULT_R0, A=DEFAULT_A,
                 w_inertia=0.7, c1=1.5, c2=1.5):
        self.pop_size = population_size
        self.max_iter = max_iterations
        self.lb = lb
        self.ub = ub
        self.dim = dim
        self.n_hidden = n_hidden
        self.n_neurons = n_neurons
        self.fitness_epochs = fitness_epochs
        self.R0 = R0
        self.A = A
        self.w = w_inertia
        self.c1 = c1
        self.c2 = c2

        # Initialize particles
        self.positions = np.random.uniform(lb, ub, (population_size, dim))
        self.velocities = np.random.uniform(-1, 1, (population_size, dim))
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full(population_size, np.inf)
        self.gbest_position = None
        self.gbest_fitness = np.inf
        self.convergence_curve = []

        # Precompute sensor data (reused across all fitness evaluations)
        self._t_data, self._R_data = generate_sensor_data(R0=self.R0, A=self.A, n_sensors=30)

    def evaluate_fitness(self, weights):
        """Evaluate fitness using unweighted loss (same metric as WOA)."""
        torch.manual_seed(SEED)
        model = RayleighPlessetPINN(n_hidden=self.n_hidden, n_neurons=self.n_neurons, R0=self.R0)
        t_col = generate_collocation_points(n_col=500, n_boundary=25)
        trainer = PINNTrainer(
            model, t_col, weights=list(weights),
            R0=self.R0, A=self.A,
            t_data=self._t_data, R_data=self._R_data,
            lr=1e-3,
            adam_epochs=self.fitness_epochs, lbfgs_epochs=0, grad_clip=1.0
        )
        trainer.quick_train(epochs=self.fitness_epochs, verbose=False)

        losses = compute_losses(model, t_col, R0=self.R0, A=self.A,
                                t_data=self._t_data, R_data=self._R_data)
        fitness = (losses['L_PDE'].item() + losses['L_IC1'].item()
                   + losses['L_IC2'].item() + losses['L_data'].item())
        return fitness

    def optimize(self, verbose=True):
        """Run PSO optimization."""
        if verbose:
            print(f"\n{'='*60}")
            print("Particle Swarm Optimization — Loss Weight Optimization")
            print(f"{'='*60}")

        # Evaluate initial population
        for i in range(self.pop_size):
            fitness = self.evaluate_fitness(self.positions[i])
            self.pbest_fitness[i] = fitness
            self.pbest_positions[i] = self.positions[i].copy()
            if fitness < self.gbest_fitness:
                self.gbest_fitness = fitness
                self.gbest_position = self.positions[i].copy()

        self.convergence_curve.append(self.gbest_fitness)

        for iteration in range(self.max_iter):
            for i in range(self.pop_size):
                r1 = np.random.random(self.dim)
                r2 = np.random.random(self.dim)

                # Update velocity
                cognitive = self.c1 * r1 * (self.pbest_positions[i] - self.positions[i])
                social = self.c2 * r2 * (self.gbest_position - self.positions[i])
                self.velocities[i] = self.w * self.velocities[i] + cognitive + social

                # Update position
                self.positions[i] += self.velocities[i]
                self.positions[i] = np.clip(self.positions[i], self.lb, self.ub)

                # Evaluate
                fitness = self.evaluate_fitness(self.positions[i])
                if fitness < self.pbest_fitness[i]:
                    self.pbest_fitness[i] = fitness
                    self.pbest_positions[i] = self.positions[i].copy()
                if fitness < self.gbest_fitness:
                    self.gbest_fitness = fitness
                    self.gbest_position = self.positions[i].copy()

            self.convergence_curve.append(self.gbest_fitness)
            if verbose and (iteration + 1) % 5 == 0:
                print(f"  Iteration {iteration+1:3d}/{self.max_iter} | "
                      f"Best fitness: {self.gbest_fitness:.6e}")

        if verbose:
            print(f"\nPSO Complete! Best weights: {self.gbest_position}")
            print(f"Best fitness: {self.gbest_fitness:.6e}")

        return self.gbest_position, self.convergence_curve


if __name__ == "__main__":
    print("Testing WOA module...")
    woa = WhaleOptimizationAlgorithm(population_size=5, max_iterations=3,
                                      fitness_epochs=50)
    best_weights, conv = woa.optimize(verbose=True)
    print(f"\nBest weights: {best_weights}")
    print(f"Convergence curve: {conv}")
    print("WOA module OK.")
