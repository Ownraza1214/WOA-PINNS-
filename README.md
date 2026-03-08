# WOA-PINN: Whale Optimization Algorithm Enhanced Physics-Informed Neural Networks for Cavitation Fault Detection

**Physics-Informed Neural Networks Optimized by Whale Optimization Algorithm for Cavitation Fault Detection in Centrifugal Pumps**

## Overview

This repository implements a hybrid WOA-PINN framework that combines Physics-Informed Neural Networks (PINNs) with the Whale Optimization Algorithm (WOA) for solving the Rayleigh-Plesset equation governing cavitation bubble dynamics in centrifugal pumps. The framework achieves automated loss-weight tuning, yielding a **94.8% improvement** in L2 relative error over baseline PINNs.

## Key Results

| Method | L2 Error (%) | Training Time |
|--------|-------------|---------------|
| Baseline PINN | 10.88 ± 4.32 | ~65s |
| PSO-PINN | 0.34 ± 0.04 | ~72s |
| **WOA-PINN** | **0.41 ± 0.02** | ~77s |

- **100% cavitation detection accuracy** for both cavitation and normal operating conditions
- Scale-invariant across bubble radii from 10 μm to 1 mm
- Robust across 5 random seeds with low variance

## Repository Structure

```
├── rayleigh_plesset_pinn.py      # Core PINN model with Fourier features & hybrid training
├── woa_optimizer.py              # Whale Optimization Algorithm & PSO implementations
├── cavitation_detector.py        # Cavitation fault detection based on Cauchy stress
├── run_all_experiments.py        # Main experiment runner (7 experiments)
├── requirements.txt              # Python dependencies
├── COMPLETE_METHODOLOGY.md       # Detailed methodology documentation
├── results_summary.txt           # Summary of experimental results
├── figure_captions.txt           # Publication-ready figure captions
├── figures/                      # 10 publication-quality figures (PNG + PDF)
│   ├── fig1_system_architecture.*
│   ├── fig2_bubble_radius_comparison.*
│   ├── fig3_loss_convergence.*
│   ├── fig4_woa_convergence.*
│   ├── fig5_cavitation_detection.*
│   ├── fig6_sensitivity_analysis.*
│   ├── fig7_architecture_comparison.*
│   ├── fig8_method_comparison.*
│   ├── fig9_generalization_analysis.*
│   └── fig10_physical_validation_dashboard.*
└── results/                      # Detailed results and methodology notes
```

## Installation

```bash
pip install -r requirements.txt
```

### Dependencies
- Python ≥ 3.10
- PyTorch ≥ 2.0
- NumPy, SciPy, Matplotlib

## Usage

### Run all experiments
```bash
python run_all_experiments.py
```

### Individual components
```python
from rayleigh_plesset_pinn import RayleighPlessetPINN, PINNTrainer
from woa_optimizer import WhaleOptimizationAlgorithm
from cavitation_detector import CavitationDetector
```

## Method

1. **Rayleigh-Plesset PINN**: Fourier-feature-encoded neural network solving the RP equation with a 5-component weighted loss (PDE residual, two initial conditions, physics conservation, sensor data).

2. **WOA Optimization**: Automatic tuning of loss weights using whale-inspired metaheuristic, optimizing over 11 iterations with population size 10.

3. **Cavitation Detection**: Cauchy stress computation with critical threshold σ_cr = 10⁶ Pa, collapse velocity analysis, and severity classification.

## Optimal WOA Weights

```
w_PDE   = 11.563    w_IC1   = 26.364    w_IC2   = 45.024
w_phys  = 34.738    w_data  = 22.032
```

## Citation

If you use this code, please cite our work.

## License

This project is for academic research purposes.
