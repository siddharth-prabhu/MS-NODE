# A condensing approach to multiple shooting neural ordinary differential equations

## Overview

Standard single-shooting NODE training integrates from t=0 to T, which suffers from vanishing gradients on oscillatory or chaotic systems. Multiple shooting splits the time axis into short intervals with free initial states, enforcing continuity via equality constraints. This repo provides three training methods and a benchmarking framework to compare them.

## Features

- Multiple shooting training of NODE for oscillatory and chaotic dynamical systems
- Condensing-based KKT optimizer with sparsity-exploiting Jacobian calculations
- Augmented Lagrangian multiple shooting baseline
- Higher-order Jacobian regularization for single-shooting NODE
- Loss landscape visualization between NODE and MS-NODE solutions
- Ablation studies for noise robustness and ODE solver tolerances
- GPU compatible (JAX / Diffrax)

## Project Structure

| File | Description |
|------|-------------|
| `main.py` | Entry point — runs a single system with a chosen approach (`msnode`, `node`, or `augnode`) |
| `msnode.py` | **MS-NODE** trainer — multiple shooting with condensing and custom KKT-based optimizer (LS/CG/AD methods) |
| `node.py` | **NODE / HO-NODE** trainer — standard single-shooting with optional higher-order Jacobian regularization |
| `augnode.py` | **AL-NODE** trainer — augmented Lagrangian formulation of multiple shooting with Adam inner minimization |
| `benchmark.py` | Trains NODE, HO-NODE, and AL-NODE in parallel for each system, generates comparison and benchmark plots |
| `compare.py` | Loads saved parameters from multiple trainers and generates side-by-side prediction plots |
| `landscape.py` | Visualizes the loss landscape around NODE and MS-NODE solutions using filter-normalized random directions |
| `ablation.py` | Ablation studies for noise levels and ODE solver tolerances on MS-NODE |
| `systems.py` | Defines all dynamical systems with initial conditions and time spans |
| `utils.py` | Shared utilities: config loading, ODE integration (`diffrax`), parameter I/O, plotting, learning rate schedules |
| `config.yaml` | Central configuration for all systems and trainers |

## Dynamical Systems

| Key | System | States | Time Span |
|-----|--------|--------|-----------|
| `LV` | Lotka-Volterra | 2 | [0, 20] |
| `KOSC` | Kinetic Oscillator (Brusselator) | 2 | [0, 20] |
| `VDP` | Van der Pol Oscillator | 2 | [0, 20] |
| `FHN` | FitzHugh-Nagumo | 2 | [0, 20] |
| `DW` | Damped Double-Well Oscillator | 2 | [0, 20] |
| `CCT` | Cell Cycle (Tyson) | 2 | [0, 20] |
| `CDR` | Chlorine Dioxide Reaction | 2 | [0, 20] |
| `RSF` | Rotational Shear Flow | 2 | [0, 10] |
| `ZF` | Zebrafish Somitogenesis | 2 | [0, 600] |
| `GW` | Goodwin Oscillator | 3 | [0, 80] |
| `CSTR` | Continuous Stirred-Tank Reactor | 3 | [0, 40] |
| `ORG` | Oregonator | 3 | [0, 20] |
| `AZ` | Aizawa Attractor | 3 | [0, 40] |
| `RAP` | Rossler Attractor (Periodic) | 3 | [0, 10] |
| `CAL` | Calcium Signaling | 4 | [0, 30] |
| `HH` | Hodgkin-Huxley | 4 | [0, 40] |
| `MHD` | MHD Triadic Model (Carbone-Veltri) | 6 | [0, 20] |
| `GLY` | Glycolytic Oscillator | 7 | [0, 5] |

## Configuration

All parameters are defined in `config.yaml`. Each system has a top-level section with shared parameters and trainer-specific subsections.

**Shared parameters:**
| Parameter | Description |
|-----------|-------------|
| `hlayers` | Hidden layer sizes (e.g., `"32, 64, 32"`) |
| `auto` | Autonomous system (1) or time-dependent (0) |
| `scale` | Normalize target data by max (1) or not (0) |
| `noise` | Noise level added to training data (0.0 for clean) |
| `lr` | Learning rate |
| `iterations` | Maximum training iterations |
| `tol` | Convergence tolerance on objective |
| `singleMLP` | Use one MLP for all states (1) or separate MLPs (0) |
| `activation` | Activation function (`tanh`, `relu`, `sigmoid`, `swish`, `softplus`, `elu`) |
| `solver` | ODE solver (`Dopri5`, `Tsit5`, `Dopri8`, `Kvaerno5`) |
| `rtol` / `atol` | Relative and absolute ODE solver tolerances |
| `loadDir` | Directory to load saved parameters from (`"."` for fresh start) |
| `evaluate` | Skip training and evaluate saved parameters (1) or train (0) |

**MSNODE parameters** (under `MSNODE:`):
| Parameter | Description |
|-----------|-------------|
| `window` | Number of time points per shooting interval |
| `guess` | Initial state guess strategy (`init`, `expt`, `rnd`, `ones`) |
| `method` | Optimizer (`LS` = least-squares, `CG` = conjugate gradient, `AD` = Adam-integrated) |
| `gnormFactor` | Multiplier for constraint convergence criterion |

**augLag parameters** (under `augLag:`):
| Parameter | Description |
|-----------|-------------|
| `window` | Number of time points per shooting interval |
| `guess` | Initial state guess strategy (`init`, `expt`, `rnd`, `ones`) |
| `rho` | Initial penalty parameter |
| `rhoFactor` | Penalty increase factor |
| `rhoMax` | Maximum penalty parameter |
| `innerIterations` | Adam iterations per ALM outer step |
| `patience` | Early stopping patience for inner loop |
| `gnormFactor` | Multiplier for constraint convergence criterion |

**NODE parameters** (under `NODE:`):
| Parameter | Description |
|-----------|-------------|
| `ho_reg` | Higher-order Jacobian regularization weight (0 for NODE, >0 for HO-NODE) |
| `patience` | Early stopping patience |

## Installation

```bash
git clone https://github.com/siddharth-prabhu/MS-NODE.git
cd MS-NODE
pip install jax jaxlib diffrax matplotlib tqdm pyyaml scienceplots pandas
```

## Usage

**Train a single system:**
```bash
python main.py --system LV --approach msnode
python main.py --system VDP --approach node
python main.py --system FHN --approach augnode
```

**Run the full benchmark** (NODE, HO-NODE, AL-NODE across all systems in parallel):
```bash
python benchmark.py
```

**Regenerate benchmark plots** from an existing run:
```bash
python benchmark.py --dir log/LV/Benchmark/<timestamp>
```

**Compare trained models** side-by-side:
```bash
python compare.py --system LV \
  --node_dir log/LV/NODE/params \
  --msnode_dir log/LV/MSNODE/params
```

**Visualize the loss landscape:**
```bash
python landscape.py --system LV \
  --node_dir log/LV/NODE/params \
  --ms_dir log/LV/MSNODE/params \
  --grid 51
```

**Run ablation studies:**
```bash
python ablation.py --system LV --study noise
python ablation.py --system LV --study tolerance
```

## Citation

If you found this code useful in academic research, please cite:

```bibtex
@misc{prabhu2025condensingapproachmultipleshooting,
      title={A condensing approach to multiple shooting neural ordinary differential equation}, 
      author={Siddharth Prabhu and Srinivas Rangarajan and Mayuresh Kothare},
      year={2025},
      eprint={2506.00724},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2506.00724}, 
}
```
