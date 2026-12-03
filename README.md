# sbi-simulator

A Python library of benchmark simulation models for Simulation-Based Inference (SBI).

## Features

- **Standard benchmark tasks**:
  - `AR1`
  - `APEBench` (1D PDE scenarios; optional, `pip install ".[pde]"`)
  - `BimodalGaussians`
  - `DoubleWell`
  - `GaussianGaussian`
  - `LinearSDE`
  - `Lorenz63`
  - `LotkaVolterra`
  - `SIR`
  - `SLCP`
  - `SpikeSlab`
  - `TwoMoons`
  - `UniformGaussian`
- **Standardized API**:
  - Base `Simulator` and `DynamicalSimulator` classes with `simulate(parameters)`, `get_prior()`, and `sample_prior(num_samples)`.
  - Analytic or JAX-accelerated reference `posterior_samples(x_obs, num_samples)` for ground-truth evaluation.
  - Trajectory summary statistics (`summary="stats"`) and compositional transition pairs (`summary="two_step"` / `simulate_two_step()`).
  - Batched simulation, cross-instance JAX JIT caching, and configurable dimensions where supported.
- **Nix-ready**: Packaged with Nix flake and `default.nix` for declarative builds and environments.

## Installation

### With pip
```bash
pip install .
```

### With Nix Flakes
Add to your `flake.nix`:
```nix
inputs = {
  sbi-simulator.url = "git+https://github.com/Filippo-Galli/sbi-simulators";
};
```
Or run directly:
```bash
nix run git+https://github.com/Filippo-Galli/sbi-simulators
```

## Usage

```python
from sbi_simulator import SIMULATORS

# Access via dictionary mapping
sim = SIMULATORS["TwoMoons"](seed=42)

# Or import directly
from sbi_simulator.TwoMoons import TwoMoons
sim = TwoMoons(seed=42)

# Sample prior and simulate observations
thetas = sim.sample_prior(10)
x = sim.simulate(thetas)
print("Simulated shapes:", x.shape)
```

## APEBench PDE Scenarios

`APEBench` wraps difficulty-mode scenarios from [APEBench](https://arxiv.org/abs/2411.00180), solved with [exponax](https://github.com/Ceyron/exponax). The free PDE difficulties are the parameters and the initial state is fixed. Install the extra with `pip install ".[pde]"`.

```python
from sbi_simulator import APEBench

sim = APEBench("diff_burgers_sc")  # or "diff_adv_diff"; see APEBENCH_SCENARIOS
x = sim.simulate(sim.sample_prior(10))  # (10, num_points * num_steps)
```

## Custom Presets & Priors

Presets are declarative data objects (e.g., `LVPreset`, `SIRPreset`, `GaussianGaussianPreset`, `UniformGaussianPreset`) backed by hashable `PriorSpec` objects (`NormalPrior`, `UniformPrior`, `LogNormalPrior`). You can pass a custom preset directly—or pass any Pyro `Normal`/`Uniform`/`LogNormal` distribution as `prior=`—without modifying simulator code:

```python
from sbi_simulator import LV_PRESETS, LotkaVolterra, UniformPrior

custom_preset = LVPreset(
    dt=0.01,
    inner_steps=10,
    sigma1=0.0,
    sigma2=0.0,
    num_steps=21,
    obs_sigma=0.05,
    mode="ode",
    u0=(30.0, 1.0),
    summary=None,
    param_transform="identity",
    param_order="alphabetical",
    prior=UniformPrior.box(4, 0.1, 2.0),
    prior_x0=UniformPrior.box(2, 0.0, 100.0),
    canonical_theta=(0.8, 0.2, 0.8, 0.2),
    default_step_size=0.05,
)
sim = LotkaVolterra(preset=custom_preset)
```

## Adding a New Simulator

1. Create a subpackage under `src/sbi_simulator/<YourSim>/` with `__init__.py` and `simulator.py`.
2. Subclass:
   - `Simulator` (from `sbi_simulator.base`) for static/analytic models: implement `get_prior()`, `simulate(parameters)`, and `posterior_samples(x_obs=None, num_samples=1000, **kwargs)` using `self._prepare_parameters(parameters)`.
   - `DynamicalSimulator` (from `sbi_simulator.dynamical`) for SDE/ODE time-series models: attach a cached JAX `_jax_solver_batch`, implement `get_prior()`, `posterior_samples(...)`, and optionally `get_prior_x0()`, `stepper()`, and `compute_summary_stats()` to get `simulate()`, summary modes, PRNG advancement, and compositional `simulate_two_step()` automatically.
3. Register the class in `SIMULATORS` and `__all__` in `src/sbi_simulator/__init__.py`.

## Running Tests

Using pytest:
```bash
pytest
```

Using Nix:
```bash
nix flake check
```

## Development

Enter the development shell with all dependencies (`torch`, `jax`, `pyro-ppl`, `numpy`, `scipy`, `pytest`, `ruff`, `ty`):
```bash
nix develop
```
