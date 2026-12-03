"""APEBench difficulty-mode PDE scenarios as SBI simulators (requires ``exponax``)."""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import override

import exponax as ex
import jax
import jax.numpy as jnp
import numpy as np
import pyro.distributions as pdist
import torch

from ..dynamical import DynamicalSimulator
from ..mcmc import build_batched_ll, build_jax_trajectory_solver, build_mh_mcmc_sampler
from ..priors import UniformPrior


@dataclass(frozen=True)
class APEBenchScenario:
    """One APEBench difficulty scenario with some coefficients left free as ``theta``.

    ``linear`` holds the difficulties ``gamma_0..gamma_4`` (drag, advection,
    diffusion, dispersion, hyper-diffusion). ``nonlinear`` holds ``delta_0..delta_2``
    (quadratic, convection, gradient norm), or ``None`` for a linear PDE.
    ``free`` indexes into ``linear + nonlinear``; those entries are replaced by
    ``theta`` in order, and their values here are the canonical parameters.
    """

    linear: tuple[float, ...]
    nonlinear: tuple[float, float, float] | None
    free: tuple[int, ...]
    prior: UniformPrior


APEBENCH_SCENARIOS = {
    # u_t = -c u_x + nu u_xx, theta = (gamma_1, gamma_2)
    "diff_adv_diff": APEBenchScenario(
        linear=(0.0, -4.0, 4.0, 0.0, 0.0),
        nonlinear=None,
        free=(1, 2),
        prior=UniformPrior(low=(-6.0, 2.0), high=(-2.0, 6.0)),
    ),
    # single-channel Burgers u_t = -1/2 (u^2)_x + nu u_xx, theta = (gamma_2, delta_1)
    "diff_burgers_sc": APEBenchScenario(
        linear=(0.0, 0.0, 1.5, 0.0, 0.0),
        nonlinear=(0.0, -1.5, 0.0),
        free=(2, 6),
        prior=UniformPrior(low=(0.75, -2.25), high=(2.25, -0.75)),
    ),
}


@lru_cache(maxsize=32)
def _get_step_fn(scenario: APEBenchScenario, num_points: int):
    num_linear = len(scenario.linear)
    base = jnp.asarray(scenario.linear + (scenario.nonlinear or ()), dtype=jnp.float32)
    free = jnp.asarray(scenario.free)

    def step(state, _key, theta):
        coefs = base.at[free].set(theta)
        gammas = tuple(coefs[:num_linear])
        if scenario.nonlinear is None:
            stepper = ex.stepper.generic.DifficultyLinearStepper(
                1, num_points, linear_difficulties=gammas
            )
        else:
            stepper = ex.stepper.generic.DifficultyNonlinearStepper(
                1,
                num_points,
                linear_difficulties=gammas,
                nonlinear_difficulties=tuple(coefs[num_linear:]),
            )
        return stepper(state[None])[0]

    return step


@lru_cache(maxsize=32)
def _get_step_batch(scenario: APEBenchScenario, num_points: int):
    return jax.jit(jax.vmap(_get_step_fn(scenario, num_points), in_axes=(0, None, 0)))


@lru_cache(maxsize=32)
def _get_solver(
    scenario: APEBenchScenario, num_points: int, num_steps: int, u0: tuple[float, ...]
):
    return build_jax_trajectory_solver(
        _get_step_fn(scenario, num_points), num_steps, u0
    )


@lru_cache(maxsize=32)
def _get_inference(
    scenario: APEBenchScenario,
    num_points: int,
    num_steps: int,
    u0: tuple[float, ...],
    two_step: bool,
    obs_sigma: float,
):
    _, solve_single = _get_solver(scenario, num_points, num_steps, u0)
    step = _get_step_fn(scenario, num_points)
    log_normalizer = math.log(obs_sigma) + 0.5 * math.log(2.0 * math.pi)

    def log_likelihood(theta, x_obs):
        if two_step:
            x_t, expected = x_obs
            predicted = step(x_t, None, theta)
        else:
            expected = x_obs
            predicted = solve_single(jax.random.PRNGKey(0), theta).T
        residual = (predicted - expected) / obs_sigma
        ll = -0.5 * jnp.sum(residual**2) - residual.size * log_normalizer
        return jnp.where(jnp.isfinite(ll), ll, -jnp.inf)

    sampler = build_mh_mcmc_sampler(
        log_likelihood,
        scenario.prior,
        default_init_theta=_canonical(scenario),
        init_strategy="sir_pool",
        rescue_stuck_chains=True,
    )
    return build_batched_ll(log_likelihood), sampler


def _canonical(scenario: APEBenchScenario) -> tuple[float, ...]:
    coefs = scenario.linear + (scenario.nonlinear or ())
    return tuple(coefs[i] for i in scenario.free)


class APEBench(DynamicalSimulator):
    r"""1D PDE scenarios from APEBench, with PDE difficulties as parameters.

    APEBench defines each scenario by dimensionless linear difficulties
    ``gamma_j`` and nonlinear difficulties ``delta_j`` and solves it with an
    exponential time-differencing Fourier pseudo-spectral method from
    ``exponax`` on a periodic domain. Here, the scenario's free difficulties
    are the parameters ``theta`` (see ``APEBENCH_SCENARIOS``), and the initial
    state is one fixed random truncated Fourier series (cutoff 5, zero mean,
    maximum absolute value one), as in APEBench.

    Reference
    ---------
    Koehler, F., Niedermayr, S., Westermann, R., & Thuerey, N. (2024).
    APEBench: A Benchmark for Autoregressive Neural Emulators of PDEs.
    NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2411.00180

    Parameters
    ----------
    scenario : str, optional
        Key of ``APEBENCH_SCENARIOS``. Defaults to ``"diff_burgers_sc"``.
    seed : int, optional
        Random seed. Defaults to 42.
    num_points : int, optional
        Grid points of the periodic domain. Defaults to 64.
    num_steps : int, optional
        Number of recorded states, including the initial state. Defaults to 21.
    ic_seed : int, optional
        Seed of the fixed initial state. Defaults to 773, APEBench's test seed.
    obs_sigma : float, optional
        Positive standard deviation of the Gaussian observation model.
        Defaults to 0.05.
    summary : str or None, optional
        ``None`` (the default) returns the deterministic trajectory flattened
        in state-major order. ``"subsample"`` adds independent Gaussian noise
        to each entry. ``"two_step"`` returns a flattened transition pair in
        time order.
    **kwargs
        Additional options forwarded to the base simulator.

    Likelihood
    ----------
    ``log_likelihood()`` and ``posterior_samples()`` use independent Gaussian
    errors with standard deviation ``obs_sigma`` around the solver output, as
    in ``Lorenz63``. For transition pairs, the likelihood conditions on the
    observed first state and predicts the second with one solver step.
    """

    def __init__(
        self,
        scenario: str = "diff_burgers_sc",
        seed: int = 42,
        *,
        num_points: int = 64,
        num_steps: int = 21,
        ic_seed: int = 773,
        obs_sigma: float = 0.05,
        summary: str | None = None,
        **kwargs,
    ):
        if scenario not in APEBENCH_SCENARIOS:
            raise ValueError(
                f"Unknown scenario {scenario!r}; choose from {sorted(APEBENCH_SCENARIOS)}."
            )
        if summary not in (None, "subsample", "two_step"):
            raise ValueError(
                "APEBench supports summary None, 'subsample' or 'two_step'."
            )
        if num_points < 8 or num_steps < 2:
            raise ValueError("APEBench requires num_points >= 8 and num_steps >= 2.")
        if not math.isfinite(obs_sigma) or obs_sigma <= 0.0:
            raise ValueError("APEBench requires a positive obs_sigma.")

        self.scenario_name = scenario
        self.scenario = APEBENCH_SCENARIOS[scenario]
        self.prior_dist = self.scenario.prior.to_pyro()
        self.canonical_theta = torch.tensor(_canonical(self.scenario))
        self.num_points = num_points

        ic = ex.ic.RandomTruncatedFourierSeries(1, cutoff=5, max_one=True)
        u0 = np.array(ic(num_points, key=jax.random.PRNGKey(ic_seed)))[0]
        self._u0_tuple = tuple(u0.tolist())

        super().__init__(
            seed=seed,
            dim_parameters=len(self.scenario.free),
            dim_data=2 * num_points
            if summary == "two_step"
            else num_points * num_steps,
            state_dim=num_points,
            num_steps=num_steps,
            obs_sigma=obs_sigma,
            summary=summary,
            u0=torch.from_numpy(u0),
            **kwargs,
        )

        key = (self.scenario, num_points, num_steps, self._u0_tuple)
        self._jax_solver_batch, _ = _get_solver(*key)
        self._v_ll_fn, self._jax_mcmc = _get_inference(
            *key, summary == "two_step", self.obs_sigma
        )

    @override
    def get_prior(self) -> pdist.Distribution:
        return self.prior_dist

    def stepper(
        self, x: torch.Tensor | np.ndarray, parameters: torch.Tensor | np.ndarray
    ) -> torch.Tensor:
        """Advance one solver step from a supplied state."""
        states, params, is_1d = self._broadcast_stepper_inputs(x, parameters)
        next_state = _get_step_batch(self.scenario, self.num_points)(
            jnp.asarray(states.cpu().numpy()), None, jnp.asarray(params.cpu().numpy())
        )
        result = torch.from_numpy(np.array(next_state, copy=True))
        return result.squeeze(0) if is_1d else result

    def _prepare_observation(self, x_obs: torch.Tensor | np.ndarray) -> jax.Array:
        if self.summary == "two_step":
            obs = torch.as_tensor(x_obs, dtype=torch.float32)
            if obs.numel() != self.dim_data:
                raise ValueError(f"Expected {self.dim_data} values in x_obs.")
            return jnp.asarray(obs.reshape(2, self.state_dim).cpu().numpy())

        obs = self._format_trajectory_obs(x_obs)
        if obs.shape != (self.num_steps, self.state_dim):
            raise ValueError(
                f"Expected one trajectory with {self.num_steps} states of dimension {self.state_dim}."
            )
        return obs

    def log_likelihood(
        self, parameters: torch.Tensor | np.ndarray, x_obs: torch.Tensor | np.ndarray
    ) -> torch.Tensor:
        """Evaluate the Gaussian observation model used by the reference posterior."""
        params, _ = self._prepare_parameters(parameters)
        lls = self._v_ll_fn(
            jnp.asarray(params.cpu().numpy()), self._prepare_observation(x_obs)
        )
        return torch.from_numpy(np.array(lls, copy=True))

    @override
    def posterior_samples(
        self,
        x_obs: torch.Tensor | np.ndarray | None = None,
        num_samples: int = 1000,
        n_chains: int = 20,
        burn_in: int = 300,
        inner_thin: int = 4,
        step_size: float = 0.05,
        n_sir: int = 512,
        adapt_warmup: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """Sample a reference posterior using JAX Metropolis-Hastings."""
        if x_obs is None:
            if self.summary == "two_step":
                x_obs = self.simulate_two_step(self.canonical_theta, x0=self.u0, t=0)
            else:
                x_obs = self.simulate(self.canonical_theta)

        samples = self._jax_mcmc(
            self._prepare_observation(x_obs),
            self._next_rng_key(),
            n_chains=n_chains,
            num_samples_per_chain=math.ceil(num_samples / n_chains),
            burn_in=burn_in,
            inner_thin=inner_thin,
            step_size=step_size,
            n_sir=n_sir,
            adapt_warmup=adapt_warmup,
        )
        return self._finalize_mcmc_samples(samples, num_samples)
