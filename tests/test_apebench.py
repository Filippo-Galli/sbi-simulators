"""Tests for the optional APEBench simulator (requires exponax)."""

import pytest
import torch

pytest.importorskip("exponax")

from sbi_simulator import SIMULATORS, APEBench

SCENARIOS = ["diff_adv_diff", "diff_burgers_sc"]


def test_apebench_registered():
    assert SIMULATORS["APEBench"] is APEBench


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_apebench_simulate_shapes(scenario):
    sim = APEBench(scenario, num_points=32, num_steps=6)
    assert sim.dim_data == 32 * 6

    x = sim.simulate(sim.sample_prior(4))
    assert x.shape == (4, sim.dim_data)
    assert torch.isfinite(x).all()

    x1 = sim.simulate(sim.canonical_theta)
    assert x1.shape == (sim.dim_data,)
    # State-major layout: the first recorded state is the fixed initial state.
    assert torch.allclose(x1.reshape(32, 6)[:, 0], sim.u0)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_apebench_two_step_matches_stepper(scenario):
    sim = APEBench(scenario, summary="two_step")
    assert sim.dim_data == 2 * sim.num_points
    thetas = sim.sample_prior(8)

    pairs = sim.simulate_two_step(thetas, return_dict=True)
    x_next = sim.stepper(pairs["xs"][:, 0], thetas)
    assert torch.allclose(x_next, pairs["xs"][:, 1], atol=1e-5)
    assert sim.simulate(thetas).shape == (8, sim.dim_data)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_apebench_posterior_recovers_theta(scenario):
    sim = APEBench(scenario, seed=1)
    samples = sim.posterior_samples(num_samples=1000)
    assert samples.shape == (1000, 2)
    assert torch.allclose(samples.mean(0), sim.canonical_theta, atol=0.05)
    assert (samples.std(0) < 0.1).all()


def test_apebench_invalid_inputs():
    with pytest.raises(ValueError):
        APEBench("diff_unknown")
    with pytest.raises(ValueError):
        APEBench(summary="stats")
