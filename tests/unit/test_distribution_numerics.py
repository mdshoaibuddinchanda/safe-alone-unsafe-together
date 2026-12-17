import math

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.stats import norm

from rl_safety.algorithms.distributions import (
    bounded_tanh_normal_action_sd,
    tanh_log_abs_det_jacobian,
)


@pytest.mark.parametrize("mean,log_std", [(0.0, -0.5), (0.0, 1.0), (0.0, 2.0), (2.0, 2.0)])
def test_bounded_normal_action_sd_matches_adaptive_reference(mean, log_std):
    std = math.exp(log_std)
    expected_mean = quad(lambda z: math.tanh(mean + std * z) * norm.pdf(z), -10, 10,
                         epsabs=1e-12, epsrel=1e-12, limit=200)[0]
    second = quad(lambda z: math.tanh(mean + std * z) ** 2 * norm.pdf(z), -10, 10,
                  epsabs=1e-12, epsrel=1e-12, limit=200)[0]
    expected_sd = math.sqrt(max(0.0, second - expected_mean**2))
    actual = bounded_tanh_normal_action_sd(
        torch.tensor([mean], dtype=torch.float64), torch.tensor([log_std], dtype=torch.float64)
    )
    assert actual == pytest.approx(expected_sd, rel=2e-4, abs=2e-7)


@pytest.mark.parametrize("latent", [20.0, -20.0])
def test_tanh_log_jacobian_is_stable_and_has_correct_gradient(latent):
    value = torch.tensor([latent], dtype=torch.float64, requires_grad=True)
    log_jacobian = tanh_log_abs_det_jacobian(value)
    expected = 2.0 * (math.log(2.0) - latent - np.logaddexp(0.0, -2.0 * latent))
    log_jacobian.backward()
    assert log_jacobian.item() == pytest.approx(expected, abs=1e-12)
    assert value.grad.item() == pytest.approx(-2.0 * math.tanh(latent), abs=1e-12)
    assert math.isfinite(log_jacobian.item())
