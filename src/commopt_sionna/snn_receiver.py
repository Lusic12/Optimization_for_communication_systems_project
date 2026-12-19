"""SNN-controlled regularization and differentiable box-constrained MIMO PGD."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class _Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, voltage):
        ctx.save_for_backward(voltage)
        return (voltage >= 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx, grad):
        (voltage,) = ctx.saved_tensors
        return grad / (1 + 5 * voltage.abs()).square()


class RegularizationSNN(nn.Module):
    """Rate coding by repeated constant features; artificial, not OFDM, steps."""
    def __init__(self, hidden=24, steps=4):
        super().__init__()
        self.steps = steps
        self.input = nn.Linear(4, hidden)
        self.output = nn.Linear(hidden, 1)

    def forward(self, features):
        current = self.input(features)
        membrane = torch.zeros_like(current)
        count = torch.zeros_like(current)
        for _ in range(self.steps):
            membrane = .8 * membrane + current
            spikes = _Spike.apply(membrane - 1.)
            membrane = membrane - spikes.detach()
            count = count + spikes
        rates = count / self.steps
        # Noise variance is supplied as feature 3; modulation remains positive.
        lam = torch.exp(features[:, 3:4]) * torch.exp(2 * torch.tanh(self.output(rates)))
        return lam.squeeze(-1), rates.mean()


class RegularizationANN(nn.Module):
    """Small dense control network with the same parameter count as the SNN."""
    def __init__(self, hidden=24):
        super().__init__()
        self.input = nn.Linear(4, hidden)
        self.output = nn.Linear(hidden, 1)

    def forward(self, features):
        hidden = F.relu(self.input(features))
        lam = torch.exp(features[:, 3:4]) * torch.exp(2 * torch.tanh(self.output(hidden)))
        return lam.squeeze(-1), features.new_tensor(float("nan"))


def features_from_observations(y, h, noise_var):
    """Only receiver observations plus assumed known AWGN variance."""
    power_y = y.abs().square().mean(dim=-1).clamp_min(1e-8)
    power_h = h.abs().square().mean(dim=(-2, -1)).clamp_min(1e-8)
    matched = (h.conj().transpose(-2, -1) @ y.unsqueeze(-1)).abs().square().mean(dim=(-2, -1)).clamp_min(1e-8)
    return torch.stack([power_y.log(), power_h.log(), matched.log(), noise_var.clamp_min(1e-8).log()], dim=-1)


def projected_gradient(y, h, lam, steps=40):
    """Approximate min ||y-Hx||² + λ||x||² subject to normalized QPSK box."""
    if steps < 1:
        raise ValueError("steps must be positive")
    if y.shape != h.shape[:-1] or lam.shape != y.shape[:-1]:
        raise ValueError("Expected H=[...,Rx,Tx], y=[...,Rx], lambda=[...]")
    if torch.any(lam < 0):
        raise ValueError("lambda must be nonnegative")
    hh = h.conj().transpose(-2, -1)
    # Frobenius norm squared bounds spectral norm squared, so step <= 1/L.
    step = 1 / (h.abs().square().sum(dim=(-2, -1)) + lam).clamp_min(1e-12)
    x = torch.zeros((*h.shape[:-2], h.shape[-1]), device=h.device, dtype=h.dtype)
    bound = 1 / math.sqrt(2)
    for _ in range(steps):
        r = (h @ x.unsqueeze(-1)).squeeze(-1) - y
        grad = (hh @ r.unsqueeze(-1)).squeeze(-1) + lam.unsqueeze(-1) * x
        z = x - step.unsqueeze(-1) * grad
        x = torch.complex(z.real.clamp(-bound, bound), z.imag.clamp(-bound, bound))
    return x
