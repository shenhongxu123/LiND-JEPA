"""Regularizers and latent diagnostics for linear/nonlinear dynamics."""

import torch
import torch.nn.functional as F


def linear_variance_loss(linear: torch.Tensor, gamma: float = 1.0,
                       eps: float = 1e-4) -> torch.Tensor:
    samples = linear.float().reshape(-1, linear.shape[-1])
    std = torch.sqrt(samples.var(dim=0, unbiased=False) + eps)
    return F.relu(gamma - std).square().mean()


@torch.no_grad()
def latent_diagnostics(linear: torch.Tensor, nonlinear: torch.Tensor,
                       linear_dynamics) -> dict[str, torch.Tensor]:
    linear = linear.float()
    nonlinear = nonlinear.float()
    linear_flat = linear.reshape(-1, linear.shape[-1])
    nonlinear_flat = nonlinear.reshape(-1, nonlinear.shape[-1])
    linear_var = linear_flat.var(dim=0, unbiased=False)
    nonlinear_var = nonlinear_flat.var(dim=0, unbiased=False)
    result = {
        "linear_variance": linear_var.mean(),
        "nonlinear_variance": nonlinear_var.mean(),
        # Minimum per-channel spread exposes partial feature collapse that an
        # average variance alone can hide; mean magnitude exposes drift.
        "linear_std_min": linear_var.clamp_min(0).sqrt().min(),
        "nonlinear_std_min": nonlinear_var.clamp_min(0).sqrt().min(),
        "linear_mean_abs": linear_flat.mean(dim=0).abs().mean(),
        "nonlinear_mean_abs": nonlinear_flat.mean(dim=0).abs().mean(),
        "action_sensitivity": linear_dynamics.action_sensitivity(linear).float(),
    }
    zero = linear.new_zeros(())
    result["linear_velocity"] = (linear[:, 1:] - linear[:, :-1]).norm(dim=-1).mean() if linear.shape[1] > 1 else zero
    result["nonlinear_velocity"] = (nonlinear[:, 1:] - nonlinear[:, :-1]).norm(dim=-1).mean() if nonlinear.shape[1] > 1 else zero
    result["linear_acceleration"] = (linear[:, 2:] - 2 * linear[:, 1:-1] + linear[:, :-2]).norm(dim=-1).mean() if linear.shape[1] > 2 else zero

    samples = linear.reshape(-1, linear.shape[-1])
    if samples.shape[0] < 2:
        result["linear_effective_rank"] = zero
    else:
        # CUDA eigvalsh does not accept bf16; autocast must be disabled here.
        with torch.autocast(device_type=samples.device.type, enabled=False):
            centered = samples - samples.mean(dim=0, keepdim=True)
            covariance = centered.T @ centered / (samples.shape[0] - 1)
            eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        total = eigenvalues.sum()
        probabilities = eigenvalues / total.clamp_min(1e-12)
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
        result["linear_effective_rank"] = torch.where(total > 1e-12, entropy.exp(), zero)
    return result


def linear_correlation_loss(linear: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Mean squared off-diagonal correlation over independent clip samples.

    Inputs are (batch, time, linear_dim). Each time position is centered across
    the batch separately; time positions are never treated as extra samples.
    Singleton batches and a one-dimensional branch have no estimable
    off-diagonal correlation and return a differentiable zero. The unchanged
    v1 variance loss remains responsible for constant features.
    """
    # Disabling autocast is essential: float() alone does not keep matmul FP32.
    with torch.autocast(device_type=linear.device.type, enabled=False):
        samples = linear.float().transpose(0, 1)
        if samples.shape[1] < 2 or samples.shape[-1] < 2:
            return samples.sum() * 0.0
        centered = samples - samples.mean(dim=1, keepdim=True)
        variance = centered.square().mean(dim=1, keepdim=True)
        standardized = centered / variance.clamp_min(eps).sqrt()
        correlation = standardized.transpose(1, 2) @ standardized / samples.shape[1]
        d = samples.shape[-1]
        off_diagonal = ~torch.eye(d, dtype=torch.bool, device=linear.device)
        return correlation[:, off_diagonal].square().mean()


@torch.no_grad()
def correlation_diagnostics(linear: torch.Tensor, eps: float = 1e-4) -> dict:
    """Actual sample support and redundancy; no distributional guarantee."""
    with torch.autocast(device_type=linear.device.type, enabled=False):
        x = linear.detach().float().transpose(0, 1)
        centered = x - x.mean(dim=1, keepdim=True)
        variance = centered.square().mean(dim=1)
        standardized = centered / variance.clamp_min(eps).sqrt()[:, None]
        corr = standardized.transpose(1, 2) @ standardized / x.shape[1]
        d = x.shape[-1]
        if x.shape[1] >= 2 and d >= 2:
            offdiag = corr[:, ~torch.eye(d, dtype=torch.bool, device=x.device)]
            absolute = offdiag.abs().mean()
        else:
            absolute = x.new_zeros(())
        return {
            "linear_correlation_abs_mean": absolute,
            "linear_correlation_batch_std_min": variance.sqrt().min(),
            "linear_correlation_samples": x.new_tensor(x.shape[1]),
            "linear_correlation_estimable": x.new_tensor(int(x.shape[1] >= 2 and d >= 2)),
        }
