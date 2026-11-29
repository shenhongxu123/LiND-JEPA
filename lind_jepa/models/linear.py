"""Direct action-conditioned linear prediction of linear features."""

import torch
from torch import nn


class LinearDynamics(nn.Module):
    """s_next = (K_0 + eta * sum_j a_j K_j) s, with column-vector convention."""

    def __init__(self, linear_dim: int, action_dim: int, eta: float = 1.0):
        super().__init__()
        self.linear_dim = linear_dim
        self.action_dim = action_dim
        self.eta = float(eta)
        self.k0 = nn.Parameter(torch.eye(linear_dim))
        self.k_action = nn.Parameter(torch.zeros(action_dim, linear_dim, linear_dim))

    def action_generator(self, action: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...j,jkl->...kl", action, self.k_action)

    def transition_matrix(self, action: torch.Tensor) -> torch.Tensor:
        return self.k0.to(dtype=action.dtype) + self.eta * self.action_generator(action)

    def forward(self, linear: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...kl,...l->...k", self.transition_matrix(action), linear)

    @torch.no_grad()
    def action_sensitivity(self, linear: torch.Tensor) -> torch.Tensor:
        jacobian = self.eta * torch.einsum("jkl,...l->...kj", self.k_action, linear)
        return torch.linalg.vector_norm(jacobian, dim=(-2, -1)).mean()

