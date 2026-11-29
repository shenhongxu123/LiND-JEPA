"""Nonlinear-only causal Transformer with an outer residual prediction head."""
import torch
from torch import nn
from .layers import ARPredictor, MLP


class NonlinearPredictor(nn.Module):
    def __init__(self, latent_dim: int = 192, linear_dim: int = 48,
                 action_embed_dim: int = 192, history_size: int = 3,
                 depth: int = 6, heads: int = 16, mlp_dim: int = 2048,
                 dim_head: int = 64, dropout: float = 0.1,
                 emb_dropout: float = 0.0, hidden_dim: int = 192):
        super().__init__()
        self.history_size = int(history_size)
        self.nonlinear_dim = latent_dim - linear_dim
        self.hidden_dim = int(hidden_dim)
        self.predictor = ARPredictor(
            num_frames=history_size, input_dim=self.nonlinear_dim, hidden_dim=self.hidden_dim,
            output_dim=self.nonlinear_dim, cond_input_dim=action_embed_dim,
            depth=depth, heads=heads, mlp_dim=mlp_dim, dim_head=dim_head,
            dropout=dropout, emb_dropout=emb_dropout,
        )
        self.pred_proj = MLP(input_dim=self.nonlinear_dim, hidden_dim=2048,
                             output_dim=self.nonlinear_dim, norm_fn=nn.BatchNorm1d)

    def forward(self, nonlinear_history: torch.Tensor,
                action_embedding: torch.Tensor) -> torch.Tensor:
        prediction = self.predictor(nonlinear_history, action_embedding)
        b, t, d = prediction.shape
        prediction = self.pred_proj(prediction.reshape(b * t, d)).reshape(b, t, self.nonlinear_dim)
        return nonlinear_history + prediction
