"""LiNDJEPA encoder, linear/nonlinear prediction and autoregressive rollout."""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn



def split_latent(z: torch.Tensor, linear_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    return z[..., :linear_dim], z[..., linear_dim:]


def compose_latent(linear: torch.Tensor, nonlinear: torch.Tensor) -> torch.Tensor:
    return torch.cat((linear, nonlinear), dim=-1)


class LiNDJEPA(nn.Module):
    def __init__(self, encoder: nn.Module, action_encoder: nn.Module,
                 projector: nn.Module, linear_dynamics: nn.Module,
                 nonlinear_predictor: nn.Module, latent_dim: int = 192,
                 linear_dim: int = 48):
        super().__init__()
        self.encoder = encoder
        self.action_encoder = action_encoder
        self.projector = projector
        self.linear_dynamics = linear_dynamics
        self.nonlinear_predictor = nonlinear_predictor
        self.latent_dim = latent_dim
        self.linear_dim = linear_dim

    def encode(self, info: dict) -> dict:
        pixels = info["pixels"].float()
        batch_size = pixels.shape[0]
        pixels = rearrange(pixels, "b t ... -> (b t) ...")
        features = self.encoder(pixels, interpolate_pos_encoding=True).last_hidden_state[:, 0]
        z = self.projector(features)
        info["emb"] = rearrange(z, "(b t) d -> b t d", b=batch_size)
        info["linear"], info["nonlinear"] = split_latent(info["emb"], self.linear_dim)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb: torch.Tensor, action: torch.Tensor,
                act_emb: torch.Tensor | None = None) -> torch.Tensor:
        linear, nonlinear = split_latent(emb, self.linear_dim)
        if act_emb is None:
            act_emb = self.action_encoder(action)
        linear_next = self.linear_dynamics(linear, action.float())
        nonlinear_next = self.nonlinear_predictor(
            nonlinear, act_emb)
        return compose_latent(linear_next, nonlinear_next)

    def rollout(self, info: dict, action_sequence: torch.Tensor,
                history_size: int | None = None) -> dict:
        """CEM-compatible autoregressive rollout of candidate action plans."""
        configured_history = self.nonlinear_predictor.history_size
        history_size = configured_history if history_size is None else history_size
        if not 1 <= history_size <= configured_history:
            raise ValueError("rollout history must not exceed the trained predictor context")
        batch_size, samples, horizon = action_sequence.shape[:3]
        history = info["pixels"].shape[2]
        if history > configured_history:
            raise ValueError("observation history exceeds trained predictor context")
        if horizon < history:
            raise ValueError("action horizon must cover the observation history")
        past_actions, future_actions = torch.split(
            action_sequence, [history, horizon - history], dim=2
        )
        initial = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        initial["action"] = past_actions[:, 0]
        initial = self.encode(initial)
        emb = initial["emb"].unsqueeze(1).expand(batch_size, samples, -1, -1)
        emb = rearrange(emb, "b s ... -> (b s) ...").clone()
        act = rearrange(past_actions, "b s ... -> (b s) ...")
        future_actions = rearrange(future_actions, "b s ... -> (b s) ...")

        for t in range(horizon - history + 1):
            predicted = self.predict(emb[:, -history_size:], act[:, -history_size:])[:, -1:]
            emb = torch.cat((emb, predicted), dim=1)
            if t < horizon - history:
                act = torch.cat((act, future_actions[:, t:t + 1]), dim=1)
        info["predicted_emb"] = rearrange(emb, "(b s) t d -> b s t d", b=batch_size, s=samples)
        return info

    def criterion(self, info: dict) -> torch.Tensor:
        predicted = info["predicted_emb"][..., -1, :]
        goal = info["goal_emb"].detach()
        if goal.ndim == 4:
            goal = goal[..., -1, :]
        elif goal.ndim == 3:
            goal = goal[:, -1, :].unsqueeze(1)
        elif goal.ndim == 2:
            goal = goal.unsqueeze(1)
        else:
            raise ValueError("goal_emb must have shape (B, D), (B, T, D) or (B, S, T, D)")
        return F.mse_loss(predicted, goal.expand_as(predicted), reduction="none").sum(dim=-1)

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        device = next(self.parameters()).device
        for key, value in list(info_dict.items()):
            if torch.is_tensor(value):
                info_dict[key] = value.to(device)
        goal = {key: value[:, 0] for key, value in info_dict.items() if torch.is_tensor(value)}
        goal["pixels"] = goal["goal"]
        for key in list(goal):
            if key.startswith("goal_"):
                goal[key[5:]] = goal.pop(key)
        goal.pop("action", None)
        info_dict["goal_emb"] = self.encode(goal)["emb"]
        return self.criterion(self.rollout(info_dict, action_candidates.to(device)))

