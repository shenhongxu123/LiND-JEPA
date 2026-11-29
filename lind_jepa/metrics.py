"""Detached scalar diagnostics for latent representations and one-step predictions."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def feature_metrics(
    latent: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    partitions: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Track feature scale, diversity, motion and prediction alignment.

    Inputs have shape (batch, time, feature). Statistics use float32 so BF16
    training does not quantize small variances or cosine similarities.
    """
    def scale(name: str, values: torch.Tensor) -> dict[str, torch.Tensor]:
        values = values.detach().float()
        samples = values.reshape(-1, values.shape[-1])
        return {
            f"features/{name}_norm": torch.linalg.vector_norm(values, dim=-1).mean(),
            f"features/{name}_dim_std": samples.std(dim=0, unbiased=False).mean(),
            f"features/{name}_step_norm": (
                torch.linalg.vector_norm(values[:, 1:] - values[:, :-1], dim=-1).mean()
                if values.shape[1] > 1 else values.new_zeros(())
            ),
        }

    prediction = prediction.detach().float()
    target = target.detach().float()
    result = scale("latent", latent)
    result["features/pred_norm"] = torch.linalg.vector_norm(prediction, dim=-1).mean()
    result["features/target_norm"] = torch.linalg.vector_norm(target, dim=-1).mean()
    result["features/pred_target_cosine"] = F.cosine_similarity(
        prediction, target, dim=-1).mean()
    for name, (part, part_pred, part_target) in (partitions or {}).items():
        if part.shape[-1] == 0:
            continue
        result.update(scale(name, part))
        part_pred = part_pred.detach().float()
        part_target = part_target.detach().float()
        result[f"features/{name}_pred_mse"] = F.mse_loss(part_pred, part_target)
        result[f"features/{name}_pred_target_cosine"] = F.cosine_similarity(
            part_pred, part_target, dim=-1).mean()
    return result
