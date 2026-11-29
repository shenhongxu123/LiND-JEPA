"""Single-step JEPA with Nonlinear SIGReg, Linear variance and Linear correlation."""
import torch
import torch.nn.functional as F
from .models.layers import SIGReg
from .metrics import feature_metrics
from .losses import (latent_diagnostics, linear_variance_loss,
                     linear_correlation_loss, correlation_diagnostics)


class TrainingModule(torch.nn.Module):
    def __init__(self, model, config: dict):
        super().__init__()
        self.model = model
        self.sigreg = SIGReg(**config["loss"]["sigreg"]["kwargs"])
        self.config = config

    def forward(self, batch: dict, stage: str = "train", step: int = 0, total_steps: int = 1):
        # Progress does not alter the objective: correlation has a fixed weight.
        batch["action"] = torch.nan_to_num(batch["action"], nan=0.0)
        output = self.model.encode(batch)
        z = output["emb"]
        history = self.config["wm"]["history_size"]
        if z.shape[1] != history + 1:
            raise ValueError("LiND-JEPA training expects history_size + 1 frames")
        linear, nonlinear = z[..., :self.model.linear_dim], z[..., self.model.linear_dim:]
        prediction = self.model.predict(z[:, :history], batch["action"][:, :history],
                                        output["act_emb"][:, :history])
        cfg = self.config["loss"]
        losses = dict(
            pred_loss=F.mse_loss(prediction, z[:, 1:]),
            sigreg_loss=self.sigreg(nonlinear.transpose(0, 1)),
            linear_variance_loss=linear_variance_loss(linear, gamma=float(cfg["variance"]["gamma"])),
            linear_correlation_loss=linear_correlation_loss(linear, eps=float(cfg["linear_correlation"]["eps"])),
        )
        base = (losses["pred_loss"] + float(cfg["sigreg"]["weight"]) * losses["sigreg_loss"]
                + float(cfg["variance"]["weight"]) * losses["linear_variance_loss"])
        loss = base + float(cfg["linear_correlation"]["weight"]) * losses["linear_correlation_loss"]
        metrics = {key: value.detach() for key, value in losses.items()}
        metrics.update(loss=loss.detach(), base_loss=base.detach())
        for name, key in [("sigreg", "sigreg_loss"), ("variance", "linear_variance_loss"),
                          ("linear_correlation", "linear_correlation_loss")]:
            metrics[f"weighted_{key}"] = float(cfg[name]["weight"]) * losses[key].detach()
        metrics["linear_correlation_weight"] = linear.new_tensor(cfg["linear_correlation"]["weight"], dtype=torch.float32)
        metrics.update(latent_diagnostics(linear, nonlinear, self.model.linear_dynamics))
        metrics.update(correlation_diagnostics(linear, float(cfg["linear_correlation"]["eps"])))
        target = z[:, 1:]
        metrics.update(feature_metrics(z, prediction, target, partitions={
            "linear": (linear, prediction[..., :self.model.linear_dim], target[..., :self.model.linear_dim]),
            "nonlinear": (nonlinear, prediction[..., self.model.linear_dim:], target[..., self.model.linear_dim:]),
        }))
        return loss, metrics
