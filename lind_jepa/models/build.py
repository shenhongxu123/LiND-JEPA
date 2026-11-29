"""Construct the original ViT-tiny, projectors and LiNDJEPA predictors."""
import torch
from transformers import ViTConfig, ViTModel
from .layers import Embedder, MLP
from .linear import LinearDynamics
from .nonlinear import NonlinearPredictor
from .model import LiNDJEPA


def build_model(config: dict, action_dim: int) -> LiNDJEPA:
    wm, training = config["wm"], config["training"]
    encoder = ViTModel(ViTConfig(
        hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
        intermediate_size=768, image_size=training["img_size"],
        patch_size=training["patch_size"],
    ), add_pooling_layer=False, use_mask_token=False)
    encoder.config.interpolate_pos_encoding = True
    blocked_action_dim = int(action_dim) * int(training["frameskip"])
    linear_dim = int(wm["linear_dim"])
    predictor = dict(config["predictor"])
    # Preserve the SF baseline construction order and random initialization.
    model = LiNDJEPA(
        encoder=encoder,
        action_encoder=Embedder(input_dim=blocked_action_dim, emb_dim=192),
        projector=MLP(input_dim=192, hidden_dim=2048, output_dim=192,
                      norm_fn=torch.nn.BatchNorm1d),
        linear_dynamics=LinearDynamics(linear_dim, blocked_action_dim, eta=wm["eta"]),
        nonlinear_predictor=NonlinearPredictor(
            latent_dim=192, linear_dim=linear_dim, action_embed_dim=192,
            history_size=wm["history_size"],
            **predictor,
        ), latent_dim=192, linear_dim=linear_dim,
    )
    return model
