"""Portable defaults for the single LiNDJEPA method."""
from copy import deepcopy
import math
import os
from pathlib import Path
import yaml
from .io import digest

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
ENVS = ("pusht", "tworoom", "reacher", "cube")
DATA_FILES = dict(pusht="pusht_expert_train.h5", tworoom="tworoom.h5",
                  reacher="reacher.h5", cube="ogbench/cube_single_expert.h5")


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def merge(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def resolve(env, *, seed=0, data_root=None):
    defaults = load_yaml(CONFIG_DIR / "default.yaml")
    cfg = deepcopy(defaults)
    # Only the published environment-specific defaults are supported.
    merge(cfg, defaults["environment_overrides"][env])
    cfg["method"] = "lind_jepa"
    training, wm = cfg["training"], cfg["wm"]
    if not 0 < wm["linear_dim"] < 192 or wm["embed_dim"] != 192:
        raise ValueError("Require embed_dim=192 and 0 < linear_dim < 192")
    hidden_dim = cfg["predictor"].get("hidden_dim")
    if (isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1):
        raise ValueError("predictor.hidden_dim must be a positive integer")
    if training["num_preds"] != 1 or wm["num_preds"] != 1:
        raise ValueError("LiNDJEPA requires one-step prediction")
    wm["history_size"] = training["history_size"]
    if not math.isfinite(wm["eta"]) or wm["eta"] <= 0:
        raise ValueError("eta must be finite and positive")
    training["pixel_cache_root"] = str(Path(training["pixel_cache_root"]).expanduser().resolve())
    root = Path(data_root or os.environ.get("LIND_JEPA_DATA_ROOT", "data")).expanduser().resolve()
    path = root / DATA_FILES[env]
    if env == "cube" and not path.exists():
        path = root / "cube_single_expert.h5"
    cfg.update(environment=env, seed=int(seed), data_path=str(path),
               protocol_sha256=digest(defaults))
    return cfg
