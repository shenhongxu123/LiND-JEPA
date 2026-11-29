"""LiNDJEPA: linear linear dynamics and nonlinear-only Transformer prediction."""

__version__ = "0.1.0"


def __getattr__(name):
    if name in ("LiNDJEPA", "build_model"):
        from .models import LiNDJEPA, build_model
        return {"LiNDJEPA": LiNDJEPA, "build_model": build_model}[name]
    raise AttributeError(name)


__all__ = ["LiNDJEPA", "build_model"]
