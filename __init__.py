__all__ = [
    "HyperGPConfig",
    "evaluate_dataset",
    "load_manifest",
    "load_model",
    "predict_single",
]


def __getattr__(name):
    if name == "HyperGPConfig":
        from .core.config import HyperGPConfig

        return HyperGPConfig
    if name in __all__:
        from importlib import import_module

        api = import_module(".api", __name__)
        return getattr(api, name)
    raise AttributeError(f"module 'hypergp' has no attribute {name!r}")
