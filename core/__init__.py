__all__ = ["calculate_risk", "concordance_index"]


def __getattr__(name):
    if name in __all__:
        from importlib import import_module

        metrics = import_module(".metrics", __name__)
        return getattr(metrics, name)
    raise AttributeError(f"module 'hypergp.core' has no attribute {name!r}")
