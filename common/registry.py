from typing import Dict, Type

class BaseRunner:
    def predict(self, question, options, pil_image) -> str:
        raise NotImplementedError

_REGISTRY: Dict[str, Type[BaseRunner]] = {}

def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        return cls
    return deco

def get_runner(name: str) -> Type[BaseRunner]:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Registered: {list(_REGISTRY)}")
    return _REGISTRY[name]
