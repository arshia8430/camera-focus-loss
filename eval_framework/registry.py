"""Independent registries for metrics and dataset adapters."""
from __future__ import annotations

from typing import Callable, Dict, Generic, Iterable, List, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Simple name -> factory registry supporting aliases and category listing."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: Dict[str, T] = {}
        self._aliases: Dict[str, str] = {}

    def register(self, name: str, item: T, aliases: Iterable[str] = ()) -> T:
        self._items[name] = item
        self._aliases[self._norm(name)] = name
        for alias in aliases:
            self._aliases[self._norm(alias)] = name
        return item

    def resolve_name(self, name: str) -> str:
        key = self._norm(name)
        if key in self._aliases:
            return self._aliases[key]
        if name in self._items:
            return name
        raise KeyError(f"Unknown {self.kind} '{name}'. Available: {sorted(self._items)}")

    def get(self, name: str) -> T:
        return self._items[self.resolve_name(name)]

    def has(self, name: str) -> bool:
        return name in self._items or self._norm(name) in self._aliases

    def names(self) -> List[str]:
        return list(self._items.keys())

    def items(self):
        return self._items.items()

    @staticmethod
    def _norm(name: str) -> str:
        return name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")


METRIC_REGISTRY: Registry = Registry("metric")
DATASET_REGISTRY: Registry = Registry("dataset")


def register_metric(name: str, aliases: Iterable[str] = ()) -> Callable[[T], T]:
    def decorator(obj: T) -> T:
        return METRIC_REGISTRY.register(name, obj, aliases=aliases)

    return decorator


def register_dataset(name: str, aliases: Iterable[str] = ()) -> Callable[[T], T]:
    def decorator(obj: T) -> T:
        return DATASET_REGISTRY.register(name, obj, aliases=aliases)

    return decorator
