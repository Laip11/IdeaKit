"""Plugin registry for open-source preset methods and user-defined custom operators."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ideakit.core.operator import BaseOperator


@dataclass(frozen=True)
class MethodSpec:
    """Metadata and builder for a registered ideation method."""

    name: str
    venue: str
    official_repo: str
    engine_type: str
    description: str
    builder: Callable[..., BaseOperator]


_OPERATOR_REGISTRY: dict[str, type[BaseOperator]] = {}
_METHOD_REGISTRY: dict[str, MethodSpec] = {}


def register_operator(name: str | None = None) -> Callable[[type[BaseOperator]], type[BaseOperator]]:
    """Decorator allowing users to register custom atomic operators in ~10 lines of code."""

    def decorator(cls: type[BaseOperator]) -> type[BaseOperator]:
        op_name = name or getattr(cls, "name", cls.__name__)
        cls.name = op_name
        _OPERATOR_REGISTRY[op_name] = cls
        return cls

    return decorator


def register_method(
    name: str,
    *,
    venue: str,
    official_repo: str,
    engine_type: str,
    description: str = "",
) -> Callable[[Callable[..., BaseOperator]], Callable[..., BaseOperator]]:
    """Decorator registering an open-source method preset factory."""

    def decorator(builder: Callable[..., BaseOperator]) -> Callable[..., BaseOperator]:
        _METHOD_REGISTRY[name] = MethodSpec(
            name=name,
            venue=venue,
            official_repo=official_repo,
            engine_type=engine_type,
            description=description,
            builder=builder,
        )
        return builder

    return decorator


def list_operators() -> list[str]:
    return sorted(_OPERATOR_REGISTRY.keys())


def list_methods() -> list[MethodSpec]:
    return [_METHOD_REGISTRY[k] for k in sorted(_METHOD_REGISTRY.keys())]


def get_operator_cls(name: str) -> type[BaseOperator]:
    if name not in _OPERATOR_REGISTRY:
        raise KeyError(f"Unknown operator '{name}'. Registered: {list_operators()}")
    return _OPERATOR_REGISTRY[name]


def get_method_spec(name: str) -> MethodSpec:
    if name not in _METHOD_REGISTRY:
        raise KeyError(f"Unknown method '{name}'. Registered: {[m.name for m in list_methods()]}")
    return _METHOD_REGISTRY[name]
