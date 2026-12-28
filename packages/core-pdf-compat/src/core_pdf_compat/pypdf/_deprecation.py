"""The warnings pypdf gives for what it will remove, worded as pypdf words them."""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable
from typing import Any, NoReturn

from .errors import DeprecationError


def deprecation(msg: str) -> NoReturn:
    raise DeprecationError(msg)


def deprecation_with_replacement(old_name: str, new_name: str, removed_in: str) -> NoReturn:
    deprecation(
        f"{old_name} is deprecated and was removed in pypdf {removed_in}. Use {new_name} instead."
    )


def deprecation_no_replacement(name: str, removed_in: str) -> NoReturn:
    deprecation(f"{name} is deprecated and was removed in pypdf {removed_in}.")


def deprecate(message: str, stacklevel: int = 3) -> None:
    warnings.warn(message, DeprecationWarning, stacklevel=stacklevel)


def deprecate_with_replacement(old_name: str, new_name: str, removed_in: str) -> None:
    """Warn that a feature will be removed and has a replacement."""
    deprecate(
        f"{old_name} is deprecated and will be removed in pypdf {removed_in}. "
        f"Use {new_name} instead.",
        4,
    )


def deprecate_no_replacement(name: str, removed_in: str) -> None:
    """Warn that a feature will be removed without a replacement."""
    deprecate(f"{name} is deprecated and will be removed in pypdf {removed_in}.", 4)


def deprecate_positional_arguments(
    removed_in: str, name: str | None = None
) -> Callable[[Callable[..., Any]], Any]:
    """For a function whose parameters became keyword-only: take positional arguments for
    them, in the order of the signature, and warn. `name` is the name to warn with, for a
    method defined in a mixin of the class pypdf has it in."""

    def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
        parameters = inspect.signature(function).parameters.values()
        positional_count = sum(
            parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            for parameter in parameters
        )
        keyword_only = [
            parameter.name for parameter in parameters if parameter.kind == parameter.KEYWORD_ONLY
        ]
        shown = getattr(function, "__qualname__", "") if name is None else name

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            extra = args[positional_count:]
            if extra:
                if len(extra) > len(keyword_only):
                    raise TypeError(
                        f"{shown}() takes {positional_count + len(keyword_only)} "
                        f"positional arguments but {len(args)} were given"
                    )
                for parameter, value in zip(keyword_only, extra, strict=False):
                    if parameter in kwargs:
                        raise TypeError(f"{shown}() got multiple values for argument '{parameter}'")
                    kwargs[parameter] = value
                deprecate_with_replacement(
                    f"Passing positional arguments to {shown}()", "keyword arguments", removed_in
                )
            return function(*args[:positional_count], **kwargs)

        return wrapper

    return decorator
