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


def deprecate_positional_arguments(removed_in: str) -> Callable[[Callable[..., Any]], Any]:
    def decorator(func: Any) -> Any:
        parameters = inspect.signature(func).parameters.values()
        positional_count = sum(
            parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            for parameter in parameters
        )
        keyword_only_names = [
            parameter.name for parameter in parameters if parameter.kind == parameter.KEYWORD_ONLY
        ]

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            extra_args = args[positional_count:]
            if extra_args:
                if len(extra_args) > len(keyword_only_names):
                    raise TypeError(
                        f"{func.__qualname__}() takes {positional_count + len(keyword_only_names)} "
                        f"positional arguments but {len(args)} were given"
                    )
                for name, value in zip(keyword_only_names, extra_args, strict=False):
                    if name in kwargs:
                        raise TypeError(
                            f"{func.__qualname__}() got multiple values for argument '{name}'"
                        )
                    kwargs[name] = value
                deprecate_with_replacement(
                    f"Passing positional arguments to {func.__qualname__}()",
                    "keyword arguments",
                    removed_in,
                )
            return func(*args[:positional_count], **kwargs)

        return wrapper

    return decorator
