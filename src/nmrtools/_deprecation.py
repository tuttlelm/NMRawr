# SPDX-License-Identifier: GPL-3.0-or-later
"""Deprecated names, kept working with a warning.

The peak table column ``sample`` became ``peaklist`` (Dec 2026; ``docs/GUI.md``, "Names"): it
holds the peak list's name, and "sample" is kept for the sample itself. The functions,
arguments and attributes named after the column were renamed with it. The old names still work
and warn with `NmrtoolsDeprecationWarning`.
"""

from __future__ import annotations

import functools
import os
import sys
import warnings
from collections.abc import Callable

__all__ = ["NmrtoolsDeprecationWarning", "deprecated_alias", "renamed_kwargs", "warn_deprecated"]

_PACKAGE = os.path.dirname(os.path.abspath(__file__)) + os.sep


class NmrtoolsDeprecationWarning(FutureWarning):
    """A name that nmrtools has renamed. A FutureWarning, so that scripts and notebooks show it
    by default."""


def warn_deprecated(message: str) -> None:
    """Warn with `NmrtoolsDeprecationWarning`, attributed to the first caller outside nmrtools
    (the line of the script that used the old name)."""
    frame = sys._getframe(1)
    level = 2
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(_PACKAGE):
        frame = frame.f_back
        level += 1
    warnings.warn(message, NmrtoolsDeprecationWarning, stacklevel=level)


def renamed_kwargs(**renames: str) -> Callable[[Callable], Callable]:
    """Decorator: accept the old keyword arguments (``old="new"``) with a warning."""

    def decorate(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old, new in renames.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(f"{func.__name__}() got both {old!r} and {new!r}")
                    warn_deprecated(f"{func.__name__}(): the argument {old!r} is now {new!r}")
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        return wrapper

    return decorate


def deprecated_alias(func: Callable, old_name: str) -> Callable:
    """The function ``func`` under its former name, warning when called."""

    @functools.wraps(func)
    def alias(*args, **kwargs):
        warn_deprecated(f"{old_name}() is now {func.__name__}()")
        return func(*args, **kwargs)

    alias.__name__ = alias.__qualname__ = old_name
    alias.__doc__ = f"Deprecated name of `{func.__name__}`."
    return alias
