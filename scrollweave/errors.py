"""Public exception hierarchy for ScrollWeave.

Each exception also inherits from the matching built-in category (ValueError,
OSError or RuntimeError), so existing handlers keep working while callers can
catch the more specific classes.
"""

from __future__ import annotations


class ScrollWeaveError(Exception):
    """Base class for all ScrollWeave-specific failures."""


class InvalidArgumentError(ScrollWeaveError, ValueError):
    """A public API argument is invalid or inconsistent."""


class LimitError(ScrollWeaveError, ValueError):
    """A documented size, count or allocation limit was exceeded."""


class UnsupportedError(ScrollWeaveError, ValueError):
    """Raised for an unsupported operation or format."""


class UnsupportedFormatError(UnsupportedError):
    """Unsupported image codec or output format."""


class ImageError(ScrollWeaveError):
    """Base class for image read/write failures."""


class ImageIOError(ImageError, OSError):
    """An image could not be opened, created or written."""


class ImageFormatError(ImageError, ValueError):
    """Image bytes are corrupt or do not match the claimed format."""


class NativeError(ScrollWeaveError, RuntimeError):
    """The native Rust engine reported a non-input failure."""


class NativeUnavailable(NativeError):
    """The native Rust shared library is missing or incompatible."""


class InternalError(NativeError):
    """An unexpected native-engine invariant or panic occurred."""
