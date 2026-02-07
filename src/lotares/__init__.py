"""LoTaReS package metadata."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("lotares")
except PackageNotFoundError:
    __version__ = "unknown"
