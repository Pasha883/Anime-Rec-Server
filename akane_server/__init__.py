"""Self-contained, zero-Ruby-dependency production server for AKANE-v2.

Supports both Pure-NumPy + `mmap` (`numpy_engine.py`, zero `torch` dependency!)
and PyTorch CPU / FP16 CUDA Graphs (`engine.py`) via `AkaneEngine(..., backend=...)`.
"""
from __future__ import annotations

from .catalog_store import Catalog, CatalogStore, DOMAINS, FRANCHISE_RELATIONS, norm_title
from .numpy_engine import (
    AkaneEngine,
    AkaneNumpyEngine,
    BaseAkaneEngine,
    exact_constrained_dp,
    get_process_memory_mb,
    is_numpy_bundle_path,
)
from .server import create_wsgi_app, run_server

__version__ = "2.1.0"

__all__ = [
    "AkaneEngine",
    "AkaneNumpyEngine",
    "BaseAkaneEngine",
    "Catalog",
    "CatalogStore",
    "DOMAINS",
    "FRANCHISE_RELATIONS",
    "__version__",
    "create_wsgi_app",
    "exact_constrained_dp",
    "get_process_memory_mb",
    "is_numpy_bundle_path",
    "norm_title",
    "run_server",
]
