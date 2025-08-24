# app/utils/registry.py
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import sys
import traceback
from types import ModuleType
from typing import Dict, Type, Any, Iterable, Tuple

# Try both layouts (run as `python -m app.main` or `streamlit run app/main.py`)
STRATEGIES_PKG_CANDIDATES = ("strategies", "app.strategies")

# Keep the last import errors so the UI can show them
_LAST_IMPORT_ERRORS: Dict[str, str] = {}

__all__ = [
    "get_strategies",
    "get_strategy_import_errors",
    "reload_strategies_package",
]


# ------------------- helpers -------------------

def _resolve_strategies_pkg() -> str | None:
    for name in STRATEGIES_PKG_CANDIDATES:
        if importlib.util.find_spec(name) is not None:
            return name
    return None


def _iter_strategy_module_names() -> Iterable[str]:
    """Yield fully-qualified module names for every module in the strategies package."""
    pkg_name = _resolve_strategies_pkg()
    if not pkg_name:
        return []

    try:
        pkg = importlib.import_module(pkg_name)
    except ModuleNotFoundError:
        return []

    if not hasattr(pkg, "__path__"):
        return []

    out = []
    for m in pkgutil.iter_modules(pkg.__path__):
        # Skip private and the abstract base module
        if m.name.startswith("_") or m.name == "base":
            continue
        out.append(f"{pkg_name}.{m.name}")
    return out


def _load_base_strategy():
    """Return (BaseStrategy class, module_name) if importable, else (None, None)."""
    for cand in ("strategies.base", "app.strategies.base"):
        try:
            mod = importlib.import_module(cand)
            Base = getattr(mod, "Strategy", None)
            if isinstance(Base, type):
                return Base, cand
        except Exception:
            continue
    return None, None


def _is_concrete_strategy(cls: Any, Base: Any) -> bool:
    """
    True if `cls` is a subclass of Base Strategy whose `generate`
    method is overridden (i.e., not the abstract one that raises).
    """
    if not (isinstance(cls, type) and isinstance(Base, type)):
        return False
    if not issubclass(cls, Base):
        return False
    if cls is Base:
        return False
    # Require an override of Base.generate
    try:
        return cls.generate is not Base.generate
    except Exception:
        return False


def _discover_strategy_classes(mod: ModuleType, Base: Any) -> Dict[str, Any]:
    """
    Discover strategy classes/instances inside a module.

    Priority:
      1) If module defines __all_strategies__ (list/dict), use it (but still filter for concretes).
      2) Otherwise, auto-discover all concrete subclasses of Base Strategy.
    """
    out: Dict[str, Any] = {}

    # 1) Explicit export
    explicit = getattr(mod, "__all_strategies__", None)
    if isinstance(explicit, dict):
        for name, obj in explicit.items():
            if isinstance(obj, type) and _is_concrete_strategy(obj, Base):
                out[name] = obj
            elif isinstance(obj, Base) and obj.__class__ is not Base and obj.generate.__func__ is not Base.generate:  # type: ignore[attr-defined]
                out[name] = obj
    elif isinstance(explicit, (list, tuple)):
        for obj in explicit:
            if isinstance(obj, type) and _is_concrete_strategy(obj, Base):
                name = getattr(obj, "name", getattr(obj, "STRATEGY_NAME", obj.__name__))
                out[name] = obj
            elif isinstance(obj, Base) and obj.__class__ is not Base and obj.generate.__func__ is not Base.generate:  # type: ignore[attr-defined]
                name = getattr(obj, "name", getattr(obj.__class__, "STRATEGY_NAME", obj.__class__.__name__))
                out[name] = obj
    if out:
        return out

    # 2) Heuristic discovery: any concrete subclass of Base in the module
    for attr_name, obj in vars(mod).items():
        if isinstance(obj, type) and _is_concrete_strategy(obj, Base):
            name = getattr(obj, "name", getattr(obj, "STRATEGY_NAME", obj.__name__))
            out[name] = obj

    return out


# ------------------- public API -------------------

def get_strategies() -> Dict[str, Any]:
    """
    Import every module in the strategies package and collect concrete strategies.
    Returns a dict: {strategy_name: strategy_class_or_instance}
    """
    strategies: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    Base, _ = _load_base_strategy()

    for fqmn in _iter_strategy_module_names():
        try:
            mod = importlib.import_module(fqmn)
            discovered = _discover_strategy_classes(mod, Base)
            strategies.update(discovered)
        except Exception:
            errors[fqmn] = traceback.format_exc()

    _LAST_IMPORT_ERRORS.clear()
    _LAST_IMPORT_ERRORS.update(errors)
    return strategies


def get_strategy_import_errors() -> Dict[str, str]:
    """Return a copy of the last import errors collected by get_strategies()."""
    return dict(_LAST_IMPORT_ERRORS)


def reload_strategies_package() -> bool:
    """
    Hard-reload the 'strategies' package (or 'app.strategies') and submodules.
    Returns True if the package was (re)loaded, False if not found.
    """
    pkg_name = _resolve_strategies_pkg()
    if not pkg_name:
        return False
    try:
        if pkg_name in sys.modules:
            for name in list(sys.modules.keys()):
                if name == pkg_name or name.startswith(pkg_name + "."):
                    del sys.modules[name]
        importlib.invalidate_caches()
        importlib.import_module(pkg_name)
        # populate and capture any import errors
        get_strategies()
        return True
    except ModuleNotFoundError:
        return False
