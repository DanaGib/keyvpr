"""Import third-party modules whose top-level names collide.

Both vendored baselines ship a top-level `network` module and a `backbone`
package, so whichever is imported first would otherwise win for the rest of the
process. Imports here are performed with those names evicted from the module
cache and restored afterwards.

Already-constructed models are unaffected by the restore: Python objects hold
references to their classes directly, not by looking them up in sys.modules.
"""
import importlib
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Dict, Iterator, List, Sequence

COLLIDING_NAMES = ("network", "backbone")


def _cached_matching(names: Sequence[str]) -> List[str]:
    """Return cached module names equal to, or submodules of, the given names."""
    prefixes = tuple(f"{name}." for name in names)
    return [
        module for module in list(sys.modules)
        if module in names or module.startswith(prefixes)
    ]


@contextmanager
def _cache_isolated(names: Sequence[str]) -> Iterator[None]:
    """Evict the named modules for the duration of the block, then restore them."""
    saved: Dict[str, ModuleType] = {
        name: sys.modules[name] for name in _cached_matching(names)
    }
    for name in saved:
        del sys.modules[name]
    try:
        yield
    finally:
        for name in _cached_matching(names):
            del sys.modules[name]
        sys.modules.update(saved)


def import_from(
    source_dir: Path, module_name: str, names: Sequence[str] = COLLIDING_NAMES
) -> ModuleType:
    """Import a module from source_dir without polluting the module cache.

    Args:
        source_dir: Directory to import from, prepended to sys.path.
        module_name: Top-level module to import, e.g. "network".
        names: Module names to isolate while importing.

    Returns:
        The imported module. It is usable normally, but is not left in
        sys.modules, so a later import of the same name resolves afresh.
    """
    with _cache_isolated(names):
        sys.path.insert(0, str(source_dir))
        try:
            return importlib.import_module(module_name)
        finally:
            sys.path.remove(str(source_dir))
