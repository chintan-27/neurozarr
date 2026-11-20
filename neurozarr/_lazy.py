"""Third-party packages loaded on first use, not at ``import neurozarr``.

Icechunk (with zarr under it) and pandas were 370 + 180 of the 520 ms ``import neurozarr``
took, and searching or reading a local store needs neither: the catalog and the chunks are
read from Icechunk's files directly (direct.py). ``lazy(name)`` puts a module in
``sys.modules`` that loads itself the first time one of its attributes is used, so
``import zarr`` anywhere stays free until zarr is really needed.
"""

import importlib.util
import sys
from types import ModuleType


def lazy(name: str) -> ModuleType:
	"""``name``, loaded on first attribute use (as it is, if something already imported it)."""
	if name in sys.modules:
		return sys.modules[name]
	spec = importlib.util.find_spec(name)
	if spec is None or spec.loader is None:
		raise ModuleNotFoundError(name)
	loader = importlib.util.LazyLoader(spec.loader)
	spec.loader = loader
	module = importlib.util.module_from_spec(spec)
	sys.modules[name] = module
	loader.exec_module(module)
	return module
