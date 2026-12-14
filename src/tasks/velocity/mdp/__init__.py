"""MDP terms, with simulator-independent metrics importable without mjlab.

Environment terms keep their historical public names, loaded only when used.
Importing ``.epte`` or ``.lp_acrl`` does not initialize a simulator or registry.
"""
from importlib import import_module as _import_module

_MODULES = ("curriculums", "observations", "rewards", "terminations", "velocity_command")


def __getattr__(name):
  if name in _MODULES:
    module = _import_module(f"{__name__}.{name}")
    globals()[name] = module
    return module
  if name.startswith("__") and name != "__all__":
    raise AttributeError(name)
  modules = [_import_module("mjlab.envs.mdp")]
  modules += [_import_module(f"{__name__}.{module}") for module in _MODULES]
  for module in modules:
    for key in getattr(module, "__all__", vars(module)):
      if not key.startswith("_"):
        globals()[key] = getattr(module, key)
  # Upstream exports module objects named rewards/observations too. Preserve
  # local module identities after the wildcard-equivalent symbol merge.
  for module_name, module in zip(_MODULES, modules[1:]):
    globals()[module_name] = module
  globals()["__all__"] = [key for key in globals() if not key.startswith("_")]
  if name in globals():
    return globals()[name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
