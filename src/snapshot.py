"""Read saved training parameters as data without importing tagged Python code."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class SnapshotLoader(yaml.SafeLoader):
  """Decode only the data tags used by supported mjlab parameter snapshots."""


SnapshotLoader.add_constructor(
  "tag:yaml.org,2002:python/tuple",
  lambda loader, node: loader.construct_sequence(node),
)
SnapshotLoader.add_multi_constructor(
  "tag:yaml.org,2002:python/name:",
  lambda loader, suffix, node: suffix,
)
for _name in (
  "builtins.slice",
  "mjlab.actuator.actuator.TransmissionType",
  "mjlab.viewer.viewer_config.OriginType",
):
  SnapshotLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:" + _name,
    lambda loader, node: loader.construct_sequence(node),
  )


def read_snapshot(path: Path) -> Any:
  """Load an mjlab YAML parameter snapshot as plain Python data."""
  return yaml.load(path.read_text(), Loader=SnapshotLoader)
