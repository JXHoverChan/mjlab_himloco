from pathlib import Path
import hashlib

import pytest

from scripts import prepare_mujoco_warp_sap_int64 as backport


SOURCE = Path(__file__).parents[1] / "artifacts/experiment/lp_acrl_contact_repair/2026-11-04/collision_driver_upstream.py"
SERVER_V3_SHA256 = "3df41d7ff28e4e7a90e1790663f183ddefaccf2c92986c4148214f4b098ccf7e"


def test_sap_patch_uses_per_world_prefix_and_keeps_pair_mapping():
  source = SOURCE.read_text()
  patched = backport.patch_source(source)

  assert "cumulative_sum_in: wp.array2d[int]" in patched
  assert "_sap_world_prefix(cumulative_sum_in, chunk_prefix_in, worldid, ngeom - 1)" in patched
  assert "_sap_world_binary_search(" in patched
  assert "dim=(d.nworld, nsweep)" in patched
  assert "nsweep = m.ngeom" in patched
  assert "nsweep = 5 * m.ngeom" not in patched
  assert "wp.utils.array_scan(range_.reshape(-1)" not in patched
  assert "kernel=_sap_scan_world_chunks" in patched
  assert "kernel=_sap_scan_chunk_totals" in patched
  assert "totals = wp.tile_load(chunk_totals_in[worldid], shape=256)" in patched
  assert "range_ = wp.zeros((d.nworld, scan_size), dtype=int)" in patched
  assert "chunk_totals = wp.zeros((d.nworld, 256), dtype=int)" in patched
  assert "block_dim=256," in patched
  assert "nworkpackages = _sap_world_prefix" in patched
  sap_kernel = patched.split("def _sap_broadphase(", 1)[1].split("@cache_kernel", 1)[0]
  assert "nworldgeom = nworld_in * ngeom" not in sap_kernel
  assert "_add_geom_pair(" in patched
  assert "nxn_broadphase" in patched
  assert hashlib.sha256(patched.encode()).hexdigest() == SERVER_V3_SHA256


def test_sap_patch_refuses_unknown_or_already_patched_source():
  with pytest.raises(ValueError, match="source anchor"):
    backport.patch_source("unrecognized source")

  patched = backport.patch_source(SOURCE.read_text())
  with pytest.raises(ValueError, match="source anchor"):
    backport.patch_source(patched)


def test_sap_patch_allows_smaller_exact_grid_stride_launch():
  patched = backport.patch_source(SOURCE.read_text(), workers_per_world=256)

  assert "nsweep = 256" in patched
  assert "dim=(d.nworld, nsweep)" in patched
  assert "worldgeomid += nsweep_in" in patched
  assert "nworkpackages = _sap_world_prefix" in patched
  assert hashlib.sha256(patched.encode()).hexdigest() != SERVER_V3_SHA256


@pytest.mark.parametrize("workers", [0, -1, 1.5, True])
def test_sap_patch_rejects_invalid_worker_counts(workers):
  with pytest.raises(ValueError, match="workers_per_world"):
    backport.patch_source(SOURCE.read_text(), workers_per_world=workers)


def test_local_prefix_domain_is_independent_of_world_count():
  ngeom = 16610
  per_world_max = ngeom * (ngeom - 1) // 2
  assert per_world_max < 2**31 - 1
  assert per_world_max * 6144 > 2**31 - 1
