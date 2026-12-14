#!/usr/bin/env python3
"""Check the captured cylinder-box contact without mjlab, a policy, or a solver.

The fixture stores the actual finite float32 geometry from the failing step.
A broken backend returns a contact roughly 424 metres from the native MuJoCo
reference. Exit status is nonzero on wrong geometry, even if all values are finite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp


def check_collision(fixture: dict, device: str) -> dict:
  cylinder, box = fixture["geoms"]
  model = mujoco.MjModel.from_xml_string(f"""<mujoco>
    <option ccd_iterations="{fixture['ccd_iterations']}" ccd_tolerance="{fixture['ccd_tolerance']}"/>
    <worldbody>
      <geom name="box" type="box" size="{' '.join(map(str, box['size']))}" condim="1"/>
      <body><freejoint/>
        <geom name="cylinder" type="cylinder" size="{' '.join(map(str, cylinder['size'][:2]))}" condim="1"/>
      </body>
    </worldbody></mujoco>""")
  model.opt.enableflags = fixture["enableflags"]
  positions = np.zeros((model.ngeom, 3), dtype=np.float32)
  matrices = np.zeros((model.ngeom, 3, 3), dtype=np.float32)
  for name, original in (("cylinder", cylinder), ("box", box)):
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    positions[index] = original["pos"]
    matrices[index] = original["mat"]
    model.geom_margin[index] = original["margin"]
    model.geom_gap[index] = original["gap"]

  native = mujoco.MjData(model)
  native.geom_xpos[:] = positions
  native.geom_xmat[:] = matrices.reshape(-1, 9)
  mujoco.mj_collision(model, native)
  reference = [
    {"pos": contact.pos.tolist(), "dist": float(contact.dist)}
    for contact in native.contact[:native.ncon]
  ]
  wp.init()
  with wp.ScopedDevice(device):
    warp_model = mjw.put_model(model)
    data = mjw.make_data(model, nworld=1, nconmax=8, njmax=16, naconmax=8, naccdmax=8)
    data.geom_xpos.assign(wp.array(positions[None], dtype=wp.vec3))
    data.geom_xmat.assign(wp.array(matrices[None], dtype=wp.mat33))
    mjw.collision(warp_model, data)
    wp.synchronize()
    count = int(data.nacon.numpy()[0])
    contacts = [
      {"pos": pos.tolist(), "dist": float(dist)}
      for pos, dist in zip(data.contact.pos.numpy()[:count], data.contact.dist.numpy()[:count])
    ]
  result = {"device": device, "backend": mjw.__file__, "reference": reference, "warp": contacts}
  result["passed"] = False
  if len(reference) == len(contacts) == 1:
    result["position_error_m"] = float(np.linalg.norm(
      np.asarray(contacts[0]["pos"]) - np.asarray(reference[0]["pos"])
    ))
    result["distance_error_m"] = abs(contacts[0]["dist"] - reference[0]["dist"])
    # Test tolerances only; this does not alter, discard, or repair any contact.
    result["passed"] = bool(
      result["position_error_m"] < 1e-3 and result["distance_error_m"] < 1e-5
    )
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--fixture", type=Path,
                      default=Path(__file__).parent / "fixtures/mujoco_warp_cylinder_box.json")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  result = check_collision(json.loads(args.fixture.read_text()), args.device)
  text = json.dumps(result, indent=2) + "\n"
  if args.output is not None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
  print(text, end="")
  raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
  main()
