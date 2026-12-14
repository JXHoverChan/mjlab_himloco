"""Small CPU tests of replay output capture; no training or CUDA required."""
import mujoco
import numpy as np

from scripts.replay_nan_failure import INPUT_FIELDS, run_cpu, save_result


def test_saved_result_preserves_nonfinite_values(tmp_path):
  output = tmp_path / "nested" / "outputs.npz"
  value = np.array([1.0, np.nan, np.inf])
  save_result(output, {"qacc": value})
  with np.load(output) as captured:
    np.testing.assert_array_equal(captured["qacc"], value)


def test_collision_only_stops_before_integration_and_saves_contacts(tmp_path):
  model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 .09"><freejoint/><geom type="sphere" size=".1"/></body>
    </worldbody></mujoco>''')
  data = mujoco.MjData(model)
  data.time = 7.0
  inputs = {name: np.asarray(getattr(data, name))[None].copy() for name in INPUT_FIELDS}
  output = tmp_path / "collision.npz"
  run_cpu(model, inputs, "collision", output)
  with np.load(output) as captured:
    np.testing.assert_array_equal(captured["qpos"], data.qpos)
    np.testing.assert_array_equal(captured["qvel"], data.qvel)
    assert captured["contact.geom"].shape == (1, 2)
    assert captured["contact.pos"].shape == (1, 3)
    assert captured["contact.dist"][0] < 0
    assert captured["efc.force"].size == 0
