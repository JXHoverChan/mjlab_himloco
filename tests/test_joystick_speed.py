"""Public joystick commands driven by the Linux device protocol, not private state."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import struct
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from scripts.joystick import JoystickSettings, LinuxJoystick


def event(value: int, kind: int, number: int) -> bytes:
  return struct.pack("<IhBB", 0, value, kind, number)


@contextmanager
def device_events(*, button_count: int = 8, initial: bytes = b""):
  """Mock only the OS device boundary; run the real parser and command adapter."""
  def ioctl(fd, request, buffer):
    if len(buffer) == 128:
      name = b"TestPad\0"
      buffer[:len(name)] = name
    else:
      buffer[0] = 3 if request & 0xFF == 0x11 else button_count
    return 0

  pending = deque([initial] if initial else [])

  def read_events(fd, size):
    if not pending:
      raise BlockingIOError(errno.EAGAIN, "no events")
    data = pending.popleft()
    if len(data) > size:
      pending.appendleft(data[size:])
    return data[:size]

  close = Mock()
  read = Mock(side_effect=read_events)
  # Patch the joystick's references only, not the process-wide os/fcntl modules.
  # Native engines still need real filesystem IO during integration tests.
  adapter_os = SimpleNamespace(open=Mock(return_value=123), close=close, read=read,
                               O_RDONLY=os.O_RDONLY, O_NONBLOCK=os.O_NONBLOCK)
  with patch("scripts.joystick.os", adapter_os), \
       patch("scripts.joystick.fcntl", SimpleNamespace(ioctl=Mock(side_effect=ioctl))):
    def feed(data=b""):
      if data:
        pending.append(data)
    yield feed, close


class JoystickSpeedTest(unittest.TestCase):
  def test_press_cycles_three_signed_ranges_and_holding_does_not_repeat(self):
    settings = JoystickSettings(command_ranges=((-1.5, 2.5), (-1.5, 1.5), (-2., 2.)),
                                deadzone=0., speed_button=3, speed_scales=(0.25, 0.5, 1.), speed_index=0)
    command = torch.zeros(1, 3)
    with device_events() as (feed, close):
      joystick = LinuxJoystick("/dev/input/js-test", settings)
      try:
        feed(event(-32767, 2, 1) + event(32767, 2, 0) + event(-32767, 2, 2))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[0.625, -0.375, 0.5]]))
        # Native play can poll more than once without new OS events.
        for _ in range(3):
          joystick.update_command(command, 0)
          torch.testing.assert_close(command, torch.tensor([[0.625, -0.375, 0.5]]))
        feed(event(1, 1, 3))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[1.25, -0.75, 1.]]))
        feed()  # held; no new press
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[1.25, -0.75, 1.]]))
        feed(event(0, 1, 3) + event(1, 1, 3))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[2.5, -1.5, 2.]]))
        feed(event(0, 1, 3) + event(1, 1, 3) + event(0, 1, 3))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[0.625, -0.375, 0.5]]))
      finally:
        joystick.close()
      close.assert_called_once_with(123)

  def test_quick_multiple_taps_survive_partial_reads_and_init_does_not_switch(self):
    settings = JoystickSettings(command_ranges=((-1., 2.), (-1., 1.), (-1., 1.)), deadzone=0.)
    command = torch.zeros(1, 3)
    with device_events(initial=event(1, 0x81, 3)) as (feed, _):
      joystick = LinuxJoystick("/dev/input/js-test", settings)
      try:
        feed(event(-32767, 2, 1))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[2., 0., 0.]]))  # default is full speed
        tap = event(0, 1, 3) + event(1, 1, 3) + event(0, 1, 3)
        feed(tap[:11])  # one event and an incomplete press
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[2., 0., 0.]]))
        feed(tap[11:] + event(1, 1, 3) + event(0, 1, 3))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[1., 0., 0.]]))  # two real presses: 100 -> 25 -> 50
      finally:
        joystick.close()

  def test_base_scale_zero_button_and_disabled_switch_keep_explicit_semantics(self):
    settings = JoystickSettings(command_ranges=((-1.5, 2.5), (-1., 1.), (-2., 2.)),
                                deadzone=0., scale=0.4, speed_index=1)
    command = torch.zeros(1, 3)
    with device_events() as (feed, _):
      joystick = LinuxJoystick("/dev/input/js-test", settings)
      try:
        feed(event(-32767, 2, 1))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[0.5, 0., 0.]]))
        self.assertAlmostEqual(joystick.speed_state()["command_ranges"][0][0], -0.3)
        self.assertEqual(joystick.speed_state()["command_ranges"][0][1], 0.5)
        feed(event(1, 1, 0) + event(1, 1, 3) + event(0, 1, 3))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.zeros(1, 3))  # zero takes precedence, but gear still changes
        feed(event(0, 1, 0))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[1., 0., 0.]]))
      finally:
        joystick.close()
    disabled = JoystickSettings(command_ranges=((-1., 2.), (-1., 1.), (-1., 1.)), deadzone=0.,
                                speed_button=-1, speed_index=0)
    with device_events(button_count=1) as (feed, _):
      joystick = LinuxJoystick("/dev/input/js-test", disabled)
      try:
        feed(event(-32767, 2, 1))
        joystick.update_command(command, 0)
        torch.testing.assert_close(command, torch.tensor([[0.5, 0., 0.]]))
      finally:
        joystick.close()

  def test_speed_configuration_is_rejected_not_silently_corrected(self):
    for flags in ({"speed_scales": ()}, {"speed_scales": (0., 1.)}, {"speed_scales": (0.5, 0.5)},
                  {"speed_scales": (1., 0.5)}, {"speed_scales": (0.5, float("nan"))},
                  {"speed_scales": (0.5, 1.2)}, {"speed_index": -2}, {"speed_index": 3},
                  {"speed_button": -2}, {"speed_button": 0}):
      with self.subTest(flags=flags), self.assertRaises(ValueError):
        JoystickSettings(command_ranges=((-1., 1.),) * 3, **flags)
    with device_events(button_count=3) as (_, close):
      with self.assertRaises(ValueError):
        LinuxJoystick("/dev/input/js-test", JoystickSettings(command_ranges=((-1., 1.),) * 3))
      close.assert_called_once_with(123)

  def test_mjlab_cli_accepts_the_same_speed_options(self):
    import mjlab
    import tyro
    from scripts.play import PlayConfig

    cfg = tyro.cli(PlayConfig, args=["--joystick", "True", "--joystick-speed-button", "4",
                   "--joystick-speed-scales", "(0.2, 0.6, 1.0)", "--joystick-speed-index", "1"],
                   config=mjlab.TYRO_FLAGS)
    self.assertEqual((cfg.joystick_speed_button, cfg.joystick_speed_scales, cfg.joystick_speed_index),
                     (4, (0.2, 0.6, 1.0), 1))


if __name__ == "__main__":
  unittest.main()
