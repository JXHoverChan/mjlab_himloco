"""Local tasks. Registration is explicit so pure MDP metrics work in Isaac Lab."""


def register_tasks():
  """Register the project's Go2 tasks once using Python's normal module cache."""
  from src.tasks.velocity.config import go2  # noqa: F401
  from src.tasks import blind_parkour  # noqa: F401
