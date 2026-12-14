"""Declared 2.14 recipe; existing HIM/PPO modules and sensors are unchanged."""
VERSION = '3.1'
MILESTONES = (12001, 16001)
# Match the author's action interface, before history and reward accumulation.
ACTION_CLIP = 100.0
# Task progress measures tracking/failure, independently of PPO action penalties.
USE_EPTE_SCORE = True
