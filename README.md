# mjlab HIM Go2 — Blind Locomotion & Stage 3A Proprioceptive Parkour

Pure-proprioceptive locomotion and blind atomic parkour for **Unitree Go2** built on [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo / MuJoCo-Warp). Every deployable controller operates strictly on **onboard proprioception** (IMU angular velocity & projected gravity, velocity/skill commands, joint states `q, q_dot`, action history, and internal temporal history) with **zero depth images, RGB, heightmaps, or LiDAR** at test time.

> **Repository Scope & Weights Policy**: This repository provides the full training, evaluation, video recording, MuJoCo-Warp patches, LP-ACRL curriculum, and pre-AMP Stage 3A `blind_parkour` stack. Pre-trained model weights (`*.pt`, `*.pth`, `*.onnx`, `*.mjb`), training `logs/`, raw `artifacts/`, and local cross-engine `sim2sim/` pipelines are intentionally excluded via `.gitignore`.

---

## Terrain Live Showcase (`clean_base_v1@7600`)

Below are unedited rollout highlights of our flagship blind locomotion policy **`clean_base_v1@7600`** (`phase_mode=adaptive_gait_phase`, `47D × 24` actor history, `42D` causal dilated TCN + `16D aux_state`, trained from scratch in one clean base run + one continuation without heuristic clamps or deadzones) across flat multi-speed transitions, Level-4 rough terrains, and **GB 50352-2019** standard public staircases:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/showcase/01_flat_multispeed.gif" alt="Flat Multi-Speed Acceleration" width="100%" /><br />
      <b>Flat Multi-Speed (0 → 0.45 → 0.80 → 1.50 m/s)</b><br />
      <sub>Natural gait scaling (1.93 → 4.00 Hz), roll p95: 0.68°–1.76°</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/showcase/08_flat_all_axes.gif" alt="Flat All-Axis Omnidirectional Gait" width="100%" /><br />
      <b>Flat Omnidirectional (Stand · Fwd · Bwd · Lat · Yaw)</b><br />
      <sub>Stand all-4 contact: 97% (stop_0.00: 100%), diag sync: 0.852</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/showcase/02_slopes_l4.gif" alt="L4 Smooth Pyramid Slopes" width="100%" /><br />
      <b>Smooth Pyramid Slopes L4 (17.78°)</b><br />
      <sub>Downhill combined turn &amp; uphill 1.50 m/s — 100% survival (L4 100%)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/showcase/03_rough_slopes_l4.gif" alt="L4 Rough Slopes" width="100%" /><br />
      <b>Rough Pyramid Slopes L4 (17.78° ± 4.11 cm)</b><br />
      <sub>Combined &amp; linear uphill traversal — 98.24%–99.61% survival</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/showcase/04_stairs_l4.gif" alt="L4 Stairs Forward and Backward" width="100%" /><br />
      <b>Pyramidal Stairs L4 (13.0 cm steps)</b><br />
      <sub>Forward &amp; backward-oblique ascent — stairs combined L4: 96.09%</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/showcase/05_discrete_obstacles_l4.gif" alt="L4 Discrete Obstacles" width="100%" /><br />
      <b>Discrete Obstacles L4 (9.44 cm steps)</b><br />
      <sub>Fwd+lateral &amp; combined turning — L4 survival: 97.66%–100%</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/showcase/06_gb_stairs_15x30_yaw_spin.gif" alt="GB 50352 15x30 Stairs Pure Yaw Spin" width="100%" /><br />
      <b>GB 50352-2019 15×30 cm Stairs: Zero-Vel Pure Yaw Spin</b><br />
      <sub><b>100.0% (64/64)</b> zero-redline pass · 556.1° mean rotation · 0.233 m max drift</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/showcase/07_gb_stairs_16x30_climb.gif" alt="GB 50352 16x30 Stairs Climb and Descent" width="100%" /><br />
      <b>GB 50352-2019 16×30 cm Stairs: Continuous Up &amp; Down</b><br />
      <sub><b>96.88% (62/64)</b> overall (100% upstairs) · 28.07° standard public staircase</sub>
    </td>
  </tr>
</table>

---

## Verified Quantitative Performance (`clean_base_v1@7600`)

### 1. Dual-Engine `Go2-HIM-Tracking-v1.1` Benchmark (`9,216` Trials, `foot_friction=0.60`, `seed=20261010`)

Using the identical exported policy (`policy_unchanged=True`, zero fine-tuning on the target simulator), **`clean_base_v1@7600`** transfers directly from `mjlab` (MuJoCo-Warp) to **Isaac Lab (`GPU PhysX`)** with zero degradation:

| Metric | `clean_base_v1@7600` (`mjlab`) | **`clean_base_v1@7600` (`Isaac Lab PhysX`)** | Prior `7.0@3001` (`PhysX`) |
|---|---:|---:|---:|
| **Overall Survival (`9,216` trials)** ↑ | `99.21%` (`9,143 / 9,216`) | **`99.33%` (`9,154 / 9,216`)** | `98.24%` (`9,054 / 9,216`) |
| **`L1 / L2 / L3 / L4` Survival** ↑ | `100.00% / 99.78% / 99.44% / 97.61%` | **`100.00% / 99.91% / 99.39% / 98.00%`** | `99.91% / 99.22% / 98.35% / 95.49%` |
| **Total Failures (thigh / tilt)** ↓ | `73` (`71 thigh, 2 tilt`) | **`62` (`61 thigh, 1 tilt`)** | `162` (`154 thigh, 8 tilt`) |
| **12-Cell Linear Velocity Error Macro (`m/s`)** ↓ | `0.11567` | **`0.09072`** | `0.10946` |
| **12-Cell Yaw Angular Error Macro (`rad/s`)** ↓ | `0.05564` | **`0.04989`** | `0.06215` |
| **`EPTE_joint` Global Score** ↓ | `0.17509` | **`0.16158`** | `0.20302` |
| **`EPTE_joint` `L4` Hard Tier** ↓ | `0.28770` | **`0.21217`** | `0.26359` |
| **1,024-Trial Collision Audit (`LEG_SELF_COLLISION`)** ↑ | **`97.95%` (`1,003 / 1,024`)** | — | — |

### 2. GB 50352-2019 Public Staircase Suite (`scripts/eval_gb_stairs_demo.py`, `64` trials / spec)

| Stair Spec (`Rise × Tread`, Slope) | Condition | Survival (`64` trials) | Redlines | Notes |
|---|---|---:|---:|---|
| **Public Stair `15 × 30 cm` (`26.57°`)** | Pure Yaw Spin (`v_xy=0, ω=±0.85`) | **`100.00% (64/64)`** | `0` | `556.1°` mean spin, `0.233 m` max XY drift |
| **Public Stair `15 × 30 cm` (`26.57°`)** | Straight Upstairs & Downstairs | **`100.00% (64/64)`** | `0` | `32/32` up (`+2.48 m`) · `32/32` down (`-2.83 m`) |
| **Upper Limit `16 × 30 cm` (`28.07°`)** | Pure Yaw Spin (`v_xy=0, ω=±0.85`) | **`89.06% (57/64)`** | `7 thigh` | `546.0°` mean spin, `0.239 m` max XY drift |
| **Upper Limit `16 × 30 cm` (`28.07°`)** | Straight Upstairs & Downstairs | **`96.88% (62/64)`** | `2 thigh` | `32/32` up (`100%`) · `30/32` down (`93.8%`) |

### 3. Pre-AMP Stage 3A Pure-Proprioceptive Blind Parkour (`src/tasks/blind_parkour/`)

In addition to the blind locomotion core, this repository includes the pre-AMP Stage 3A atomic blind parkour framework and single unified policy distillation:
- **6 Atomic Blind Skills**: `#0` Locomotion, `#1` Platform Climb (`0.25 → 0.30 m`), `#2` Drop Recovery (`0.35 → 0.50 m`), `#3` Command Jump (`0.40 → 0.60 m`), `#4` Overhead Crawl (`0.30 → 0.26 m`), `#5` Fall Recovery (`55° → 180°`).
- **Stage II-A Router Chained Gauntlet** (`scripts/eval_stage2a_gauntlet.py`): **`187 / 192 (97.40%)`** across 3 seeds (`42 / 123 / 2026`) over 26 m continuous multi-obstacle courses.
- **Stage II-B Single Unified Policy** (`UnifiedBlindParkourPolicy`, **zero router**, `scripts/train_stage2b_distill.py`): **`188 / 192 (97.92%)`** across 3 seeds while retaining **`28 / 28`** flat posture & **`98.96% / 99.03%`** `Go2-HIM-Tracking-v1.1` locomotion performance.

---

## Key Registered Tasks

| Task ID | Domain | Description |
|---|---|---|
| `Unitree-Go2-HIM` | Blind Locomotion | Base Go2 HIM locomotion (`47D × 24`, decoupled causal TCN + prototype contrastive loss) |
| `Unitree-Go2-HIM-LP-ACRL` | Blind Locomotion | Learning-progress adaptive curriculum (`LP-ACRL` + `EPTE-SP` + `terrain_bank`) |
| `Unitree-Go2-Blind-Platform-Climb` | Stage 3A Parkour | Skill #1: Contact/proprioception-triggered high platform ascent |
| `Unitree-Go2-Blind-Drop-Recovery` | Stage 3A Parkour | Skill #2: Blind drop-off compliance and landing stabilization |
| `Unitree-Go2-Blind-Command-Jump` | Stage 3A Parkour | Skill #3: Discrete-command triggered gap jump |
| `Unitree-Go2-Blind-Crawl` | Stage 3A Parkour | Skill #4: Low-clearance overhead beam crawl |
| `Unitree-Go2-Blind-Fall-Recovery` | Stage 3A Parkour | Skill #5: Supine/rolled self-righting recovery (`55°–180°`) |
| `Unitree-Go2-Blind-Parkour-Gauntlet` | Stage 3A Parkour | Continuous 6-skill chained blind parkour course (`easy` / `hard`) |

---

## Installation & Quickstart

Use Python 3.10–3.13 (repository pins `mjlab==1.6.0` for matching `rsl-rl-lib`, `mujoco-warp`, and MuJoCo):

```bash
git clone https://github.com/JXHoverChan/mjlab_himloco.git
cd mjlab_himloco
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

### Verify Environment (CPU Smoke Test)

```bash
CUDA_VISIBLE_DEVICES="" python scripts/train.py Unitree-Go2-HIM \
  --gpu-ids None \
  --env.scene.num-envs 8 \
  --agent.max-iterations 1 \
  --agent.logger tensorboard
```

### Run Unit Tests (Pure CPU)

```bash
CUDA_VISIBLE_DEVICES="" pytest -q tests/test_clean_base_v1.py tests/test_natural_physics_gait.py tests/test_eval_gb_stairs_demo.py
```

### Training & Evaluation Commands

- **Train `clean_base_v1` / LP-ACRL blind locomotion** (with local GPU):
  ```bash
  python scripts/train.py Unitree-Go2-HIM-LP-ACRL \
    --reward-profile clean_base_v1 \
    --env.scene.num-envs 4096 \
    --agent.max-iterations 10001 \
    --agent.logger tensorboard
  ```
- **Run 9,216-trial tracking benchmark** (`params/agent.yaml` & `params/env.yaml` sit alongside the checkpoint):
  ```bash
  python -m scripts.benchmark_him_tracking run \
    --checkpoint /path/to/run/model_7600.pt \
    --tests 4096 --repeats 5 --batch-size 512
  python -m scripts.benchmark_him_tracking verify /path/to/benchmark_run
  ```
- **Evaluate GB 50352-2019 stairs / flat health / multi-terrain videos**:
  ```bash
  MUJOCO_GL=egl python -m scripts.eval_gb_stairs_demo --checkpoint /path/to/model_7600.pt --record-videos
  MUJOCO_GL=egl python -m scripts.eval_base_health_check --checkpoint /path/to/model_7600.pt
  MUJOCO_GL=egl python -m scripts.record_him_terrain_videos --checkpoint /path/to/model_7600.pt
  ```
- **Interactive play / gamepad**:
  ```bash
  python scripts/play.py Unitree-Go2-HIM --checkpoint_file /path/to/model_7600.pt
  python scripts/joystick.py Unitree-Go2-HIM --checkpoint /path/to/model_7600.pt
  ```
  Gamepad button `3` cycles through `25% / 50% / 100%` command speed scales (`--joystick-speed-index`).

---

## Repository Layout

```text
assets/showcase/                    README terrain GIF showcase clips
patches/                            MuJoCo-Warp 3.11 runtime patches (hfield surface, CCD workspace)
scripts/                            Training, benchmarking, health/GB-stairs eval, video recording, play
src/assets/robots/unitree_go2/      Go2 MJCF, meshes, and DC-motor/self-collision constants
src/benchmarks/                     Tracking (v1.1) and traversal benchmark suites
src/experiment_control/             Blind actor contract validator, recipes, runtime provenance
src/tasks/velocity/                 HIM actor, causal TCN encoder, HIM-PPO, LP-ACRL, reward profiles
src/tasks/blind_parkour/            Stage 3A pre-AMP Skills #1–#5, gauntlet, router, unified distillation
tests/                              CPU unit & integration tests
```
