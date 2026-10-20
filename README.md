# mjlab HIM Go2

This repository contains the HIM locomotion adaptation for Unitree Go2 on top
of [mjlab](https://github.com/mujocolab/mjlab). The repository registers one
task: `Unitree-Go2-HIM`.

The implementation includes:

- a history-based source encoder;
- a target encoder and prototype-based contrastive objective;
- source velocity prediction loss;
- a HIM-aware actor, rollout storage, and PPO algorithm;
- the Go2 MJCF and mesh assets required by the environment.

## Installation

Use Python 3.10-3.13 and install the project in editable mode:

```bash
git clone https://github.com/JXHoverChan/mjlab_himloco.git
cd mjlab_himloco
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The project pins `mjlab==1.6.0`. That version supplies the matching
`rsl-rl-lib`, `mujoco-warp`, MuJoCo, and other runtime dependencies.

## Verify the task

Run a small CPU smoke test:

```bash
python scripts/train.py Unitree-Go2-HIM \
  --gpu-ids None \
  --env.scene.num-envs 8 \
  --agent.max-iterations 1 \
  --agent.logger tensorboard
```

For a real training run, increase `--env.scene.num-envs` and
`--agent.max-iterations`. Training outputs are written under `logs/`, which
is intentionally ignored by Git.

## 当前训练版本：Go2-HIM-Rough-2.3

在独立终端中运行当前配置（此命令会开始正式训练，不是验证命令）：

```bash
WANDB_MODE=online python -m scripts.train Unitree-Go2-HIM \
  --env.scene.num-envs 3666 \
  --agent.max-iterations 20001 \
  --agent.run-name Go2-HIM-Rough-2.3 \
  --agent.logger wandb \
  --agent.resume False
```

2.3 保留本地 2.2 路线的奖励、训练地形和指令课程；目标编码器使用下一时刻的
45 维物理状态输入，速度监督使用根链接速度。默认从零训练，不继承旧权重。
版本名称记录在实验目录中，不新增带版本号的任务或配置函数。

GitHub 这一版仅包含 Go2 HIM 的训练、推理、手柄控制和 mjlab benchmark 代码及测试。
训练检查点、TensorBoard、W&B 日志、评测产物和本地文档目录均不上传；训练输出仍在
`logs/rsl_rl/go2_him/`。`sim2sim/` 以及包含 Isaac Lab 转换步骤的本地跨引擎流水线
不包含在此次同步中，上面的训练命令不会自动执行转换或评测。

## HIM task layout

```text
src/tasks/velocity/config/go2/   Go2 environment and HIM configuration
src/tasks/velocity/rl/himactor.py
src/tasks/velocity/rl/himencoder.py
src/tasks/velocity/rl/himppo.py
src/tasks/velocity/rl/himstorage.py
src/assets/robots/unitree_go2/   Go2 MJCF and mesh assets
```

## 手柄速度档位

mjlab 手柄按键编号 3 循环切换 25% / 50% / 100% 三档速度范围。
`--joystick-speed-index 0` 从第一档启动；默认 `-1` 从最后一档启动。
可通过 `--joystick-speed-button` 更换按键，或通过 `--joystick-speed-scales`
设置严格递增且位于 `(0, 1]` 内的倍率。只调整人工速度指令，不修改策略动作或训练设置。

## Tracking benchmark

Run the inference-only terrain-type / velocity-type / command-range benchmark:

```bash
python -m scripts.benchmark_him_tracking run \
  --checkpoint /path/to/training_run/model_20000.pt \
  --tests 4096 --repeats 5 --batch-size 512
python -m scripts.benchmark_him_tracking verify /path/to/benchmark_run
python -m scripts.benchmark_him_tracking compare /path/to/reference /path/to/candidate
```

This produces a 24-row tracking table for slopes, rough slopes, stairs, and
discrete obstacles. It follows the conditions specified in HIM Table 3 and
Appendix B.2, with explicit local choices recorded in `protocol.json`. It is an
internal Go2/MuJoCo-Warp comparison, not an Aliengo/Isaac Gym numerical reproduction.
The checkpoint's adjacent `params/agent.yaml` is required to load its architecture.
The protocol uses 1 second of zero-command initialization followed by 10 seconds
of target-command measurement, including acceleration. Benchmark stair heights
are 7, 9, 11, and 13 cm; the current training configuration retains 0-10 cm stairs,
so the last two test levels exceed its nominal training range.
Reports, raw trials, configuration snapshots, and logs remain under the ignored
`artifacts/` directory. The older four-suite `benchmark_blind_loco` is retained
for targeted motion diagnostics, not as this benchmark's score table.
