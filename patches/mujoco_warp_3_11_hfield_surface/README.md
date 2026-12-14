# 高度场真实表面接触：隔离回移与验证

这是候选物理后端，**不是 mjlab 正式升级包，也不会自动改选训练依赖**。
上游方案为 MuJoCo-Warp PR1848；核验时尚未合并。固定来源和 SHA-256 在
`source_manifest.json`，原始源码及 Apache 许可完整保留。

## 修复对象

高度场由采样点组成的三角曲面表示地面。内部计算使用的三棱柱侧壁和底面，
并不是真实地形表面。捕获的 128 m 高度场/半径 0.022 m 球体场景中，
旧后端将约 0.014–0.045 m 的实际穿透算成 0.376–2.478 m。
最小回放只含两个几何体，不执行策略、奖励、约束求解或积分。

候选实现直接计算物体和真实表面的接触，支持球、箱体、网格、胶囊、椭球、
圆柱。普通凸体 GJK/EPA 和此前的圆柱/箱体修复不变。不是奖励裁剪、
接触删除、异常环境重置或 Go2 专用阈值。

## 兼容范围

以已验证的 3.11.0 + PR1613 源码为输入，只适配旧版的高度场调用、
adhesion 参数和警告接口。准备脚本拒绝未知源码、哈希不符或已存在的输出目录。

```bash
python -m scripts.prepare_mujoco_warp_hfield_surface \
  --base-root /path/to/mujoco_warp_3.11.0_pr1613 \
  --output-dir /path/to/new_isolated_dependency \
  --cache-dir /path/to/warp_cache
```

显式设置 `HIMLOCO_RUNTIME_CONFIG=/path/to/new_isolated_dependency/runtime_config.json`
才能在支持运行时选择的入口中使用它；`src.mujoco_warp_runtime` 会在导入前和
导入后核验实际源码。不要用未经验证的包覆盖现有环境。

## 检验标准

```bash
# CPU 回归；不接触本地 GPU
CUDA_VISIBLE_DEVICES='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q \
  tests/test_mujoco_warp_runtime.py tests/test_mujoco_warp_hfield_surface.py \
  tests/test_mujoco_warp_hfield.py tests/test_hfield_surface_reference.py

# 以下仅在服务器 GPU 上执行，输出路径必须全新
python -m scripts.check_mujoco_warp_hfield_surface --output analytical.json
python -m scripts.check_mujoco_warp_hfield_capture --worlds 8 --output captured.json
```

- 解析几何：38 个工况，涵盖六种几何体、浅/深接触、接触边距、128 m
  高度场、整体三维旋转和平移、倾斜高度采样；真值由平面方程给出。
- 完整捕获：保留 1280×1280 全部原始高度数据并验哈希，7 个历史姿态、
  8 组不同的刚体变换；同时检验最深距离、法向和每个接触的几何见证点。
- 独立双精度参考通过约束二次问题求三角形最近点；搜索范围由垂直交点的
  距离上界严格推导，不使用任意固定窗口。
- 原 CPU/GPU 对照仍在 `check_mujoco_warp_hfield.py` 和旧裁剪 fixture 中保留。
  CPU 深穿透也可能产生内部棱柱侧壁接触，所以它是诊断对照，不是表面真值。
- 还需保留圆柱/箱体回归、实际训练入口/NaN 现场捕获核验及固定权重评测。
  短接入测试不等于长期数值稳定，也不等于学习效果改善。

本轮服务器结果和正式性能表见：
`artifacts/experiment/lp_acrl_target10001/2026-11-06/status_checks/2026-11-07_0134-0500/`。
