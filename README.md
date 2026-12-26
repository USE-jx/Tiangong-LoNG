# Tiangong-LoNG · 天工 3.0 视觉导航与全身运动控制

**[▶ B 站观看完整演示 · 3 分 54 秒一镜到底](https://www.bilibili.com/video/BV1MNSMz1Epn/)**　·　[下载第 13,450 轮推理权重](checkpoints/actor_13450.pt?raw=true)

| L5 实心楼梯 · 绕过中柱 | L7 V 形障碍 · 转身脱困 |
| :---: | :---: |
| [![目标在楼顶，天工在第五阶绕过方柱](docs/media/stairs.gif)](https://www.bilibili.com/video/BV1MNSMz1Epn/?t=88) | [![目标在墙后，天工进入 V 形后转身回撤并绕出](docs/media/v-escape.gif)](https://www.bilibili.com/video/BV1MNSMz1Epn/?t=182) |
| 只给楼顶目标，绕柱后继续上楼 | 只给墙后目标，回撤约 1.27 米后绕行 |

两段动图均截自同一条 Isaac Lab 仿真轨迹，约 2 倍速。点击动图可跳转至 B 站对应片段。

在 Isaac Lab 中复现 [LoNG 论文与补充材料](https://arxiv.org/abs/2612.15247) 的训练方法，并适配天工 3.0 人形机器人。给定目标位置和朝向，策略根据头部深度相机和本体状态，以 50 Hz 输出 31 维关节动作。训练、回放和评测均在仿真中完成。

**非官方实现** · [快速开始](#快速开始) · [训练和续训](#训练和续训) · [评测](#评测) · [算法](docs/PPO.md) · [地形](docs/TERRAIN.md) · [奖励](docs/REWARDS.md)

![天工在柱群、墙体、L 形、楼梯、迷宫和 V 形六段的连续仿真轨迹](docs/trajectory.png)

图中每段只下发一个固定目标。机器人进入 V 形后转身回撤约 1.27 m，再从外侧绕到目标附近。最后遇到 U 形时，它回撤了一段又转回了墙前。完整演示从 512 次起跑中选出一条连续轨迹，累计约 132 m，共 18 个分段目标，按距离切换。下方评测采用更严格的目标位姿判定。

## 快速开始

在仓库根目录执行命令。建议使用 Linux 和 Python 3.11。只生成地形时无需 GPU、机器人模型或 Isaac Lab。

### 1. 先在 CPU 上查看地形

使用独立的 Python 环境。若已安装 Isaac Lab，可直接跳到下一节。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.26,<2" matplotlib
python -m tiangong_long.terrain_preview --level 8 --seed 27 --out terrain_preview.png
```

![19 类基础地形预览](docs/terrain_preview.png)

地形生成器覆盖 19 类基础地形。平地障碍、地形与障碍的组合及任务分配会扩展测试类别。图中的参考路径用于检查几何可行性和计算时限，策略不会收到整条路径。

### 2. 安装代码和准备天工模型

GPU 训练、回放和评测需要先按 [Isaac Lab 安装指南](https://isaac-sim.github.io/IsaacLab/) 准备环境。本地验证环境为 Isaac Sim 5.1、Isaac Lab 2.3.2、PyTorch 2.7.0+cu128、Warp 1.12.1。请在能导入 Isaac Lab 的 Python 环境里执行以下命令，保留与显卡驱动匹配的 PyTorch。

```bash
python -m pip install -e '.[dev]' -c constraints.txt
git clone https://github.com/Open-X-Humanoid/xSIM_MUJOCO.git third_party/xSIM_MUJOCO
git -C third_party/xSIM_MUJOCO checkout 68ef4ea96155dfdf87efcc9b856ee865cd61917b
export TIANGONG3_XML="$PWD/third_party/xSIM_MUJOCO/resources/tiangong3/urdf/tiangong3.xml"
python -c 'from tiangong_long.robot import Robot; print(Robot().names)'
```

已有模型时只需设置环境变量。保留同名的 `tiangong3.urdf` 和相邻的 `../meshes/`。未设置变量时默认查找工作目录下的 `assets/tiangong3/urdf/tiangong3.xml`。每个新终端都需要重新设置变量。

CPU 测试使用 MuJoCo。缺少机器人模型时会跳过模型相关测试。仅安装地形绘图依赖不足以运行测试。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=2 python -m pytest -q
# 以下命令需要 Isaac Lab 和 NVIDIA GPU，仅检查站立接触
python -m tiangong_long.check_isaac
```

### 3. 回放已有策略

仓库已包含 [actor_13450.pt](checkpoints/actor_13450.pt)，克隆后即可使用，无需另行下载。文件只包含策略网络及回放元数据，不能用于续训。也可以将下方 CK 改为自己的完整检查点。仅加载可信来源的文件。

权重 SHA-256 为 `541e436a99e1397acea436f880e4bdbab2ba384402af707ac17b10b28df8913a`。

```bash
CK=checkpoints/actor_13450.pt
# 九个复杂地形视图，L6。将 rough 换成 stairs 可查看楼梯组
python -m tiangong_long.play --checkpoint "$CK" --grid rough --level 6
# 平地混合障碍
python -m tiangong_long.play --checkpoint "$CK" --mix --level 6
# 单个 V 形任务，运行一回合
python -m tiangong_long.play --checkpoint "$CK" --v-case 0 --once
```

回放默认打开图形界面，支持 `--headless`。用 `python -m tiangong_long.play --help` 查看更多场景。多视图回放用于观察行为，任务分布不同于评测。

## 训练和续训

以下是用当前代码启动新实验的示例。原项目经历了多次课程和奖励调整，单次执行示例无法还原所有历史训练过程。

```bash
# 平地正前方课程，从头训练 500 次 PPO 更新
python -m tiangong_long.train --backend isaac --run runs/front \
  --num-envs 2048 --forward-stage 1 --save-every 50 --limit 500

# 从完整检查点扩大到 ±90°，另存到新的实验目录
python -m tiangong_long.train --backend isaac --run runs/turn \
  --resume runs/front/model_500.pt --num-envs 2048 \
  --forward-stage 2 --save-every 50 --limit 300

# 在另一个终端查看训练曲线
tensorboard --logdir runs --port 6006
```

- `--limit` 控制本次最多更新多少轮，`--updates` 控制学习率调度和总轮数上限。每次启动都需指定新的 `--run` 目录。
- 默认滚动保留两个定期检查点，`--keep 0` 保留全部。续训恢复模型、优化器和更新计数，仿真与循环隐状态重新初始化。迁移地形等级时保持并行环境数一致。
- 建议先看 [分阶段训练说明](docs/TRAINING.md)，再进入全方向、混合地形和脱困任务。部分历史迁移选项对检查点内的地形列分配有明确要求。
- 完整检查点可用于续训。导出的 Actor 文件只用于回放和评测，不含 Critic、优化器或地形等级。

```bash
python -m tiangong_long.export_actor runs/front/model_500.pt checkpoints/actor_500.pt
```

## 评测

[13,450 轮历史逐任务结果](docs/reference-13450.csv) · [末阶段训练配置](docs/config-13450.json)

| 历史主测集 | 成功数 / 任务数 | 成功率 |
| --- | ---: | ---: |
| 全部 27 类场景，L0～L9 | 1,862 / 2,190 | 85.02% |
| 上楼梯（三类） | 332 / 360 | 92.22% |
| 下楼梯（三类） | 265 / 360 | 73.61% |
| 踏脚石 | 114 / 120 | 95.00% |
| 沟壑 | 120 / 120 | 100.00% |
| 窄门 | 210 / 240 | 87.50% |
| 复杂地形迷宫 | 74 / 120 | 61.67% |

表中各行是主测集及部分子集，按任务计数。成功要求在时限内无物理失败，平面距离 ≤ 0.5 m、朝向误差 ≤ 0.1 rad 同时满足一个 20 ms 控制周期。窄门任务成功不代表全程严格侧身。U/V 任务使用双倍时间预算。正对深 U 形仍容易超时。

```bash
# 先用前四个任务验证安装和输出
python -m tiangong_long.benchmark checkpoints/actor_13450.pt outputs/small.csv --count 4
# 完整主测集，可按 --start 和 --count 分批，输出路径不能重复
python -m tiangong_long.benchmark checkpoints/actor_13450.pt outputs/main.csv
```

发布版按固定的地形列、等级和任务槽生成主测集。历史数据来自双模型并行评估，发布版为单模型入口，任务索引与历史主测集一致。物理仿真并行规模、GPU 和版本变化都可能影响单次轨迹。这里没有宣称重新跑出了历史百分比。

## 代码结构

| 模块 | 作用 |
| --- | --- |
| [robot](tiangong_long/robot.py)、[isaac_sim](tiangong_long/isaac_sim.py)、[mujoco_sim](tiangong_long/mujoco_sim.py) | 关节顺序、动作缩放、PD 控制、仿真后端 |
| [vision](tiangong_long/vision.py)、[model](tiangong_long/model.py) | 头部 64×40 深度图投影为 40×30 高度及有效性双通道，CNN 编码后与本体和目标特征送入 SRU |
| [ppo](tiangong_long/ppo.py)、[rewards](tiangong_long/rewards.py) | 稳定和导航两路价值估计，折扣因子分别为 0.95 和 0.997，联合更新同一个 Actor |
| [terrain](tiangong_long/terrain.py)、[atlas](tiangong_long/atlas.py)、[complex_mix](tiangong_long/complex_mix.py) | 构造训练地形、几何查询、环境分配与课程迁移 |
| [env](tiangong_long/env.py)、[train](tiangong_long/train.py)、[benchmark](tiangong_long/benchmark.py) | 观测与重置、训练与存档、固定任务评估 |

## 引用与许可

本项目参考 [LoNG v1](https://arxiv.org/abs/2612.15247) 独立实现，包含天工关节和足底适配、分级课程及额外奖励。引用原方法时请引用原论文。感谢 [Open-X-Humanoid/xSIM_MUJOCO](https://github.com/Open-X-Humanoid/xSIM_MUJOCO) 提供机器人模型。

本仓库自有代码及随附的 `checkpoints/actor_13450.pt` 推理权重按 [MIT 许可证](LICENSE) 开放。外部机器人资产和第三方软件遵循各自的许可证。本项目尚未完成实机验证，请勿将仿真动作直接下发给硬件。
