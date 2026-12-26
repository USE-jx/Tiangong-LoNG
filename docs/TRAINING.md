# 训练路线与检查点兼容性

先走通 [README](../README.md) 的模型检查。以下命令均从仓库根目录运行。训练用 Isaac Lab GPU PhysX，MuJoCo 主要用于 CPU 接触与环境测试。这里记录的是基于当前代码的实验方法。论文未公开的细节、天工关节参数、历史课程修改都会影响结果。

## 从平地开始

每次只换一个课程条件，保留前一阶段完整检查点。历史项目中先做正前方，再扩大角度和距离。轮数只作为记录，切换前建议看前进方向、失败率、到达率和转身表现。

| 训练阶段 | 参数 | 目标范围或场景 |
| --- | --- | --- |
| 正向起步 | `--forward-stage 1` | ±30°，1.5～3 m |
| 大角度 | `--forward-stage 2` | ±90°，1～4 m |
| 全方向 | `--forward-stage 3` | 全方向，1～4 m |
| 远目标 | `--forward-stage 4` | 全方向，1～8 m |
| 单柱 | `--forward-stage 4 --families pillar --levels 1 --turn-weight 1` | 观察绕柱、背后目标转向和前进方向 |
| 平地混合 | `--forward-stage 4 --flat-mix --route-budget` | 窄门、柱群、墙体和迷宫等 |
| 复杂地形 | 上一行增加 `--complex-mix` | 初始分配中 25% 保留平地，其他列加入台阶、沟壑和组合障碍 |
| 脱困课程 | 上一行增加 `--escape-curriculum` | 固定 12 个任务槽，按等级改变出生位置、朝向和目标 |

可以先检查早期策略是否会主动前进。下面的 1 是评估阶段编号。该命令测平地定向任务，指标不要直接与全地形主测集比较。

```bash
python -m tiangong_long.forward_eval runs/front/model_500.pt 1 runs/front/eval.json
```

混合课程示例。把 CK 指向自行训练得到的远目标或平地混合完整检查点，确保并行数仍为 2,048。以下阶段停用早期的前进与转向进度引导，避免强迫机器人始终向前走。

```bash
CK=runs/flat/model_4050.pt
python -m tiangong_long.train --backend isaac --num-envs 2048 \
  --resume "$CK" --run runs/complex --limit 500 --save-every 50 \
  --forward-stage 4 --flat-mix --complex-mix --route-budget \
  --forward-weight 0 --turn-weight 0 --broad-weight 0.5
```

## 变更地形与恢复训练

- 保存的 `level` 按环境编号排列。由平地混合转入复杂地形时，保留原平地环境等级，新增环境从零开始。切换窄门或脱困课程时还会检查列标识，避免把旧地形等级直接套给新任务。
- `--goal-alignment` 加入近目标转向练习和连续达标计数，当前为一帧。历史 0.5 s 保持实验见 [奖励说明](REWARDS.md)。
- `--rebalance-escape` 要求 2,048 个并行环境、完整的脱困课程存档及兼容的列分配。用 [complex_mix.py](../tiangong_long/complex_mix.py) 核对迁移条件。
- `--phase-a` 是针对既有训练分支的迁移逻辑。首次迁移检查第 12,400 轮的指定列分布，后续可从已有 Phase A 的完整存档恢复。不要更改检查点编号绕过校验。
- [第 13,450 轮配置](config-13450.json) 记录了最后从 12,850 轮续训 600 轮的参数。其中平地 U/V 后退惩罚为 −0.5，U/V 时限系数为 2。配置用于对照，训练入口读取命令行参数。仅靠仓库内的 Actor 权重无法接续这条训练分支。
- `forward_chain.py` 和 `long_chain.py` 保存早期实验的固定目录及晋级判断，依赖当时的存档。新实验使用 `train` 和 `forward_eval` 显式指定路径。

## 记录和排查

每个训练目录保存配置、TensorBoard 事件、逐轮指标和检查点。恢复时模型和优化器状态会加载，仿真、传感器和循环记忆重新初始化。评估时比较同一组起点、目标、地形和时间预算。尤其要分清以下指标。

- 进入目标位置范围和同时满足最终朝向。
- 从入口外直接绕开和进入死胡同后再退出来。
- 每次落脚是否跨级和整个楼梯任务是否成功。
- 短期奖励上升和其他场景是否退化。

若 Warp 内核缓存目录只读，可设置 `export WARP_CACHE_PATH="$PWD/.warp-cache"`。显存不足时先降低评测的 `--count` 或训练的 `--microbatch-envs`，后者只降低优化时的峰值。改变并行环境总数可能破坏已有地形等级映射。
