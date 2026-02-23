# AAS-18-290_6DOF_manuscript 迁移到 Python 3.10 + PyTorch/TorchRL 的复现路线图

> 说明：当前环境无法直接访问 GitHub 仓库（`CONNECT tunnel failed, response 403`），因此本方案先给你一份“按 manuscript 分支复现”的**可执行迁移蓝图**和**落地文件框架**。你把 manuscript 分支代码放进本仓库后，可以直接运行文末脚本生成“哪些可直接复用、哪些必须改”的清单。

---

## 1. 总体目标与迁移原则

你的目标是：

1. 逻辑、实验设置、超参数、奖励定义、终止条件与原作者完全一致。
2. 运行时升级为 Python 3.10。
3. 深度学习与 RL 训练管线迁移到 PyTorch + TorchRL，尽量避免重复造轮子。

建议采用“三层等价”原则：

- **数学等价**：状态转移方程、积分器、奖励函数、约束、归一化一致。
- **数据等价**：随机种子、初始状态采样分布、批处理维度语义一致。
- **训练等价**：同样的 policy/value 架构、同样 rollout 长度、同样 update 次数与损失权重。

---

## 2. 建议文件框架（manuscript 复现工程）

```text
project_root/
├─ pyproject.toml
├─ README.md
├─ requirements/
│  ├─ base.txt
│  ├─ dev.txt
│  └─ lock.txt
├─ configs/
│  ├─ env/
│  │  └─ sixdof_manuscript.yaml
│  ├─ algo/
│  │  ├─ ppo_manuscript.yaml
│  │  └─ sac_manuscript.yaml
│  └─ experiment/
│     └─ manuscript_repro.yaml
├─ src/
│  └─ aas290/
│     ├─ envs/
│     │  ├─ sixdof_dynamics.py          # 原作者动力学方程迁移
│     │  ├─ reward.py                   # 原作者奖励函数迁移
│     │  ├─ termination.py              # 终止条件迁移
│     │  └─ torchrl_env.py              # 包装成 TorchRL EnvBase
│     ├─ models/
│     │  ├─ actor.py
│     │  ├─ critic.py
│     │  └─ distributions.py
│     ├─ train/
│     │  ├─ build_collector.py          # TorchRL collectors
│     │  ├─ build_loss.py               # PPO/SAC loss from TorchRL
│     │  ├─ train_loop.py
│     │  └─ eval_loop.py
│     ├─ utils/
│     │  ├─ seed.py
│     │  ├─ logging.py
│     │  ├─ checkpoint.py
│     │  └─ numerics.py
│     └─ scripts/
│        ├─ train_manuscript.py
│        └─ eval_manuscript.py
├─ tests/
│  ├─ test_dynamics_equivalence.py
│  ├─ test_reward_equivalence.py
│  ├─ test_seed_reproducibility.py
│  └─ test_smoke_train.py
└─ tools/
   └─ porting_inventory.py
```

---

## 3. 哪些代码可以直接复用（优先原封不动）

下列模块通常可以“逻辑原样迁移”（只做语法/张量 API 适配，不改数学含义）：

1. 常量与物理参数（质量、惯量、控制上限、单位换算）。
2. 动力学方程与运动学变换（坐标变换、姿态更新、积分步骤）。
3. 奖励函数公式（权重与分段逻辑要一致）。
4. 终止/成功判据。
5. 评估指标定义与汇总方式。

### 迁移方式

- 如果原代码是纯数值函数（不依赖深度学习框架），直接复制并补全类型注解。
- 若依赖 NumPy：
  - 保持同名函数，优先用 `torch` 张量重写。
  - 仅在离线分析/画图模块保留 NumPy。

---

## 4. 哪些代码必须修改

1. **训练主循环**：从自写 rollout/update，替换为 TorchRL 的 `Collector + Replay/Batch + Loss`。
2. **策略分布与采样**：用 `ProbabilisticActor`/`TensorDictModule` 管理 action head 与 log-prob。
3. **环境接口**：统一为 TorchRL `EnvBase` + `TensorSpec`。
4. **配置系统**：建议 YAML + dataclass（保证实验可追溯）。
5. **日志与 checkpoint**：统一 step 语义（env step 与 gradient step 分开记）。
6. **Python2/旧语法**（若原仓库有）：`print`, `xrange`, `dict.items()` 视图行为等。

---

## 5. TorchRL 映射建议（避免重复造轮子）

- 环境：`EnvBase` + `CompositeSpec`。
- 数据容器：`TensorDict`。
- 采样器：`SyncDataCollector` 或 `MultiaSyncDataCollector`。
- 损失：
  - PPO：`ClipPPOLoss`（如 manuscript 是 on-policy）。
  - SAC/DDPG/TD3：TorchRL 对应 loss（如 manuscript 是 off-policy）。
- 回放缓存：`TensorDictReplayBuffer` + sampler。
- 变换：`ObservationNorm`, `RewardScaling`, `StepCounter`。

---

## 6. 等价性验证（你最该优先做）

1. **单步动力学对齐**：同样输入 state/action，比较 next_state（误差阈值如 `1e-6`）。
2. **奖励对齐**：随机 1000 组样本，逐项比对 reward term。
3. **轨迹对齐**：固定策略（或固定 action 序列）滚动 N 步，比较累计误差。
4. **统计对齐**：同样 seed 下，成功率/回报曲线趋势一致。

---

## 7. 建议迁移顺序（manuscript 分支）

1. 先复制 manuscript 的环境与数学核心，不接算法。
2. 写等价性单元测试（动力学+奖励+终止）。
3. 再接 TorchRL 的 PPO/SAC 训练脚手架。
4. 最后做日志、checkpoint、可复现实验脚本。

---

## 8. 你现在可以直接执行的动作

1. 把 `AAS-18-290_6DOF_manuscript` 分支源码拷贝进当前仓库（如 `third_party/AAS-18-290-6DOF/`）。
2. 运行：
   ```bash
   python tools/porting_inventory.py --root third_party/AAS-18-290-6DOF --format markdown
   ```
3. 根据输出清单，按“可复用/必须改”开 issue 或任务卡。

