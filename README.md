# Grid2Op l2rpn_case14_sandbox 功率调度智能体框架

这个仓库提供一个最小可运行的训练 + 测试框架，用于 `l2rpn_case14_sandbox` 拓扑环境的功率调度（redispatch）智能体。框架采用线性策略 + CEM（Cross-Entropy Method）进行训练，便于快速搭建与扩展。

## 目录结构
- `grid_agent/config.py`：环境、特征、训练、评估配置
- `grid_agent/env.py`：环境构建
- `grid_agent/features.py`：观测特征提取
- `grid_agent/policy.py`：线性功率调度策略
- `grid_agent/train.py`：训练入口（CEM）
- `grid_agent/eval.py`：测试/评估入口
- `grid_agent/list_envs.py`：列出可用环境名称

## 安装依赖（uv）
使用 `uv` 安装依赖并运行：

```bash
UV_CACHE_DIR=/tmp/uv-cache uv sync
```

后续运行命令建议使用 `uv run python ...`。

`grid2op` 首次运行会自动下载对应环境数据集（需要网络）。

## 训练
```bash
uv run python -m grid_agent.train \
  --iterations 25 \
  --population 24 \
  --elite-frac 0.2 \
  --init-sigma 0.5 \
  --max-steps 288 \
  --episodes 1 \
  --seed 0 \
  --artifact artifacts/dispatch_cem.npz
```

## 环境列表
查看本机/远程可用环境名称（含 IEEE118 环境名）：
```bash
uv run python -m grid_agent.list_envs
```

## IEEE118 训练与测试
先用 `grid_agent.list_envs` 确认 IEEE118 环境名称，本地显示为 `rte_case118_example`。如果本机未显示该环境，需要先下载对应数据集（联网）或把数据集复制到 Grid2Op 数据目录后再训练。

训练：
```bash
uv run python -m grid_agent.train \
  --env-name rte_case118_example \
  --iterations 25 \
  --population 24 \
  --elite-frac 0.2 \
  --init-sigma 0.5 \
  --max-steps 288 \
  --episodes 1 \
  --seed 0 \
  --artifact artifacts/dispatch_ieee118_cem.npz
```

测试（输出每个 episode 的存活步数与上限）：
```bash
uv run python -m grid_agent.eval \
  --env-name rte_case118_example \
  --episodes 5 \
  --max-steps 5000 \
  --seed 1 \
  --artifact artifacts/dispatch_ieee118_cem.npz
```

## 测试
```bash
uv run python -m grid_agent.eval \
  --episodes 5 \
  --max-steps 288 \
  --seed 1 \
  --artifact artifacts/dispatch_cem.npz
```

## 设计说明
- 训练使用 CEM 搜索线性策略参数，目标是最大化环境奖励。
- 策略输出为每个机组的 redispatch 量，并自动根据机组爬坡上下限裁剪。
- 特征由 `load_p`、`prod_p`、`rho` 组成，适合后续扩展为更复杂的策略网络。

## 可扩展方向
- 替换为非线性策略（MLP / Transformer）
- 引入自定义奖励与安全约束
- 多任务训练或更多拓扑动作（拓扑开关）
