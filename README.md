# Grid2Op l2rpn_case14_sandbox 功率调度智能体框架

这个仓库提供一个最小可运行的训练 + 测试框架，用于 `l2rpn_case14_sandbox` 拓扑环境的功率调度（redispatch）智能体。框架采用线性策略 + CEM（Cross-Entropy Method）进行训练，便于快速搭建与扩展。

## 目录结构
- `grid_agent/config.py`：环境、特征、训练、评估配置
- `grid_agent/env.py`：环境构建
- `grid_agent/features.py`：观测特征提取
- `grid_agent/policy.py`：线性功率调度策略
- `grid_agent/train.py`：训练入口（CEM）
- `grid_agent/eval.py`：测试/评估入口

## 安装依赖
使用你现有的虚拟环境工具安装依赖：

```bash
pip install -e .
```

`grid2op` 首次运行会自动下载 `l2rpn_case14_sandbox` 数据集（需要网络）。

## 训练
```bash
python -m grid_agent.train \
  --iterations 25 \
  --population 24 \
  --elite-frac 0.2 \
  --init-sigma 0.5 \
  --max-steps 288 \
  --episodes 1 \
  --seed 0 \
  --artifact artifacts/dispatch_cem.npz
```

## 测试
```bash
python -m grid_agent.eval \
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
