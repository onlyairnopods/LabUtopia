# LabUtopia 复现详细参考

## 项目概述

LabUtopia 是基于 NVIDIA Isaac Sim 5.1 的高保真仿真环境，用于科学具身智能体研究。

## 环境配置

| 组件 | 版本 | 备注 |
|------|------|------|
| Python | 3.11 | - |
| Isaac Sim | 5.1 | 不支持 A100/A800 |
| PyTorch | 2.9.0+cu126 | 2.6+ 需特殊处理 |
| CUDA | 12.6 | - |

## 目录结构

### 代码仓库
`/home/zzh/LZZ/LabUtopia-new`

### 数据集
`/home/zzh/LZZ/LabUtopia-Dataset`

### 输出目录
```
outputs/
├── collect/日期/时间_任务名/         # 数据收集
│   ├── dataset/episode_*.h5
│   └── config.yaml
├── train/日期/时间_模型名_任务名/     # 模型训练
│   ├── checkpoints/latest.ckpt
│   └── .hydra/config.yaml
└── infer/日期/时间_任务名/            # 推理测试
    └── config.yaml
```

## 核心修复详解

### 1. PyTorch 2.6+ 兼容性修复

**问题**: `torch.load` 默认 `weights_only=True` 导致无法加载包含 omegaconf 对象的检查点

**文件**: `controllers/inference_engines/local_model_inference_engine.py`

```python
# 第 64 行
self.checkpoint = torch.load(
    self.cfg.infer.policy_model_path,
    map_location=self.device,
    weights_only=False  # 修复：添加此参数
)

# 第 99 行
normalizer.load_state_dict(torch.load(
    self.cfg.infer.normalizer_path,
    map_location=self.device,
    weights_only=False  # 修复：添加此参数
))
```

### 2. 检查点格式兼容性

**问题**: 训练输出使用 `state_dicts['model']` 而非 `state_dict`

**修复**:
```python
if 'state_dict' in self.checkpoint:
    state_dict = self.checkpoint['state_dict']
elif 'state_dicts' in self.checkpoint and 'model' in self.checkpoint['state_dicts']:
    state_dict = self.checkpoint['state_dicts']['model']
else:
    raise ValueError(f"无法找到模型状态字典，检查点键: {list(self.checkpoint.keys())}")
```

### 3. State Dict 键名处理

**问题**: 错误地移除 'model.' 前缀导致键名不匹配

**修复**: 保留原样，只过滤 'ema' 键
```python
new_state_dict = {k: v for k, v in state_dict.items() if "ema" not in k}
```

### 4. OmegaConf Eval Resolver

**问题**: 训练配置使用 `${eval:...}` 表达式，推理时未注册 resolver

**错误**: `UnsupportedInterpolationType: eval`

**修复**: 在文件顶部添加
```python
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)
```

### 5. 输入数据形状修复

**问题**: `n_obs_steps=1` 时未正确处理时间维度，导致形状不匹配

**错误**: `ValueError: too many values to unpack (expected 2)`

**文件**: `controllers/inference_engines/base_inference_engine.py`

```python
def _prepare_observation_dict(self) -> Dict[str, torch.Tensor]:
    # 堆叠历史观测
    obs_dict = {
        obs_key: torch.from_numpy(np.stack(list(hist))).float().to(self.device) / 255.0
        for obs_key, hist in self.obs_history_dict.items()
    }
    obs_dict['agent_pose'] = torch.from_numpy(
        np.stack(list(self.obs_history_pose))
    ).float().to(self.device)

    # 当 n_obs_steps=1 时，squeeze 掉时间维度
    if self.n_obs_steps == 1:
        for key in obs_dict.keys():
            obs_dict[key] = obs_dict[key].squeeze(0)

    # 添加 batch 维度
    for key in obs_dict.keys():
        obs_dict[key] = obs_dict[key].unsqueeze(0)

    return obs_dict
```

## 训练配置要点

### camera_names 匹配
确保 `policy/config/train_act_image_workspace.yaml` 中的 `camera_names` 与数据集一致：
```yaml
camera_names: [camera_1_rgb, camera_2_rgb]  # 不是 [camera_0, camera_1]
```

### 禁用 wandb
```yaml
wandb:
  mode: disabled
```

### 数据集路径
```yaml
dataset_path: "outputs/collect/日期/时间_任务名/dataset"
```

## 推理配置要点

### level1_pick.yaml 推理模式
```yaml
mode: "infer"
max_episodes: 2  # 测试用少量
task:
  max_steps: 300  # 减少步数

infer:
  type: "local"
  policy_model_path: "outputs/train/日期/时间/checkpoints/latest.ckpt"
  policy_config_path: "outputs/train/日期/时间/.hydra/config.yaml"
  normalizer_path: "outputs/train/日期/时间/checkpoints/normalize.ckpt"
```
