# LabUtopia 常见问题排查

## 环境相关问题

### ModuleNotFoundError: No module named 'IPython'
**解决**: `pip install IPython`

### Isaac Sim 启动失败
**检查**:
- GPU 是否为 RTX 系列（A100/A800 不支持）
- CUDA 版本是否为 12.6
- 是否激活了正确的 conda 环境

## 数据收集问题

### headless 参数不生效
**症状**: 服务器上仍尝试打开 GUI 窗口
**修复**: 确认 `main.py` 第 27 行使用 `args.headless`

### 内存不足
**修复**: 注释掉 `config/level1_pick.yaml` 中的 camera_3

## 训练问题

### camera_names 不匹配
**症状**: 训练时报错找不到相机
**修复**: 统一使用 `[camera_1_rgb, camera_2_rgb]`

### 数据集加载报错
**症状**: `episode_ids` 未定义或找不到文件
**修复**: 确保 `act_image_dataset.py` 先检查 .h5 文件

## 推理问题

### pickle.UnpicklingError
**原因**: PyTorch 2.6+ 默认 weights_only=True
**修复**: 添加 `weights_only=False`

### KeyError: 'state_dict'
**原因**: 检查点格式为 `state_dicts['model']`
**修复**: 支持两种格式的检测

### UnsupportedInterpolationType: eval
**原因**: 未注册 eval resolver
**修复**: `OmegaConf.register_new_resolver("eval", eval, replace=True)`

### ValueError: too many values to unpack
**原因**: 输入数据形状不匹配
**修复**: squeeze 掉 n_obs_steps=1 时的时间维度

### "OpenPI client not found" 警告
**说明**: 这是正常警告，不影响 local 模式运行

## 性能优化

### 减少内存使用
```yaml
# config/level1_pick.yaml
max_episodes: 2
task:
  max_steps: 100
```

### 快速验证
训练时先使用 5 轮快速验证流程是否正常，再增加轮数。
