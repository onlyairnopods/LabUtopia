# LabUtopia 项目全局信息

## 环境配置
- **Python环境**: `labutopia` (conda activate labutopia)
- **Isaac Sim版本**: 5.1
- **PyTorch版本**: 2.9.0+cu126
- **外网代理**: 新终端需执行 `proxy_on`

## 数据集位置
- **代码仓库**: `/home/zzh/LZZ/LabUtopia-new`
- **数据集目录**: `/home/zzh/LZZ/LabUtopia-Dataset`

## 快速命令
```bash
# 测试环境
python test_import.py

# 数据收集
python main.py --config-name=level1_pick --headless --no-video --backend=gpu # 一般都开启GPU

# 训练 (ACT)
python train.py --config-name=train_act_image_workspace

# 推理
python main.py --config-name=level1_pick --headless --no-video
```

## 关键路径
- **数据收集输出**: `outputs/collect/日期/时间_任务名/`
- **训练输出**: `outputs/train/日期/时间_模型名_任务名/`
- **推理输出**: `outputs/infer/日期/时间_任务名/`

## 显示模式
- **无头模式**: `--headless` (服务器默认)
- **GUI模式**: 修改 `main.py` 中 `headless: False`

## 已知问题
1. **OpenPI警告**: "OpenPI client not found" 是正常警告，不影响local模式
2. **Isaac Sim退出**: 程序结束时可能有资源清理警告，不影响功能

## 参考文档
- **复现流程总结**: @复现流程总结.md
- **仓库使用指南**: @仓库使用指南.md
