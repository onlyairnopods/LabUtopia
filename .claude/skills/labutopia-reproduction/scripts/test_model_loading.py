#!/usr/bin/env python3
"""
测试模型加载和推理引擎初始化
用于验证修复是否有效，避免直接运行完整仿真
"""

import torch
import hydra
from omegaconf import OmegaConf
import numpy as np

# 注册eval解析器
OmegaConf.register_new_resolver("eval", eval, replace=True)

from policy.model.common.normalizer import LinearNormalizer


def test_checkpoint_loading(
    checkpoint_path=None,
    config_path=None,
    normalizer_path=None
):
    """测试检查点加载"""
    print("=" * 50)
    print("测试模型加载和前向传播")
    print("=" * 50)

    # 默认路径（根据实际训练输出修改）
    if checkpoint_path is None:
        checkpoint_path = "outputs/train/2026.03.02/21.12.45_train_act_image_pick_open/checkpoints/latest.ckpt"
        config_path = "outputs/train/2026.03.02/21.12.45_train_act_image_pick_open/.hydra/config.yaml"
        normalizer_path = "outputs/train/2026.03.02/21.12.45_train_act_image_pick_open/checkpoints/normalize.ckpt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    try:
        # 1. 加载检查点（PyTorch 2.6+ 需要 weights_only=False）
        print(f"\n[1/4] 加载检查点...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        print(f"  ✓ 检查点加载成功")
        print(f"  - 检查点键: {list(checkpoint.keys())}")

        # 2. 加载配置
        print(f"\n[2/4] 加载训练配置...")
        config = OmegaConf.load(config_path)
        print(f"  ✓ 配置加载成功")
        print(f"  - 策略类型: {config.policy._target_}")

        # 3. 实例化策略模型
        print(f"\n[3/4] 实例化策略模型...")
        policy = hydra.utils.instantiate(config.policy)
        print(f"  ✓ 策略模型实例化成功")

        # 4. 加载状态字典（支持两种格式）
        print(f"\n[4/4] 加载模型权重...")
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print(f"  - 使用 'state_dict' 格式")
        elif 'state_dicts' in checkpoint and 'model' in checkpoint['state_dicts']:
            state_dict = checkpoint['state_dicts']['model']
            print(f"  - 使用 'state_dicts.model' 格式")
        else:
            raise ValueError(f"无法找到模型状态字典")

        # 过滤EMA键，保留其他键（不移除 'model.' 前缀）
        new_state_dict = {k: v for k, v in state_dict.items() if "ema" not in k}
        print(f"  - 过滤后键数: {len(new_state_dict)}")

        policy.load_state_dict(new_state_dict)
        policy.eval()
        policy.to(device)
        print(f"  ✓ 模型权重加载成功")

        # 5. 加载归一化器
        print(f"\n[额外] 加载归一化器...")
        normalizer = LinearNormalizer()
        normalizer.load_state_dict(torch.load(normalizer_path, map_location=device, weights_only=False))
        normalizer.to(device)
        policy.set_normalizer(normalizer)
        print(f"  ✓ 归一化器加载成功")

        # 6. 测试前向传播
        print(f"\n[测试] 执行前向传播...")
        obs_dict = {
            'camera_1_rgb': torch.randn(1, 3, 224, 224, device=device),
            'camera_2_rgb': torch.randn(1, 3, 224, 224, device=device),
            'agent_pose': torch.randn(1, 8, device=device)
        }

        with torch.no_grad():
            prediction = policy.predict_action(obs_dict)
            action = prediction['action'][0].cpu().numpy()
            print(f"  ✓ 前向传播成功")
            print(f"  - 输出动作形状: {action.shape}")

        print("\n" + "=" * 50)
        print("✅ 所有测试通过！模型加载和推理正常。")
        print("=" * 50)
        return True

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import sys
    success = test_checkpoint_loading()
    sys.exit(0 if success else 1)
