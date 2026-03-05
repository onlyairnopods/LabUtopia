import torch
import hydra
import numpy as np
from omegaconf import OmegaConf
from typing import Dict
import pandas as pd

from .base_inference_engine import BaseInferenceEngine
from policy.model.common.normalizer import LinearNormalizer

# 新加：
# 注册eval解析器，允许在配置中使用${eval:'...'}进行表达式求值
# 这是训练配置中使用的解析器，推理时也需要注册
OmegaConf.register_new_resolver("eval", eval, replace=True)


class LocalModelInferenceEngine(BaseInferenceEngine):
    """
    本地模型推理引擎 - 使用本地PyTorch模型进行推理

    功能:
        1. 加载训练好的策略模型(checkpoint)
        2. 加载模型配置和归一化参数
        3. 根据观测数据预测机器人动作

    配置需求 (cfg.infer):
        - policy_model_path: 模型检查点路径 (.ckpt文件)
        - policy_config_path: 训练配置路径 (.hydra/config.yaml)
        - normalizer_path: 数据归一化参数路径 (normalize.ckpt)

    使用流程:
        1. _init_inference_engine(): 初始化模型
        2. _predict_action(): 输入观测，输出动作
        3. close(): 释放资源
    """
    
    def _get_n_obs_steps(self) -> int:
        """
        获取观测步数

        从训练配置中读取n_obs_steps，决定模型需要多少帧历史观测

        Returns:
            int: 观测步数（通常为1，表示只使用当前帧）
        """
        # 从训练配置中读取n_obs_steps
        config = OmegaConf.load(self.cfg.infer.policy_config_path)
        return config.n_obs_steps
    
    def _init_inference_engine(self):
        """
        初始化本地模型推理引擎

        执行流程:
            1. 加载模型检查点 (checkpoint)
            2. 加载训练配置
            3. 实例化策略模型并加载权重
            4. 处理多GPU训练产生的state_dict前缀
            5. 加载数据归一化器
            6. 将模型设为评估模式
        """
        # 加载模型检查点（包含训练好的权重）
        # weights_only=False 兼容 PyTorch 2.6+，因为检查点包含 omegaconf 对象
        print(f"  正在加载模型检查点: {self.cfg.infer.policy_model_path}")
        self.checkpoint = torch.load(self.cfg.infer.policy_model_path, map_location=self.device, weights_only=False)
        print(f"  ✓ 模型检查点加载成功")

        # 加载训练配置
        print(f"  正在加载训练配置: {self.cfg.infer.policy_config_path}")
        self.config = OmegaConf.load(self.cfg.infer.policy_config_path)
        print(f"  ✓ 训练配置加载成功")

        # 实例化策略模型（根据配置创建模型结构）
        print(f"  正在实例化策略模型...")
        self.policy = hydra.utils.instantiate(self.config.policy)
        print(f"  ✓ 策略模型实例化成功")

        # 处理state_dict：移除多GPU训练产生的'model.'前缀
        # 支持两种检查点格式: ['state_dict'] 或 ['state_dicts']['model']
        if 'state_dict' in self.checkpoint:
            state_dict = self.checkpoint['state_dict']
        elif 'state_dicts' in self.checkpoint and 'model' in self.checkpoint['state_dicts']:
            state_dict = self.checkpoint['state_dicts']['model']
        else:
            raise ValueError(f"无法找到模型状态字典，检查点键: {list(self.checkpoint.keys())}")

        # 过滤EMA相关键，其余保持原样
        # 注意：检查点中的键名已与模型期望的键名匹配，不需要移除'model.'前缀
        new_state_dict = {k: v for k, v in state_dict.items() if "ema" not in k}

        # 加载模型权重并设为评估模式
        self.policy.load_state_dict(new_state_dict)
        self.policy.eval()
        self.policy.to(self.device)

        # 加载数据归一化器（用于输入预处理）
        print(f"  正在加载归一化器...")
        if hasattr(self.cfg.infer, 'normalizer_path'):
            normalizer = LinearNormalizer()
            normalizer.load_state_dict(torch.load(self.cfg.infer.normalizer_path, map_location=self.device, weights_only=False))
            print(f"  ✓ 归一化器加载成功")
        else:
            # 如果没有指定归一化器路径，从数据集重新计算
            print(f"  未找到归一化器路径，从数据集重新计算...")
            dataset = hydra.utils.instantiate(self.config.task.dataset)
            normalizer = dataset.get_normalizer()
            print(f"  ✓ 从数据集计算归一化器成功")

        normalizer.to(self.device)
        self.policy.set_normalizer(normalizer)

        print(f"✓ 本地模型推理引擎初始化完成，设备: {self.device}")
    
    def _predict_action(self, obs_dict: Dict[str, torch.Tensor], language_instruction: str = "") -> np.ndarray:
        """
        使用本地模型预测动作

        Args:
            obs_dict: 观测数据字典，包含:
                - camera_1_rgb: 相机1图像 [B, T, C, H, W]
                - camera_2_rgb: 相机2图像 [B, T, C, H, W]
                - agent_pose: 机械臂位姿 [B, T, D]
            language_instruction: 语言指令（可选，当前未使用）

        Returns:
            np.ndarray: 预测的关节位置 [action_dim]
        """
        with torch.no_grad():
            prediction = self.policy.predict_action(obs_dict)
            joint_positions = prediction['action'][0].cpu().numpy()

        return joint_positions

    def close(self):
        """
        关闭推理引擎并释放资源

        清理内容:
            - 删除模型和检查点
            - 清空GPU缓存
        """
        if hasattr(self, 'policy'):
            del self.policy
        if hasattr(self, 'checkpoint'):
            del self.checkpoint
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        print("✓ 本地模型推理引擎已关闭") 