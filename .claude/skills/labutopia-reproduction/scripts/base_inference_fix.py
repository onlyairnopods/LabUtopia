#!/usr/bin/env python3
"""
BaseInferenceEngine 输入数据形状修复

问题: 当 n_obs_steps=1 时，未正确处理时间维度，导致模型输入形状不匹配
错误: ValueError: too many values to unpack (expected 2)

修复位置: controllers/inference_engines/base_inference_engine.py
替换 _prepare_observation_dict 方法
"""

# 将此代码替换 base_inference_engine.py 中的 _prepare_observation_dict 方法

def _prepare_observation_dict(self) -> Dict[str, torch.Tensor]:
    """
    Prepare observation data dictionary

    Returns:
        Processed observation data dictionary with correct shapes for the model
    """
    # 堆叠历史观测数据
    # 当 n_obs_steps=1 时，需要 squeeze 掉时间维度，因为模型期望的是单个样本
    # 形状: [n_obs_steps, H, W, C] -> [H, W, C] (当 n_obs_steps=1)
    obs_dict = {
        obs_key: torch.from_numpy(np.stack(list(hist))).float().to(self.device) / 255.0
        for obs_key, hist in self.obs_history_dict.items()
    }
    obs_dict['agent_pose'] = torch.from_numpy(
        np.stack(list(self.obs_history_pose))
    ).float().to(self.device)

    # 当 n_obs_steps=1 时，squeeze 掉第一个维度（时间维度）
    # 模型期望的输入形状与训练时一致:
    # - 图像: [H, W, C] (unsqueeze后变为 [1, H, W, C] 作为batch维度)
    # - 姿态: [state_dim] (unsqueeze后变为 [1, state_dim] 作为batch维度)
    if self.n_obs_steps == 1:
        for key in obs_dict.keys():
            # squeeze掉时间维度 (第0维，大小为1)
            obs_dict[key] = obs_dict[key].squeeze(0)

    # 添加batch维度
    # 模型期望: [batch_size, ...]
    for key in obs_dict.keys():
        obs_dict[key] = obs_dict[key].unsqueeze(0)

    return obs_dict
