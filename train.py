"""
训练脚本 - 用于训练ACT或Diffusion策略模型

Usage:
    # 训练ACT模型
    python train.py --config-name=train_act_image_workspace

    # 训练Diffusion模型
    python train.py --config-name=train_diffusion_unet_image_workspace

工作流程:
    1. 使用Hydra加载配置（从policy/config/目录）
    2. 根据配置中的_target_动态创建对应的workspace类
    3. 调用workspace.run()开始训练

配置说明:
    - config_path: policy/config/ 目录
    - task配置: policy/config/task/*.yaml 指定数据集路径
    - 训练配置: policy/config/train_*.yaml 指定模型参数
"""

import sys
# 设置行缓冲，确保日志实时输出
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import OmegaConf
import pathlib
from policy.workspace.base_workspace import BaseWorkspace

# 注册eval解析器，允许在配置中使用${eval:'...'}进行表达式求值
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.joinpath(
        'policy','config'))
)
def main(cfg: OmegaConf):
    """
    主函数：加载配置并启动训练

    Args:
        cfg: Hydra解析后的配置对象，包含模型、训练、数据等所有参数
    """
    # 解析所有配置引用（如${task.name}）
    OmegaConf.resolve(cfg)

    # 根据配置中的_target_动态导入并实例化workspace类
    # 例如：policy.workspace.train_act_image_workspace.TrainACTImageWorkspace
    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)

    # 启动训练流程
    workspace.run()

if __name__ == "__main__":
    main()
