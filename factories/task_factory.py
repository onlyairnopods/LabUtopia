from typing import Dict, Type
from tasks.base_task import BaseTask
from tasks.open_close_task import OpenCloseTask
from tasks.pick_task import PickTask
from tasks.place_task import PlaceTask
from tasks.press_task import PressTask
from tasks.shake_task import ShakeTask
from tasks.stir_task import StirTask
from tasks.pickpour_task import PickPourTask
from tasks.pickplace_task import PickPlaceTask
from tasks.placepress_task import PlacePressTask
from tasks.cleanbeaker_task import CleanBeakerTask
from tasks.device_operate_task import DeviceOperateTask
from tasks.opentransportpour_task import OpenTransportPourTask
from tasks.liquid_mixing_task import LiquidMixingTask
from tasks.navigation_task import NavigationTask
from tasks.mobile_pick_task import MobilePickTask

# 任务注册表：存储任务名称到任务类的映射
_task_registry: Dict[str, Type[BaseTask]] = {}

def register_task(name: str, task_class: Type[BaseTask]):
    """
    注册任务类到全局注册表

    Args:
        name: 任务名称（配置文件中使用的名称）
        task_class: 任务类（继承自BaseTask）

    Example:
        register_task("pick", PickTask)  # 注册抓取任务
    """
    _task_registry[name] = task_class

def create_task(task_name: str, *args, **kwargs) -> BaseTask:
    """
    工厂函数：根据任务名称创建任务实例

    Args:
        task_name: 任务名称（需在注册表中）
        *args, **kwargs: 传递给任务类构造函数的参数

    Returns:
        BaseTask: 任务实例

    Raises:
        ValueError: 如果任务名称未在注册表中找到

    Example:
        task = create_task("pick", cfg=cfg, world=world, robot=robot)
    """
    if task_name not in _task_registry:
        raise ValueError(f"未知任务类型: {task_name}")
    return _task_registry[task_name](*args, **kwargs)


# 注册所有任务类型
# Level 1 - 基础原子任务
register_task("pick", PickTask)           # 抓取任务
register_task("place", PlaceTask)         # 放置任务
register_task("press", PressTask)         # 按压任务
register_task("shake", ShakeTask)         # 摇晃任务
register_task("stir", StirTask)           # 搅拌任务

# Level 2 - 组合任务
register_task("openclose", OpenCloseTask) # 开/关门抽屉任务

# Level 3-5 - 复杂长序列任务
register_task("device_operate", DeviceOperateTask)    # 设备操作任务
register_task("pickpour", PickPourTask)               # 抓取-倾倒任务
register_task("pickplace", PickPlaceTask)             # 抓取-放置任务
register_task("placepress", PlacePressTask)           # 放置-按压任务
register_task("cleanbeaker", CleanBeakerTask)         # 清洗烧杯任务
register_task("OpenTransportPour", OpenTransportPourTask)  # 开-运输-倾倒任务
register_task("LiquidMixing", LiquidMixingTask)       # 液体混合任务

# 导航和移动操作任务
register_task("navigation", NavigationTask)           # 纯导航任务
register_task("mobile_pick", MobilePickTask)          # 移动抓取任务
