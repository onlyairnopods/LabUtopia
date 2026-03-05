#!/usr/bin/env python3
"""
LabUtopia 批量复现脚本
执行所有任务的收集 -> 训练 -> 推理流程
"""

import os
import sys
# import yaml
from ruamel.yaml import YAML
yaml = YAML()
yaml.preserve_quotes = True  # 保留引号
yaml.indent(mapping=2, sequence=4, offset=2)
import subprocess
import json
from datetime import datetime
from pathlib import Path

# 任务配置列表
TASKS = {
    "level1": [
        "level1_pick",      # 已有
        "level1_place",
        "level1_press",
        "level1_shake",
        "level1_stir",
        "level1_pour",
        "level1_open_drawer",
        "level1_close_drawer",
        "level1_open_door",
        "level1_close_door",
    ],
    "level2": [
        "level2_PourLiquid",
        "level2_HeatLiquid",
        "level2_TransportBeaker",
        "level2_ShakeBeaker",
        "level2_StirGlassrod",
        "level2_openclose",
    ],
    "level3": [
        "level3_pick",
        "level3_press",
        "level3_PourLiquid",
        "level3_open",
        "level3_TransportBeaker",
        "level3_HeatLiquid",
    ],
    "level4": [
        "level4_DeviceOperation",
        "level4_LiquidMixing",
        "level4_CleanBeaker",
        "level4_CleanBeaker7Policy",
        "level4_OpenTransportPour",
    ],
    "level5": [
        "level5_Navigation",
        "level5_Mobile_manipulation",
    ],
}

class TaskReproducer:
    def __init__(self, base_dir="/home/zzh/LZZ/LabUtopia-new"):
        self.base_dir = Path(base_dir)
        self.dataset_dir = Path("/home/zzh/LZZ/LabUtopia-Dataset")
        self.results = {}
        self.status_file = self.base_dir / "reproduce_status.json"

        # 加载已有状态
        if self.status_file.exists():
            with open(self.status_file, 'r') as f:
                self.results = json.load(f)

    def save_status(self):
        """保存复现状态"""
        with open(self.status_file, 'w') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

    def run_command(self, cmd, timeout=3600, env=None):
        """执行命令并返回结果"""
        print(f"\n[执行] {' '.join(cmd)}")
        try:
            result = subprocess.run(
                cmd,
                cwd=self.base_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env or os.environ.copy()
            )
            if result.returncode != 0:
                print(f"[错误] 命令失败:\n{result.stderr[-2000:]}")
                return False, result.stderr
            print(f"[成功] 命令完成")
            return True, result.stdout
        except subprocess.TimeoutExpired:
            print(f"[超时] 命令执行超时")
            return False, "Timeout"
        except Exception as e:
            print(f"[异常] {e}")
            return False, str(e)

    def find_latest_dataset(self, task_name):
        """查找最新的数据集路径"""
        collect_dir = self.base_dir / "outputs" / "collect"
        if not collect_dir.exists():
            return None

        # 查找包含任务名的最新数据集
        candidates = []
        for date_dir in collect_dir.iterdir():
            if date_dir.is_dir():
                for time_dir in date_dir.iterdir():
                    if time_dir.is_dir() and task_name.replace("level", "Level") in time_dir.name:
                        dataset_path = time_dir / "dataset"
                        if dataset_path.exists():
                            candidates.append((time_dir.stat().st_mtime, str(dataset_path)))

        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1]
        return None

    def find_latest_model(self, task_name):
        """查找最新的模型路径"""
        train_dir = self.base_dir / "outputs" / "train"
        if not train_dir.exists():
            return None, None, None

        candidates = []
        for date_dir in train_dir.iterdir():
            if date_dir.is_dir():
                for time_dir in date_dir.iterdir():
                    if time_dir.is_dir() and task_name.replace("level", "") in time_dir.name:
                        ckpt_path = time_dir / "checkpoints" / "latest.ckpt"
                        config_path = time_dir / ".hydra" / "config.yaml"
                        normalizer_path = time_dir / "checkpoints" / "normalize.ckpt"
                        if ckpt_path.exists() and config_path.exists():
                            candidates.append((time_dir.stat().st_mtime, str(ckpt_path), str(config_path), str(normalizer_path)))

        if candidates:
            candidates.sort(reverse=True)
            return candidates[0][1], candidates[0][2], candidates[0][3]
        return None, None, None

    def set_config_mode(self, task_config, mode):
        """设置配置文件中的 mode 字段"""
        config_file = self.base_dir / "config" / f"{task_config}.yaml"

        with open(config_file, 'r') as f:
            content = f.read()

        # 使用正则表达式替换 mode 行
        import re
        # 匹配 mode: xxx 或 mode: "xxx" 或 mode: 'xxx'
        if re.search(r'^mode:\s*["\']?\w+["\']?', content, re.MULTILINE):
            content = re.sub(r'^(mode:\s*)["\']?\w+["\']?', rf'\1"{mode}"', content, flags=re.MULTILINE)
        else:
            # 如果没有 mode 行，在开头添加
            content = f'mode: "{mode}"\n{content}'

        with open(config_file, 'w') as f:
            f.write(content)

        print(f"[配置更新] {task_config} mode={mode}")

    def collect_data(self, task_config):
        """数据收集阶段"""
        task_key = f"{task_config}_collect"

        # 检查是否已有数据集
        existing = self.find_latest_dataset(task_config)
        if existing and task_key not in self.results:
            print(f"[跳过] 已存在数据集: {existing}")
            self.results[task_key] = {"status": "skipped", "dataset_path": existing}
            self.save_status()
            return True, existing

        print(f"\n{'='*60}")
        print(f"[数据收集] {task_config}")
        print(f"{'='*60}")

        # 设置配置为 collect 模式
        self.set_config_mode(task_config, "collect")

        cmd = [
            "python", "main.py",
            f"--config-name={task_config}",
            "--headless",
            "--no-video",
            "--backend=gpu",
        ]

        success, output = self.run_command(cmd, timeout=1800)

        if success:
            dataset_path = self.find_latest_dataset(task_config)
            self.results[task_key] = {
                "status": "success",
                "dataset_path": dataset_path,
                "timestamp": datetime.now().isoformat()
            }
            self.save_status()
            return True, dataset_path
        else:
            self.results[task_key] = {"status": "failed", "error": output[-500:]}
            self.save_status()
            return False, None

    def update_train_config(self, task_config, dataset_path):
        """更新训练配置中的数据集路径"""
        task_name = task_config.replace("level", "").replace("_", "_")
        task_yaml = self.base_dir / "policy" / "config" / "task" / "act.yaml"

        # 读取并更新配置
        with open(task_yaml, 'r') as f:
            config = yaml.load(f)

        config['name'] = task_name.lower()
        config['dataset_path'] = dataset_path

        with open(task_yaml, 'w') as f:
            yaml.dump(config, f)

        print(f"[配置更新] 数据集路径: {dataset_path}")

    def train_model(self, task_config):
        """模型训练阶段"""
        task_key = f"{task_config}_train"

        # 检查是否已有模型
        ckpt, cfg, norm = self.find_latest_model(task_config)
        if ckpt and task_key not in self.results:
            print(f"[跳过] 已存在模型: {ckpt}")
            self.results[task_key] = {"status": "skipped", "model_path": ckpt}
            self.save_status()
            return True, ckpt, cfg, norm

        # 首先获取数据集路径
        dataset_path = self.find_latest_dataset(task_config)
        if not dataset_path:
            print(f"[错误] 未找到数据集，先执行数据收集")
            return False, None, None, None

        # 更新训练配置
        self.update_train_config(task_config, dataset_path)

        print(f"\n{'='*60}")
        print(f"[模型训练] {task_config}")
        print(f"{'='*60}")

        cmd = [
            "python", "train.py",
            "--config-name=train_act_image_workspace",
        ]

        success, output = self.run_command(cmd, timeout=7200)

        if success:
            ckpt, cfg, norm = self.find_latest_model(task_config)
            self.results[task_key] = {
                "status": "success",
                "model_path": ckpt,
                "config_path": cfg,
                "normalizer_path": norm,
                "timestamp": datetime.now().isoformat()
            }
            self.save_status()
            return True, ckpt, cfg, norm
        else:
            self.results[task_key] = {"status": "failed", "error": output[-500:]}
            self.save_status()
            return False, None, None, None

    def update_infer_config(self, task_config, ckpt_path, cfg_path, norm_path):
        """更新推理配置"""
        config_file = self.base_dir / "config" / f"{task_config}.yaml"

        with open(config_file, 'r') as f:
            config = yaml.load(f)

        config['mode'] = 'infer'
        config['infer']['policy_model_path'] = ckpt_path
        config['infer']['policy_config_path'] = cfg_path
        config['infer']['normalizer_path'] = norm_path

        with open(config_file, 'w') as f:
            yaml.dump(config, f)

        print(f"[配置更新] 推理配置已更新")

    def run_inference(self, task_config):
        """推理测试阶段"""
        task_key = f"{task_config}_infer"

        # 获取模型路径
        ckpt, cfg, norm = self.find_latest_model(task_config)
        if not ckpt:
            print(f"[错误] 未找到模型，先执行训练")
            return False

        # 更新推理配置
        self.update_infer_config(task_config, ckpt, cfg, norm)

        # 设置配置为 infer 模式
        self.set_config_mode(task_config, "infer")

        print(f"\n{'='*60}")
        print(f"[推理测试] {task_config}")
        print(f"{'='*60}")

        cmd = [
            "python", "main.py",
            f"--config-name={task_config}",
            "--headless",
            "--no-video",
            "--backend=gpu",
        ]

        success, output = self.run_command(cmd, timeout=1800)

        if success:
            self.results[task_key] = {
                "status": "success",
                "timestamp": datetime.now().isoformat()
            }
            self.save_status()
            return True
        else:
            self.results[task_key] = {"status": "failed", "error": output[-500:]}
            self.save_status()
            return False

    def reproduce_task(self, task_config, skip_collect=False, skip_train=False, skip_infer=False):
        """复现单个任务的完整流程"""
        print(f"\n{'#'*70}")
        print(f"# 开始复现任务: {task_config}")
        print(f"{'#'*70}")

        # 1. 数据收集
        if not skip_collect:
            success, dataset_path = self.collect_data(task_config)
            if not success:
                print(f"[失败] 数据收集阶段失败")
                return False
        else:
            print(f"[跳过] 数据收集阶段")

        # 2. 模型训练
        if not skip_train:
            success, ckpt, cfg, norm = self.train_model(task_config)
            if not success:
                print(f"[失败] 模型训练阶段失败")
                return False
        else:
            print(f"[跳过] 模型训练阶段")

        # 3. 推理测试
        if not skip_infer:
            success = self.run_inference(task_config)
            if not success:
                print(f"[失败] 推理测试阶段失败")
                return False
        else:
            print(f"[跳过] 推理测试阶段")

        print(f"[成功] 任务 {task_config} 复现完成!")
        return True

    def reproduce_all(self, level=None, task=None, skip_collect=False, skip_train=False, skip_infer=False):
        """复现所有任务或指定级别的任务"""
        tasks_to_run = []

        if task:
            # 运行单个任务
            tasks_to_run = [task]
        elif level:
            # 运行指定级别的任务
            tasks_to_run = TASKS.get(level, [])
        else:
            # 运行所有任务
            for level_tasks in TASKS.values():
                tasks_to_run.extend(level_tasks)

        print(f"\n计划复现 {len(tasks_to_run)} 个任务")

        for i, task_config in enumerate(tasks_to_run, 1):
            print(f"\n\n进度: [{i}/{len(tasks_to_run)}]")
            self.reproduce_task(task_config, skip_collect, skip_train, skip_infer)

        # 生成最终报告
        # self.generate_report()

    def generate_report(self):
        """生成复现报告"""
        print(f"\n\n{'='*70}")
        print("复现结果报告")
        print(f"{'='*70}")

        total = 0
        success = 0
        failed = 0
        skipped = 0

        for task_key, result in self.results.items():
            total += 1
            status = result.get("status", "unknown")
            if status == "success":
                success += 1
            elif status == "failed":
                failed += 1
            elif status == "skipped":
                skipped += 1

        print(f"总计: {total}")
        print(f"成功: {success}")
        print(f"失败: {failed}")
        print(f"跳过: {skipped}")
        print(f"成功率: {success/total*100:.1f}%" if total > 0 else "N/A")

        # 保存详细报告
        report_file = self.base_dir / "reproduce_report.json"
        with open(report_file, 'w') as f:
            json.dump({
                "summary": {
                    "total": total,
                    "success": success,
                    "failed": failed,
                    "skipped": skipped,
                },
                "details": self.results,
                "timestamp": datetime.now().isoformat()
            }, f, indent=2, ensure_ascii=False)

        print(f"\n详细报告已保存: {report_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LabUtopia 批量复现脚本")
    parser.add_argument("--level", choices=["level1", "level2", "level3", "level4", "level5"],
                        help="指定要复现的级别")
    parser.add_argument("--task", help="指定要复现的单个任务")
    parser.add_argument("--skip-collect", action="store_true", help="跳过数据收集")
    parser.add_argument("--skip-train", action="store_true", help="跳过模型训练")
    parser.add_argument("--skip-infer", action="store_true", help="跳过推理测试")
    parser.add_argument("--report", action="store_true", help="仅生成报告")

    args = parser.parse_args()

    reproducer = TaskReproducer()

    if args.report:
        reproducer.generate_report()
    else:
        reproducer.reproduce_all(
            level=args.level,
            task=args.task,
            skip_collect=args.skip_collect,
            skip_train=args.skip_train,
            skip_infer=args.skip_infer
        )
