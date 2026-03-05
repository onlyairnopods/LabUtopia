#!/bin/bash
# LabUtopia 完整复现脚本
# 按顺序执行所有任务的收集、训练、推理

source ~/anaconda3/etc/profile.d/conda.sh
conda activate labutopia

cd /home/zzh/LZZ/LabUtopia-new

# 任务列表
LEVEL1_TASKS=("level1_pick" "level1_place" "level1_press" "level1_shake" "level1_stir" "level1_pour" "level1_open_drawer" "level1_close_drawer" "level1_open_door" "level1_close_door")
LEVEL2_TASKS=("level2_PourLiquid" "level2_HeatLiquid" "level2_TransportBeaker" "level2_ShakeBeaker" "level2_StirGlassrod" "level2_openclose")
LEVEL3_TASKS=("level3_pick" "level3_press" "level3_PourLiquid" "level3_open" "level3_TransportBeaker" "level3_HeatLiquid")
LEVEL4_TASKS=("level4_DeviceOperation" "level4_LiquidMixing" "level4_CleanBeaker" "level4_CleanBeaker7Policy" "level4_OpenTransportPour")
LEVEL5_TASKS=("level5_Navigation" "level5_Mobile_manipulation")

ALL_TASKS=(${LEVEL1_TASKS[@]} ${LEVEL2_TASKS[@]} ${LEVEL3_TASKS[@]} ${LEVEL4_TASKS[@]} ${LEVEL5_TASKS[@]})

echo "=========================================="
echo "LabUtopia 全量复现脚本"
echo "总共 ${#ALL_TASKS[@]} 个任务"
echo "=========================================="

# 执行单个任务的完整流程
run_task() {
    local task=$1
    echo ""
    echo "=========================================="
    echo "[$2/${#ALL_TASKS[@]}] 处理任务: $task"
    echo "=========================================="

    # 数据收集
    echo "[1/3] 数据收集..."
    python batch_reproduce.py --task "$task" --skip-train --skip-infer
    if [ $? -ne 0 ]; then
        echo "[错误] 数据收集失败: $task"
        return 1
    fi

    # 模型训练
    echo "[2/3] 模型训练..."
    python batch_reproduce.py --task "$task" --skip-collect --skip-infer
    if [ $? -ne 0 ]; then
        echo "[错误] 模型训练失败: $task"
        return 1
    fi

    # 推理测试
    echo "[3/3] 推理测试..."
    python batch_reproduce.py --task "$task" --skip-collect --skip-train
    if [ $? -ne 0 ]; then
        echo "[错误] 推理测试失败: $task"
        return 1
    fi

    echo "[成功] 任务 $task 完成!"
    return 0
}

# 执行所有任务
total=${#ALL_TASKS[@]}
for i in "${!ALL_TASKS[@]}"; do
    task="${ALL_TASKS[$i]}"
    idx=$((i + 1))

    echo ""
    echo "######################################################################"
    echo "# 进度: [$idx/$total] - $task"
    echo "######################################################################"

    run_task "$task" "$idx"
    if [ $? -ne 0 ]; then
        echo "[警告] 任务 $task 执行失败，继续下一个任务..."
    fi

done

echo ""
echo "=========================================="
echo "所有任务处理完成!"
echo "=========================================="
python batch_reproduce.py --report
