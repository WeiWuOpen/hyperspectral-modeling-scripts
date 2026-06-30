#!/bin/bash

INPUT_FOLDER="/user/ww/gaoguangpu/testData"
OUTPUT_DIR="/user/ww/gaoguangpu/predict_results/test5"
MODEL_DIR="/user/ww/gaoguangpu/fenlei_xiangya_0425/"

MAX_PARALLEL=4

PREPROC_METHOD="SNV"
WINDOW_LENGTH=15
POLYORDER=3

MODEL_TYPE="transformer"
NUM_FOLDS=5
BATCH_SIZE=2560

MIN_WAVELENGTH=400
MAX_WAVELENGTH=950

DEVICE="cuda"
PREFER_TUNED=true
MODEL_PHASE=0
PROBABILITY_THRESHOLD=0.8

CASCADE_PREDICTION=true

NO_LOG=0

show_help() {
    echo "批量光谱数据分类预测脚本"
    echo ""
    echo "该脚本使用内部定义的参数进行批量预测，无需命令行参数。"
    echo "如需修改配置，请编辑脚本顶部的配置参数部分。"
    echo ""
    echo "当前配置："
    echo "  输入文件夹: $INPUT_FOLDER"
    echo "  输出目录: $OUTPUT_DIR"
    echo "  模型目录: $MODEL_DIR"
    echo "  最大并行数: $MAX_PARALLEL"
    echo "  预处理方法: $PREPROC_METHOD"
    echo "  模型类型: $MODEL_TYPE"
    echo "  设备: $DEVICE"
    echo "  概率阈值: $PROBABILITY_THRESHOLD"
    echo ""
    echo "用法: $0 [--help|-h]"
    exit 1
}

if [ "$1" = "--help" ] || [ "$1" = "-h" ]; then
    show_help
fi

if [ ! -d "$INPUT_FOLDER" ]; then
    echo "错误: 输入文件夹 '$INPUT_FOLDER' 不存在"
    echo "请修改脚本中的 INPUT_FOLDER 参数或创建该文件夹"
    exit 1
fi

total_files=$(find "$INPUT_FOLDER" -type f | wc -l)
echo "在文件夹 '$INPUT_FOLDER' 中找到 $total_files 个文件"
echo "将使用最多 $MAX_PARALLEL 个并行任务进行处理"

mkdir -p "$OUTPUT_DIR"

log_dir="./batch_predict_logs"
if [ $NO_LOG -eq 0 ]; then
    mkdir -p "$log_dir"
    echo "日志将保存在: $log_dir"
else
    echo "不保存单独的日志文件"
fi

tmp_dir=$(mktemp -d)
mkdir -p "$tmp_dir/running"
mkdir -p "$tmp_dir/completed"
mkdir -p "$tmp_dir/failed"

run_predict_task() {
    local file="$1"
    local task_id="$2"
    local filename=$(basename "$file")

    touch "$tmp_dir/running/$task_id"

    local cmd="python predict_classification.py --input_file \"$file\""
    cmd="$cmd --preproc_method $PREPROC_METHOD"
    cmd="$cmd --window_length $WINDOW_LENGTH"
    cmd="$cmd --polyorder $POLYORDER"
    cmd="$cmd --model_dir \"$MODEL_DIR\""
    cmd="$cmd --output_dir \"$OUTPUT_DIR\""
    cmd="$cmd --batch_size $BATCH_SIZE"
    cmd="$cmd --model_type $MODEL_TYPE"
    cmd="$cmd --num_folds $NUM_FOLDS"
    cmd="$cmd --min_wavelength $MIN_WAVELENGTH"
    cmd="$cmd --max_wavelength $MAX_WAVELENGTH"
    cmd="$cmd --device $DEVICE"
    cmd="$cmd --probability_threshold $PROBABILITY_THRESHOLD"

    if [ "$PREFER_TUNED" = true ]; then
        cmd="$cmd --prefer_tuned"
    fi

    if [ "$CASCADE_PREDICTION" = true ]; then
        cmd="$cmd --cascade_prediction"
    fi

    cmd="$cmd --model_phase $MODEL_PHASE"

    if [ $NO_LOG -eq 0 ]; then
        local log_file="$log_dir/${filename}.log"
        eval "$cmd" > "$log_file" 2>&1
        local exit_code=$?
    else
        eval "$cmd" > /dev/null 2>&1
        local exit_code=$?
    fi

    rm -f "$tmp_dir/running/$task_id"

    if [ $exit_code -eq 0 ]; then
        echo "✓ 成功处理: $filename"
        touch "$tmp_dir/completed/$task_id"
    else
        echo "✗ 处理失败: $filename"
        if [ $NO_LOG -eq 0 ]; then
            echo "  查看日志: $log_file"
        fi
        touch "$tmp_dir/failed/$task_id"
    fi
}

count=0
successful=0
failed=0

task_id=0

echo "开始批量预测处理..."
echo "当前配置参数："
echo "  预处理方法: $PREPROC_METHOD"
echo "  模型类型: $MODEL_TYPE"
echo "  设备: $DEVICE"
echo "  概率阈值: $PROBABILITY_THRESHOLD"
echo "  最大并行数: $MAX_PARALLEL"
echo ""

for file in "$INPUT_FOLDER"/*; do
    if [ -f "$file" ]; then
        count=$((count + 1))
        task_id=$((task_id + 1))
        filename=$(basename "$file")

        echo "[$count/$total_files] 安排处理: $filename"

        run_predict_task "$file" "$task_id" &

        running_tasks=$(ls -1 "$tmp_dir/running" | wc -l)

        while [ $running_tasks -ge $MAX_PARALLEL ]; do
            sleep 0.5
            running_tasks=$(ls -1 "$tmp_dir/running" | wc -l)
        done
    fi
done

echo "等待所有任务完成..."
wait

successful=$(ls -1 "$tmp_dir/completed" | wc -l)
failed=$(ls -1 "$tmp_dir/failed" | wc -l)

echo "----------------------------------------"
echo "批量处理完成，统计信息:"
echo "总处理文件数: $count"
echo "成功处理文件: $successful"
echo "处理失败文件: $failed"
if [ $NO_LOG -eq 0 ]; then
    echo "详细日志保存在: $log_dir"
fi

rm -rf "$tmp_dir"

echo "所有预测任务已完成！"
