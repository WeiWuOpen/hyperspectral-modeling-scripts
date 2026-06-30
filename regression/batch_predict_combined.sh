#!/bin/bash

show_help() {
    echo "用法: $0 [选项]"
    echo "选项:"
    echo "  -i, --input_dir PATH      指定输入文件夹路径（必需）"
    echo "  -o, --output_dir PATH     指定输出文件夹路径（可选，默认为 ./combined_results）"
    echo "  -c, --classification_model_dir PATH  分类模型目录（可选）"
    echo "  -r, --regression_train_result_dir PATH  回归模型目录（可选）"
    echo "  -p, --preproc_method METHOD  预处理方法：SG, SNV, MSC（可选，默认为 SNV）"
    echo "  -m, --max_parallel N      最大并行任务数（可选，默认为 GPU 数量）"
    echo "  --classification_model_type TYPE  分类模型类型（可选，默认为 transformer）"
    echo "  --cascade_prediction      启用级联预测（可选）"
    echo "  --classification_script_path PATH  分类脚本路径（可选）/predict_classification.py"
    echo "  --regression_script_path PATH  回归脚本路径（可选）/predict_regression.py"
    echo "  --classification_num_folds N  分类模型折数（可选，默认为 5）"
    echo "  --regression_num_models N  回归模型数量（可选，默认为 5）"
    echo "  --regressor TYPE  回归器类型（可选，默认为 adaboost）"
    echo "  --feature_mode MODE  特征模式（可选，默认为 all_high_dim_features）"
    echo "  -h, --help                显示此帮助信息"
    exit 1
}

INPUT_DIR=""
OUTPUT_DIR="./combined_results"
CLASSIFICATION_MODEL_DIR="./model_results/fenlei/"
REGRESSION_TRAIN_RESULT_DIR="./transformer-adaboost_nestedcv/"
PREPROC_METHOD="SNV"
MAX_PARALLEL=""
CLASSIFICATION_MODEL_TYPE="transformer"
CASCADE_PREDICTION=""
CLASSIFICATION_SCRIPT_PATH=""
REGRESSION_SCRIPT_PATH=""
CLASSIFICATION_NUM_FOLDS=5
REGRESSION_NUM_MODELS=5
REGRESSOR="adaboost"
FEATURE_MODE="all_high_dim_features"

while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        -i|--input_dir)
            INPUT_DIR="$2"
            shift 2
            ;;
        -o|--output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -c|--classification_model_dir)
            CLASSIFICATION_MODEL_DIR="$2"
            shift 2
            ;;
        -r|--regression_train_result_dir)
            REGRESSION_TRAIN_RESULT_DIR="$2"
            shift 2
            ;;
        -p|--preproc_method)
            PREPROC_METHOD="$2"
            shift 2
            ;;
        -m|--max_parallel)
            MAX_PARALLEL="$2"
            shift 2
            ;;
        --classification_model_type)
            CLASSIFICATION_MODEL_TYPE="$2"
            shift 2
            ;;
        --cascade_prediction)
            CASCADE_PREDICTION="--cascade_prediction"
            shift
            ;;
        --classification_script_path)
            CLASSIFICATION_SCRIPT_PATH="$2"
            shift 2
            ;;
        --regression_script_path)
            REGRESSION_SCRIPT_PATH="$2"
            shift 2
            ;;
        --classification_num_folds)
            CLASSIFICATION_NUM_FOLDS="$2"
            shift 2
            ;;
        --regression_num_models)
            REGRESSION_NUM_MODELS="$2"
            shift 2
            ;;
        --regressor)
            REGRESSOR="$2"
            shift 2
            ;;
        --feature_mode)
            FEATURE_MODE="$2"
            shift 2
            ;;
        -h|--help)
            show_help
            ;;
        *)
            echo "未知选项: $1"
            show_help
            ;;
    esac
done

if [ -z "$INPUT_DIR" ]; then
    echo "错误: 必须指定输入文件夹路径!"
    show_help
fi

if [ ! -d "$INPUT_DIR" ]; then
    echo "错误: 输入文件夹 '$INPUT_DIR' 不存在!"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
if [ $GPU_COUNT -eq 0 ]; then
    echo "警告: 未检测到GPU，将使用CPU模式运行!"
    GPU_COUNT=1
    USE_CPU=1
else
    echo "检测到 $GPU_COUNT 个GPU可用."
    USE_CPU=0
fi

if [ -z "$MAX_PARALLEL" ]; then
    MAX_PARALLEL=$GPU_COUNT
fi

echo "最大并行任务数: $MAX_PARALLEL"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -z "$CLASSIFICATION_SCRIPT_PATH" ]; then
    CLASSIFICATION_SCRIPT_PATH="${SCRIPT_DIR}/../fenlei/predict_classification.py"
fi

if [ -z "$REGRESSION_SCRIPT_PATH" ]; then
    REGRESSION_SCRIPT_PATH="${SCRIPT_DIR}/predict_regression.py"
fi

PREDICT_SCRIPT="${SCRIPT_DIR}/predict_combined.py"

if [ ! -f "$PREDICT_SCRIPT" ]; then
    echo "错误: 未找到预测脚本: $PREDICT_SCRIPT"
    exit 1
fi

GPU_STATE_FILE=$(mktemp)
for ((i=0; i<$GPU_COUNT; i++)); do
    echo "free" >> "$GPU_STATE_FILE"
done

declare -a FILES
while IFS= read -r file; do
    FILES+=("$file")
done < <(find "$INPUT_DIR" -type f | sort)

FILE_COUNT=${#FILES[@]}
echo "在 '$INPUT_DIR' 中找到 $FILE_COUNT 个文件."

declare -a PIDS

cleanup() {
    echo "正在清理..."
    for pid in "${PIDS[@]}"; do
        if kill -0 $pid 2>/dev/null; then
            kill $pid 2>/dev/null
        fi
    done
    rm -f "$GPU_STATE_FILE"
    exit 1
}

trap cleanup SIGINT SIGTERM

find_free_gpu() {
    local line_num=1
    while IFS= read -r state; do
        if [ "$state" = "free" ]; then
            echo $((line_num-1))
            return 0
        fi
        ((line_num++))
    done < "$GPU_STATE_FILE"
    echo "-1"
}

mark_gpu_busy() {
    local gpu_id=$1
    awk -v n=$((gpu_id+1)) -v s="busy" 'NR==n {$0=s} {print}' "$GPU_STATE_FILE" > "${GPU_STATE_FILE}.tmp"
    mv "${GPU_STATE_FILE}.tmp" "$GPU_STATE_FILE"
}

mark_gpu_free() {
    local gpu_id=$1
    awk -v n=$((gpu_id+1)) -v s="free" 'NR==n {$0=s} {print}' "$GPU_STATE_FILE" > "${GPU_STATE_FILE}.tmp"
    mv "${GPU_STATE_FILE}.tmp" "$GPU_STATE_FILE"
}

process_file() {
    local file=$1
    local gpu_id=$2
    local file_basename=$(basename "$file")
    local file_output_dir="${OUTPUT_DIR}/${file_basename%.*}"

    mkdir -p "$file_output_dir"

    echo "开始处理文件: $file_basename (GPU $gpu_id)"

    local cmd
    if [ $USE_CPU -eq 1 ]; then
        cmd="python $PREDICT_SCRIPT --input_file=\"$file\" --device=cpu"
    else
        cmd="python $PREDICT_SCRIPT --input_file=\"$file\" --gpu=$gpu_id --device=cuda"
    fi

    cmd+=" --output_dir=\"$file_output_dir\""
    cmd+=" --preproc_method=$PREPROC_METHOD"
    cmd+=" --classification_model_dir=\"$CLASSIFICATION_MODEL_DIR\""
    cmd+=" --regression_train_result_dir=\"$REGRESSION_TRAIN_RESULT_DIR\""
    cmd+=" --classification_script_path=\"$CLASSIFICATION_SCRIPT_PATH\""
    cmd+=" --regression_script_path=\"$REGRESSION_SCRIPT_PATH\""
    cmd+=" --classification_model_type=$CLASSIFICATION_MODEL_TYPE"
    cmd+=" --classification_num_folds=$CLASSIFICATION_NUM_FOLDS"
    cmd+=" --regression_num_models=$REGRESSION_NUM_MODELS"
    cmd+=" --regressor=$REGRESSOR"
    cmd+=" --feature_mode=$FEATURE_MODE"

    if [ ! -z "$CASCADE_PREDICTION" ]; then
        cmd+=" $CASCADE_PREDICTION"
    fi

    eval $cmd

    local status=$?
    echo "文件处理完成: $file_basename (GPU $gpu_id) - 状态: $status"

    mark_gpu_free $gpu_id
}

processed=0
for file in "${FILES[@]}"; do
    while true; do
        gpu_id=$(find_free_gpu)

        if [ $gpu_id -ne -1 ]; then
            mark_gpu_busy $gpu_id
            process_file "$file" $gpu_id &
            PIDS+=($!)
            ((processed++))
            echo "已分配任务: $processed/$FILE_COUNT"
            break
        else
            sleep 1

            for i in "${!PIDS[@]}"; do
                if ! kill -0 ${PIDS[$i]} 2>/dev/null; then
                    unset PIDS[$i]
                fi
            done
        fi
    done
done

echo "等待所有任务完成..."
wait

rm -f "$GPU_STATE_FILE"

echo "所有文件处理完成!"
echo "结果保存在: $OUTPUT_DIR"
