#!/bin/bash

set -e

echo "=============================================================================="
echo "                    高光谱数据分类模型训练脚本                                "
echo "                   Hyperspectral Data Classification Training                 "
echo "=============================================================================="
echo ""

INPUT_FILE="data/classification_data.csv"
OUTPUT_DIR="results/classification_$(date +%Y%m%d)/"
RANDOM_SEED=42

GPU_ID="0"

ENABLE_WAVELENGTH_FILTER=true
MIN_WAVELENGTH=400
MAX_WAVELENGTH=950

PREPROC_METHODS="SNV MSC SG"
SG_WINDOW=15
SG_POLYORDER=3
SG_DERIV=0

MODELS="transformer bilstm cnn"

OPTIM_TRIALS=100
OPTIM_EPOCHS=50

LEARNING_RATE=4e-4
WEIGHT_DECAY=1e-4
BATCH_SIZE=2048
LABEL_SMOOTHING=0.01

ETA_MIN=1e-5
WARMUP_RATIO=0.1
MAX_GRAD_NORM=5.0

OUTER_FOLDS=5
INNER_FOLDS=3

EPOCHS=50

N_JOBS=1
NUM_WORKERS=4

HARD_SAMPLE_THRESHOLD=2

print_info() {
    echo -e "\033[0;34m[INFO]\033[0m $1"
}

print_success() {
    echo -e "\033[0;32m[SUCCESS]\033[0m $1"
}

print_warning() {
    echo -e "\033[1;33m[WARNING]\033[0m $1"
}

print_error() {
    echo -e "\033[0;31m[ERROR]\033[0m $1"
}

check_environment() {
    print_info "检查环境..."

    if ! command -v python &> /dev/null; then
        print_error "未找到Python"
        exit 1
    fi
    print_success "Python可用: $(python --version 2>&1)"

    if [ -z "${USE_CPU}" ]; then
        if command -v nvidia-smi &> /dev/null; then
            print_success "GPU可用:"
            nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | head -n 1
        else
            print_warning "未找到nvidia-smi，可能无法使用GPU"
        fi
    fi

    python -c "import torch; import pandas; import numpy; import sklearn" 2>/dev/null
    if [ $? -eq 0 ]; then
        print_success "Python依赖包检查通过"
    else
        print_error "缺少必需的Python包"
        exit 1
    fi

    if [ ! -f "$INPUT_FILE" ]; then
        print_error "输入文件不存在: $INPUT_FILE"
        exit 1
    fi
    print_success "输入文件存在: $INPUT_FILE"

    echo ""
}

show_configuration() {
    echo "=============================================================================="
    echo "                              训练配置信息                                    "
    echo "=============================================================================="
    echo ""
    echo "数据配置:"
    echo "  输入文件: $INPUT_FILE"
    echo "  输出目录: $OUTPUT_DIR"
    echo "  随机种子: $RANDOM_SEED"
    echo ""
    echo "硬件配置:"
    if [ -z "${USE_CPU}" ]; then
        echo "  设备: GPU $GPU_ID"
    else
        echo "  设备: CPU"
    fi
    echo "  数据加载线程: $NUM_WORKERS"
    echo ""
    echo "数据预处理:"
    echo "  波长过滤: $ENABLE_WAVELENGTH_FILTER"
    if [ "$ENABLE_WAVELENGTH_FILTER" = true ]; then
        echo "  波长范围: ${MIN_WAVELENGTH}-${MAX_WAVELENGTH} nm"
    fi
    echo "  预处理方法: $PREPROC_METHODS"
    echo "  困难样本阈值: $HARD_SAMPLE_THRESHOLD"
    echo ""
    echo "模型配置:"
    echo "  模型类型: $MODELS"
    echo ""
    echo "训练配置:"
    echo "  外层折数: $OUTER_FOLDS"
    echo "  内层折数: $INNER_FOLDS"
    echo "  训练轮数: $EPOCHS"
    echo "  批量大小: $BATCH_SIZE"
    echo "  学习率: $LEARNING_RATE"
    echo ""
    echo "超参数优化:"
    echo "  优化尝试: $OPTIM_TRIALS"
    echo "  优化轮数: $OPTIM_EPOCHS"
    echo "  并行作业: $N_JOBS"
    echo ""
    echo "=============================================================================="
    echo ""
}

build_train_command() {
    local cmd="python train_main.py"

    cmd="$cmd --input_file \"$INPUT_FILE\""
    cmd="$cmd --output_dir \"$OUTPUT_DIR\""
    cmd="$cmd --seed $RANDOM_SEED"

    if [ -z "${USE_CPU}" ]; then
        cmd="$cmd --gpu $GPU_ID"
    else
        cmd="$cmd --cpu"
    fi

    if [ ! -z "${TIME_FILTER}" ]; then
        cmd="$cmd --time $TIME_FILTER"
    fi

    if [ "$ENABLE_WAVELENGTH_FILTER" = true ]; then
        cmd="$cmd --wavelength_filter"
        cmd="$cmd --min_wavelength $MIN_WAVELENGTH"
        cmd="$cmd --max_wavelength $MAX_WAVELENGTH"
    fi

    cmd="$cmd --preproc_method $PREPROC_METHODS"
    cmd="$cmd --sg_window $SG_WINDOW"
    cmd="$cmd --sg_polyorder $SG_POLYORDER"
    cmd="$cmd --sg_deriv $SG_DERIV"

    cmd="$cmd --model $MODELS"

    cmd="$cmd --optim_trials $OPTIM_TRIALS"
    cmd="$cmd --optim_epochs $OPTIM_EPOCHS"
    cmd="$cmd --n_jobs $N_JOBS"

    cmd="$cmd --lr $LEARNING_RATE"
    cmd="$cmd --weight_decay $WEIGHT_DECAY"
    cmd="$cmd --batch_size $BATCH_SIZE"
    cmd="$cmd --label_smoothing $LABEL_SMOOTHING"

    cmd="$cmd --eta_min $ETA_MIN"
    cmd="$cmd --warmup_ratio $WARMUP_RATIO"
    cmd="$cmd --max_grad_norm $MAX_GRAD_NORM"

    cmd="$cmd --outer_folds $OUTER_FOLDS"
    cmd="$cmd --inner_folds $INNER_FOLDS"

    cmd="$cmd --hard_sample_threshold $HARD_SAMPLE_THRESHOLD"

    cmd="$cmd --epochs $EPOCHS"

    cmd="$cmd --num_workers $NUM_WORKERS"

    echo "$cmd"
}

main() {
    START_TIME=$(date +%s)

    check_environment

    show_configuration

    echo "是否开始训练? (按Enter继续，Ctrl+C取消)"
    read -r

    mkdir -p "$OUTPUT_DIR"
    print_success "输出目录已创建: $OUTPUT_DIR"

    CONFIG_FILE="$OUTPUT_DIR/train_config.txt"
    show_configuration > "$CONFIG_FILE"
    print_info "配置已保存到: $CONFIG_FILE"

    TRAIN_CMD=$(build_train_command)

    CMD_FILE="$OUTPUT_DIR/train_command.sh"
    echo "#!/bin/bash" > "$CMD_FILE"
    echo "$TRAIN_CMD" >> "$CMD_FILE"
    chmod +x "$CMD_FILE"
    print_info "训练命令已保存到: $CMD_FILE"

    echo ""
    print_info "训练命令:"
    echo "$TRAIN_CMD"
    echo ""

    print_info "开始训练..."
    echo ""
    echo "=============================================================================="
    echo ""

    LOG_FILE="$OUTPUT_DIR/training.log"

    eval "$TRAIN_CMD" 2>&1 | tee "$LOG_FILE"

    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        echo ""
        echo "=============================================================================="
        print_success "训练成功完成!"
        echo "=============================================================================="

        END_TIME=$(date +%s)
        DURATION=$((END_TIME - START_TIME))
        HOURS=$((DURATION / 3600))
        MINUTES=$(((DURATION % 3600) / 60))
        SECONDS=$((DURATION % 60))

        echo ""
        echo "训练统计:"
        echo "  开始时间: $(date -d @$START_TIME '+%Y-%m-%d %H:%M:%S')"
        echo "  结束时间: $(date -d @$END_TIME '+%Y-%m-%d %H:%M:%S')"
        echo "  总耗时: ${HOURS}小时 ${MINUTES}分钟 ${SECONDS}秒"
        echo ""
        echo "输出文件:"
        echo "  模型结果: $OUTPUT_DIR"
        echo "  训练日志: $LOG_FILE"
        echo "  配置文件: $CONFIG_FILE"
        echo ""

        print_info "主要输出文件:"
        find "$OUTPUT_DIR" -maxdepth 2 -type f \( -name "*.csv" -o -name "*.txt" -o -name "*.json" \) | head -n 10

    else
        echo ""
        echo "=============================================================================="
        print_error "训练失败!"
        echo "=============================================================================="
        echo ""
        print_error "请检查日志文件: $LOG_FILE"
        exit 1
    fi
}

main

echo ""
echo "=============================================================================="
print_success "脚本执行完成"
echo "=============================================================================="
echo ""
