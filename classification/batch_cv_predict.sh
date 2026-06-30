#!/bin/bash

INPUT_FOLDER="/path/to/new/data"
OUTPUT_DIR="/path/to/output/predictions"
MODEL_DIR="/path/to/trained/models"

MODEL_TYPE="transformer"
PREPROC_METHOD="SNV"
NUM_FOLDS=5

SG_WINDOW=15
SG_POLYORDER=3
SG_DERIV=0

MIN_WAVELENGTH=400
MAX_WAVELENGTH=950

MODEL_PHASE=0

BATCH_SIZE=2048
DEVICE="cuda"

SAVE_PROBABILITIES=false
SAVE_INDIVIDUAL_FOLDS=false

MAX_PARALLEL=4

LOG_DIR="./cv_predict_logs"
SAVE_LOGS=true

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

show_help() {
    cat << EOF
批量交叉验证集成预测脚本

用法: $0 [选项]

该脚本使用训练好的交叉验证模型对新数据进行预测。
配置参数请编辑脚本顶部的配置部分。

当前配置:
  输入文件夹: $INPUT_FOLDER
  输出目录: $OUTPUT_DIR
  模型目录: $MODEL_DIR
  模型类型: $MODEL_TYPE
  预处理方法: $PREPROC_METHOD
  Fold数量: $NUM_FOLDS
  设备: $DEVICE
  最大并行数: $MAX_PARALLEL

选项:
  -h, --help          显示此帮助信息
  --check-config      检查配置但不执行
  --dry-run          模拟运行（不实际执行预测）

示例:
  $0
  $0 --check-config
  $0 --dry-run

EOF
    exit 0
}

check_config() {
    local errors=0

    print_info "检查配置..."

    if [ ! -d "$INPUT_FOLDER" ]; then
        print_error "输入文件夹不存在: $INPUT_FOLDER"
        ((errors++))
    else
        local file_count=$(find "$INPUT_FOLDER" -maxdepth 1 -type f \( -name "*.csv" -o -name "*.txt" \) | wc -l)
        if [ $file_count -eq 0 ]; then
            print_error "输入文件夹中没有找到CSV或TXT文件"
            ((errors++))
        else
            print_success "找到 $file_count 个数据文件"
        fi
    fi

    if [ ! -d "$MODEL_DIR" ]; then
        print_error "模型目录不存在: $MODEL_DIR"
        ((errors++))
    else
        print_success "模型目录存在"
    fi

    if [ ! -f "cv_ensemble_predict.py" ]; then
        print_error "未找到 cv_ensemble_predict.py"
        ((errors++))
    else
        print_success "预测脚本存在"
    fi

    if ! command -v python &> /dev/null; then
        print_error "未找到Python"
        ((errors++))
    else
        print_success "Python可用: $(python --version 2>&1)"
    fi

    return $errors
}

DRY_RUN=false
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            ;;
        --check-config)
            check_config
            exit $?
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        *)
            print_error "未知参数: $1"
            echo "使用 --help 查看帮助"
            exit 1
            ;;
    esac
done

echo ""
echo "=============================================================================="
echo "                   批量交叉验证集成预测脚本                                  "
echo "=============================================================================="
echo ""

if ! check_config; then
    print_error "配置检查失败，请修正错误后重试"
    exit 1
fi

echo ""
print_info "配置参数:"
echo "  输入文件夹: $INPUT_FOLDER"
echo "  输出目录: $OUTPUT_DIR"
echo "  模型目录: $MODEL_DIR"
echo "  模型类型: $MODEL_TYPE"
echo "  预处理方法: $PREPROC_METHOD"
echo "  Fold数量: $NUM_FOLDS"
echo "  波长范围: ${MIN_WAVELENGTH}-${MAX_WAVELENGTH} nm"
echo "  设备: $DEVICE"
echo "  批次大小: $BATCH_SIZE"
echo "  最大并行数: $MAX_PARALLEL"
echo ""

if [ "$DRY_RUN" = true ]; then
    print_warning "模拟运行模式，不会实际执行预测"
fi

if [ "$DRY_RUN" = false ]; then
    mkdir -p "$OUTPUT_DIR"
    if [ "$SAVE_LOGS" = true ]; then
        mkdir -p "$LOG_DIR"
        print_info "日志将保存到: $LOG_DIR"
    fi
fi

tmp_dir=$(mktemp -d)
mkdir -p "$tmp_dir/running"
mkdir -p "$tmp_dir/completed"
mkdir -p "$tmp_dir/failed"

cleanup() {
    rm -rf "$tmp_dir"
}
trap cleanup EXIT

run_prediction() {
    local input_file="$1"
    local task_id="$2"
    local filename=$(basename "$input_file")
    local basename="${filename%.*}"

    touch "$tmp_dir/running/$task_id"

    local output_csv="$OUTPUT_DIR/${basename}_predictions.csv"

    local cmd="python cv_ensemble_predict.py"
    cmd="$cmd --input_file \"$input_file\""
    cmd="$cmd --model_dir \"$MODEL_DIR\""
    cmd="$cmd --output_csv \"$output_csv\""
    cmd="$cmd --model_type $MODEL_TYPE"
    cmd="$cmd --preproc_method $PREPROC_METHOD"
    cmd="$cmd --num_folds $NUM_FOLDS"
    cmd="$cmd --min_wavelength $MIN_WAVELENGTH"
    cmd="$cmd --max_wavelength $MAX_WAVELENGTH"
    cmd="$cmd --model_phase $MODEL_PHASE"
    cmd="$cmd --batch_size $BATCH_SIZE"
    cmd="$cmd --device $DEVICE"

    if [ "$PREPROC_METHOD" = "SG" ]; then
        cmd="$cmd --sg_window $SG_WINDOW"
        cmd="$cmd --sg_polyorder $SG_POLYORDER"
        cmd="$cmd --sg_deriv $SG_DERIV"
    fi

    if [ "$SAVE_PROBABILITIES" = true ]; then
        cmd="$cmd --save_probabilities"
    fi

    if [ "$SAVE_INDIVIDUAL_FOLDS" = true ]; then
        cmd="$cmd --save_individual_folds"
    fi

    if [ "$SAVE_LOGS" = true ]; then
        local log_file="$LOG_DIR/${basename}.log"
        eval "$cmd" > "$log_file" 2>&1
        local exit_code=$?
    else
        eval "$cmd" > /dev/null 2>&1
        local exit_code=$?
    fi

    rm -f "$tmp_dir/running/$task_id"

    if [ $exit_code -eq 0 ]; then
        print_success "成功处理: $filename"
        touch "$tmp_dir/completed/$task_id"
    else
        print_error "处理失败: $filename"
        if [ "$SAVE_LOGS" = true ]; then
            echo "  查看日志: $log_file"
        fi
        touch "$tmp_dir/failed/$task_id"
    fi
}

file_list=($(find "$INPUT_FOLDER" -maxdepth 1 -type f \( -name "*.csv" -o -name "*.txt" \)))
total_files=${#file_list[@]}

if [ $total_files -eq 0 ]; then
    print_error "在输入文件夹中未找到任何CSV或TXT文件"
    exit 1
fi

print_info "找到 $total_files 个文件待处理"

if [ "$DRY_RUN" = true ]; then
    echo ""
    print_info "模拟运行 - 将处理以下文件:"
    for file in "${file_list[@]}"; do
        echo "  - $(basename "$file")"
    done
    echo ""
    print_info "模拟运行完成"
    exit 0
fi

echo ""
print_info "开始批量预测..."
echo ""

count=0
task_id=0

for input_file in "${file_list[@]}"; do
    ((count++))
    ((task_id++))
    filename=$(basename "$input_file")

    print_info "[$count/$total_files] 安排处理: $filename"

    run_prediction "$input_file" "$task_id" &

    running_tasks=$(ls -1 "$tmp_dir/running" 2>/dev/null | wc -l)

    while [ $running_tasks -ge $MAX_PARALLEL ]; do
        sleep 1
        running_tasks=$(ls -1 "$tmp_dir/running" 2>/dev/null | wc -l)
    done
done

print_info "等待所有任务完成..."
wait

successful=$(ls -1 "$tmp_dir/completed" 2>/dev/null | wc -l)
failed=$(ls -1 "$tmp_dir/failed" 2>/dev/null | wc -l)

echo ""
echo "=============================================================================="
print_info "批量处理完成"
echo "=============================================================================="
echo ""
echo "  总文件数: $total_files"
print_success "  成功: $successful"
if [ $failed -gt 0 ]; then
    print_error "  失败: $failed"
else
    echo "  失败: $failed"
fi
echo ""
echo "  结果保存在: $OUTPUT_DIR"
if [ "$SAVE_LOGS" = true ]; then
    echo "  日志保存在: $LOG_DIR"
fi
echo ""

if [ $failed -gt 0 ]; then
    print_warning "部分文件处理失败，请检查日志"
    exit 1
else
    print_success "所有文件处理成功!"
    exit 0
fi
