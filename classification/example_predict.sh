#!/bin/bash

set -e

echo "================================"
echo "交叉验证集成预测 - 快速开始示例"
echo "================================"
echo ""

echo "示例1: 使用Transformer模型和SNV预处理"
echo "-----------------------------------------------"

INPUT_FILE="/path/to/your/new_data.csv"

MODEL_DIR="/path/to/your/model_directory/transformer_all/transformer/SNV"

OUTPUT_FILE="/path/to/output/predictions.csv"

MODEL_TYPE="transformer"
PREPROC_METHOD="SNV"
NUM_FOLDS=5
MIN_WAVELENGTH=400
MAX_WAVELENGTH=950

MODEL_PHASE=0
BATCH_SIZE=2048
DEVICE="cuda"

if [ ! -f "$INPUT_FILE" ]; then
    echo "错误: 输入文件不存在: $INPUT_FILE"
    echo "请修改脚本中的 INPUT_FILE 变量"
    exit 1
fi

if [ ! -d "$MODEL_DIR" ]; then
    echo "错误: 模型目录不存在: $MODEL_DIR"
    echo "请修改脚本中的 MODEL_DIR 变量"
    exit 1
fi

output_dir=$(dirname "$OUTPUT_FILE")
mkdir -p "$output_dir"

echo ""
echo "开始预测..."
echo "  输入文件: $INPUT_FILE"
echo "  模型目录: $MODEL_DIR"
echo "  输出文件: $OUTPUT_FILE"
echo ""

python cv_ensemble_predict.py \
    --input_file "$INPUT_FILE" \
    --model_dir "$MODEL_DIR" \
    --output_csv "$OUTPUT_FILE" \
    --model_type "$MODEL_TYPE" \
    --preproc_method "$PREPROC_METHOD" \
    --num_folds $NUM_FOLDS \
    --min_wavelength $MIN_WAVELENGTH \
    --max_wavelength $MAX_WAVELENGTH \
    --model_phase $MODEL_PHASE \
    --batch_size $BATCH_SIZE \
    --device "$DEVICE" \
    --save_probabilities

if [ $? -eq 0 ]; then
    echo ""
    echo "================================"
    echo "预测完成!"
    echo "================================"
    echo "结果保存在: $OUTPUT_FILE"
    echo "汇总信息: ${OUTPUT_FILE%.csv}_summary.txt"
    echo ""

    if [ -f "${OUTPUT_FILE%.csv}_summary.txt" ]; then
        echo "预测结果概要:"
        cat "${OUTPUT_FILE%.csv}_summary.txt"
    fi
else
    echo ""
    echo "预测失败，请检查错误信息"
    exit 1
fi
