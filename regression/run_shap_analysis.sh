#!/bin/bash

DATA_FILE="data/regression_data.xlsx"
SHEET_NAME="SNV"
OUTPUT_DIR="results/shap/"
MODEL_DIR="results/regression/"
REGRESSOR="adaboost"
FEATURE_MODE="all_high_dim_features"
GPU=0

while [[ $# -gt 0 ]]; do
    key="$1"
    case $key in
        --data_file)
            DATA_FILE="$2"
            shift 2
            ;;
        --sheet_name)
            SHEET_NAME="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --model_dir)
            MODEL_DIR="$2"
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
        --gpu)
            GPU="$2"
            shift 2
            ;;
        *)
            echo "未知选项: $1"
            exit 1
            ;;
    esac
done

echo "启动SHAP分析..."
echo "数据文件: $DATA_FILE"
echo "Sheet名称: $SHEET_NAME"
echo "输出目录: $OUTPUT_DIR"
echo "模型目录: $MODEL_DIR"
echo "回归器类型: $REGRESSOR"
echo "特征模式: $FEATURE_MODE"
echo "GPU编号: $GPU"
echo "-------------------------------"

python explain-regression.py \
    --data_file "$DATA_FILE" \
    --sheet_name "$SHEET_NAME" \
    --output_dir "$OUTPUT_DIR" \
    --train_result_dir "$MODEL_DIR" \
    --regressor "$REGRESSOR" \
    --feature_mode "$FEATURE_MODE" \
    --gpu "$GPU"

if [ $? -eq 0 ]; then
    echo "SHAP分析成功完成!"
    echo "结果保存在: $OUTPUT_DIR/$SHEET_NAME"_"$REGRESSOR"
else
    echo "SHAP分析失败，请检查日志信息!"
fi
