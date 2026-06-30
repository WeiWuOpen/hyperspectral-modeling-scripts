#!/bin/bash

DATA_FILE=${1:-"/path/to/data.csv"}
MODEL_DIR=${2:-"/path/to/model_dir"}
OUTPUT_DIR=${3:-"./shap_results"}
DEVICE=${4:-"cpu"}

mkdir -p "$OUTPUT_DIR"

MODEL_TYPES=("transformer" "bilstm" "cnn")
PREPROC_METHODS=("SNV" "MSC" "SG")

for MODEL_TYPE in "${MODEL_TYPES[@]}"; do
    for PREPROC_METHOD in "${PREPROC_METHODS[@]}"; do
        echo "开始处理: 模型=${MODEL_TYPE}, 预处理=${PREPROC_METHOD}"

        CURRENT_OUTPUT_DIR="${OUTPUT_DIR}/${MODEL_TYPE}_${PREPROC_METHOD}"
        mkdir -p "$CURRENT_OUTPUT_DIR"

        python explain_classification.py \
            --data_file "$DATA_FILE" \
            --train_result_dir "$MODEL_DIR" \
            --model_type "$MODEL_TYPE" \
            --preproc_method "$PREPROC_METHOD" \
            --max_samples 50 \
            --max_shap_samples 100 \
            --shap_nsamples 100 \
            --batch_size 1024 \
            --device "$DEVICE" \
            --output_dir "$CURRENT_OUTPUT_DIR"

        echo "完成: 模型=${MODEL_TYPE}, 预处理=${PREPROC_METHOD}"
        echo "-------------------------------------------------------------------------"
    done
done

echo "所有SHAP分析完成!"
