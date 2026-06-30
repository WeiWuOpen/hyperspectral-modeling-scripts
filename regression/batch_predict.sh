#!/bin/bash

if [ $# -lt 4 ]; then
    echo "用法: $0 <输入文件夹> <输出文件夹> <训练结果目录> <预处理方法> [其他参数]"
    echo "例如: $0 ./input_files ./predictions ./train_results SNV --feature_mode all_high_dim_features --regressor adaboost --gpu 0"
    exit 1
fi

INPUT_FOLDER="$1"
OUTPUT_FOLDER="$2"
TRAIN_RESULT_DIR="$3"
PREPROC_METHOD="$4"

mkdir -p "$OUTPUT_FOLDER"

shift 4
EXTRA_PARAMS="$@"

DEFAULT_PARAMS="--feature_mode all_high_dim_features --regressor adaboost --num_models 3 --batch_size 1024"

if [ -z "$EXTRA_PARAMS" ]; then
    EXTRA_PARAMS="$DEFAULT_PARAMS"
fi

if [[ ! "$EXTRA_PARAMS" =~ "--gpu" ]]; then
    if [ ! -z "$CUDA_VISIBLE_DEVICES" ]; then
        FIRST_GPU=$(echo $CUDA_VISIBLE_DEVICES | cut -d',' -f1)
        echo "未指定GPU，使用环境变量中的第一个GPU: $FIRST_GPU"
        EXTRA_PARAMS="$EXTRA_PARAMS --gpu $FIRST_GPU"
    else
        echo "未指定GPU，将使用默认GPU"
    fi
fi

echo "批量预测启动..."
echo "输入文件夹: $INPUT_FOLDER"
echo "输出文件夹: $OUTPUT_FOLDER"
echo "训练结果目录: $TRAIN_RESULT_DIR"
echo "预处理方法: $PREPROC_METHOD"
echo "额外参数: $EXTRA_PARAMS"
echo "--------------------------------"

TOTAL_FILES=$(find "$INPUT_FOLDER" -type f | wc -l)
echo "找到 $TOTAL_FILES 个文件进行处理"

COUNT=0

for INPUT_FILE in "$INPUT_FOLDER"/*; do
    if [ -f "$INPUT_FILE" ]; then
        COUNT=$((COUNT+1))
        FILENAME=$(basename "$INPUT_FILE")

        echo "[$COUNT/$TOTAL_FILES] 处理文件: $FILENAME"

        python predict_regression.py \
            --train_result_dir "$TRAIN_RESULT_DIR" \
            --preproc_method "$PREPROC_METHOD" \
            --input_file "$INPUT_FILE" \
            --output_dir "$OUTPUT_FOLDER" \
            $EXTRA_PARAMS

        if [ $? -eq 0 ]; then
            echo "成功完成 $FILENAME 的预测"
        else
            echo "错误: $FILENAME 预测失败"
        fi

        echo "--------------------------------"
    fi
done

echo "批量预测完成! 处理了 $COUNT 个文件。"
echo "预测结果保存在: $OUTPUT_FOLDER"
