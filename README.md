# Hyperspectral Modeling Scripts

This repository provides the public code release for hyperspectral data modeling experiments associated with a research manuscript. It includes two reproducible workflows:

- `classification/`: classification modeling with nested cross-validation, model training, fold-level evaluation, ensemble prediction, and SHAP-based interpretation.
- `regression/`: quantitative regression modeling with spectral preprocessing, optional data augmentation, Transformer-based feature engineering, multiple downstream regressors, nested cross-validation, prediction, and model interpretation.

Private datasets, trained weights, and generated result folders are not included.

## Repository Structure

```text
.
├── classification/              # Classification training, prediction, evaluation, and explanation scripts
├── regression/                  # Regression training, prediction, evaluation, and explanation scripts
├── requirements.txt             # Python package dependencies
├── PUBLIC_RELEASE_MANIFEST.json # File selection and cleaning summary
├── .gitignore                   # Large/generated file exclusions
└── README.md
```

## Installation

Create a clean Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The scripts use PyTorch and common scientific Python packages. GPU execution is supported when CUDA-enabled PyTorch is installed.

## Input Data Format

### Classification

The classification workflow expects a CSV file where:

- The first column contains sample IDs.
- The class label is parsed from the sample ID before the first `-`.
- If available, the time/day label is parsed from the second `-`-separated field, such as `d1`, `d2`, or `h24`.
- Remaining columns are spectral variables. Numeric column names are treated as wavelengths.

Example layout:

```text
sample_id,400,401,402,...
CK-d1-001,0.12,0.15,0.18,...
T1-d2-001,0.22,0.20,0.19,...
```

### Regression

The regression workflow expects a CSV file where:

- The first column contains sample IDs.
- The second column contains the numeric target value.
- Remaining spectral columns are wavelengths or spectral variables.

Example layout:

```text
sample_id,target,400,401,402,...
S01,3.42,0.12,0.15,0.18,...
S02,5.18,0.22,0.20,0.19,...
```

## Classification Workflow

Run nested cross-validation training:

```bash
cd classification
python train_main.py \
  --input_file ../data/classification_data.csv \
  --output_dir ../results/classification \
  --model transformer bilstm cnn \
  --preproc_method SNV MSC SG \
  --outer_folds 5 \
  --inner_folds 3 \
  --optim_trials 10 \
  --epochs 200
```

Run prediction with trained models:

```bash
python predict_classification.py \
  --input_file ../data/new_classification_samples.csv \
  --model_dir ../results/classification \
  --output_dir ../results/classification_predictions \
  --model_type all \
  --preproc_method SNV
```

Run cross-validation ensemble prediction:

```bash
python cv_ensemble_predict.py \
  --input_file ../data/new_classification_samples.csv \
  --model_dir ../results/classification \
  --output_csv ../results/classification_predictions/ensemble_predictions.csv \
  --model_type transformer \
  --preproc_method SNV
```

## Regression Workflow

Run nested cross-validation training:

```bash
cd regression
python train_main.py \
  --file_path ../data/regression_data.csv \
  --outputfolder ../results/regression \
  --preprocessing_methods SNV,MSC,SG \
  --feature_engineering transformer \
  --regressor adaboost,xgboost,randomforest,svr \
  --outer_folds 5 \
  --inner_folds 3 \
  --feature_n_trials 48 \
  --regressor_n_trials 100 \
  --epochs 100
```

Run prediction:

```bash
python predict_regression.py \
  --input_file ../data/new_regression_samples.csv \
  --train_result_dir ../results/regression \
  --output_dir ../results/regression_predictions \
  --preproc_method SNV \
  --regressor adaboost \
  --feature_mode all_high_dim_features
```

Run SHAP-based interpretation:

```bash
python explain-regression.py \
  --data_file ../data/regression_data.csv \
  --train_result_dir ../results/regression \
  --output_dir ../results/regression_shap \
  --regressor adaboost \
  --feature_mode all_high_dim_features
```

## Outputs

Depending on the workflow and configuration, generated outputs may include:

- Fold-level train/test metrics
- Confusion matrices and classification reports
- ROC and precision-recall curves
- Regression scatter plots and metric summaries
- Saved model weights or serialized regressors
- Prediction tables
- SHAP explanation figures and feature-importance summaries

Generated outputs are ignored by `.gitignore` and should not be committed unless intentionally released.

## Reproducibility Notes

- Random seeds can be controlled through the training command-line arguments where supported.
- Nested cross-validation is used for model selection and held-out performance estimation.
- Hyperparameter optimization is implemented with Optuna.
- Default data paths are placeholders; pass explicit paths for your own data.

## Citation

If this repository supports a published manuscript, please cite the associated paper. A formal citation entry can be added after publication.
