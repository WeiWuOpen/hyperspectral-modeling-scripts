# Bone Relic Fungi HSI Deep Learning

This repository provides the public code release for the manuscript:

**Non-invasive detection and spatial visualization of deteriorative fungi on bone relics using hyperspectral imaging**

The code implements hyperspectral imaging (HSI) and deep learning workflows for non-invasive fungal biodeterioration assessment on bone relic surrogate materials. It supports two main tasks:

- **Fungal species classification**: discrimination of control, *Aspergillus*, *Penicillium*, and *Trichoderma* spectra using Transformer, CNN, and BiLSTM models.
- **Fungal colonization quantification**: regression modeling of *Aspergillus* colonization levels using Transformer-derived spectral features and downstream regressors.

The scripts are intended to accompany the paper and support reproducible model training, validation, prediction, and interpretability analysis. Private datasets, hyperspectral image cubes, trained weights, and generated result folders are not included.

## Repository Structure

```text
.
├── classification/              # Fungal species classification workflow
├── regression/                  # Aspergillus colonization regression workflow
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

## Models and Data

The pretrained model weights and tabular spectral datasets corresponding to the manuscript are provided as a GitHub Release asset:

- Release: [Models and data v1.0.0](https://github.com/WeiWuOpen/bone-relic-fungi-hsi-deeplearning/releases/tag/v1.0.0)
- Archive: [bone-relic-fungi-hsi-models-data-v1.tar.gz](https://github.com/WeiWuOpen/bone-relic-fungi-hsi-deeplearning/releases/download/v1.0.0/bone-relic-fungi-hsi-models-data-v1.tar.gz)

Download and extract the archive from the repository root:

```bash
curl -L -o bone-relic-fungi-hsi-models-data-v1.tar.gz \
  https://github.com/WeiWuOpen/bone-relic-fungi-hsi-deeplearning/releases/download/v1.0.0/bone-relic-fungi-hsi-models-data-v1.tar.gz

tar -xzf bone-relic-fungi-hsi-models-data-v1.tar.gz
```

After extraction, the expected structure is:

```text
bone-relic-fungi-hsi-models-data/
├── ARTIFACT_MANIFEST.json
├── README_PRETRAINED_MODELS_AND_DATA.md
├── data/
│   ├── fenlei-niugu.csv
│   └── dingliang-niugu-asp.csv
└── models/
    ├── classification/SNV/
    │   ├── fold_1/phase3_model.pth
    │   ├── ...
    │   ├── fold_5/phase3_model.pth
    │   ├── label_to_idx_mapping.pkl
    │   └── idx_to_label_mapping.pkl
    └── regression/SNV/
        ├── OuterFold_1/
        ├── ...
        └── OuterFold_5/
```

The release archive is not tracked in git because it contains large model and data files. Keep the extracted folder outside version control or under a path ignored by `.gitignore`.

## Study Overview

The manuscript evaluates visible-near-infrared HSI for rapid, non-contact detection of fungi associated with biodeterioration of ivory and bone relics. Three dominant fungi isolated from Sanxingdui ivory were cultured on bovine bone surrogate samples:

- *Aspergillus niger*
- *Penicillium chrysogenum*
- *Trichoderma lixii*

The modeling framework includes:

- Spectral preprocessing with SNV, MSC, and SG.
- Nested cross-validation for model selection and evaluation.
- Optuna-based hyperparameter optimization.
- Transformer-based spectral modeling.
- CNN and BiLSTM classification baselines.
- Regression with XGBoost, AdaBoost, Random Forest, SVR, and PLS.
- SHAP-based wavelength contribution analysis.
- Pixel-wise prediction scripts for spatial visualization.

## Input Data Format

### Classification

The classification workflow expects a CSV file exported from ROI-level hyperspectral spectra:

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

The regression workflow expects a CSV file containing spectra and measured *Aspergillus* colonization levels:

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

The classification workflow trains models to distinguish control, *Aspergillus*, *Penicillium*, and *Trichoderma* spectra. The manuscript used nested 5-fold outer and 3-fold inner cross-validation, with Optuna hyperparameter tuning and a three-phase curriculum learning strategy for the deep learning models.

Run nested cross-validation training:

```bash
cd classification
python train_main.py \
  --input_file ../bone-relic-fungi-hsi-models-data/data/fenlei-niugu.csv \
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
  --model_dir ../bone-relic-fungi-hsi-models-data/models/classification \
  --output_dir ../results/classification_predictions \
  --model_type transformer \
  --preproc_method SNV
```

Run cross-validation ensemble prediction:

```bash
python cv_ensemble_predict.py \
  --input_file ../data/new_classification_samples.csv \
  --model_dir ../bone-relic-fungi-hsi-models-data/models/classification \
  --output_csv ../results/classification_predictions/ensemble_predictions.csv \
  --model_type transformer \
  --preproc_method SNV
```

## Regression Workflow

The regression workflow estimates *Aspergillus* colonization levels from hyperspectral spectra. It supports Transformer-based feature extraction followed by downstream regression models, including XGBoost, AdaBoost, Random Forest, SVR, and PLS.

Run nested cross-validation training:

```bash
cd regression
python train_main.py \
  --file_path ../bone-relic-fungi-hsi-models-data/data/dingliang-niugu-asp.csv \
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
  --train_result_dir ../bone-relic-fungi-hsi-models-data/models/regression \
  --output_dir ../results/regression_predictions \
  --preproc_method SNV \
  --regressor xgboost \
  --feature_mode all_high_dim_features
```

Run SHAP-based interpretation:

```bash
python explain-regression.py \
  --data_file ../bone-relic-fungi-hsi-models-data/data/dingliang-niugu-asp.csv \
  --train_result_dir ../bone-relic-fungi-hsi-models-data/models/regression \
  --output_dir ../results/regression_shap \
  --regressor xgboost \
  --feature_mode all_high_dim_features
```

## Main Results Reported in the Manuscript

The following values are reported in the associated manuscript and are provided here to help users identify the intended workflow configuration:

- The SNV-Transformer classifier achieved an overall classification accuracy of **91.75%**.
- Class-level recognition rates were **88.89%** for control, **88.89%** for *Aspergillus*, **92.28%** for *Penicillium*, and **96.91%** for *Trichoderma*.
- External testing with untrained fungi showed unknown-class rejection rates of **97.83%** for *Mortierella* and **84.06%** for *Simplicillium*.
- Transformer-derived features integrated with XGBoost achieved *Aspergillus* regression performance of **R² = 0.8799** and **RMSE = 0.6586** under SNV preprocessing.
- SHAP analysis identified informative wavelengths for classification and regression, including bands around 585.95 nm, 512.77 nm, 517.00 nm, 433.41 nm, and 437.77 nm.

Exact results may vary depending on dataset split, preprocessing settings, software versions, and hardware environment.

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
- The repository does not include raw hyperspectral images, ROI tables, model weights, or manuscript files.
- Generated result folders are excluded from version control by `.gitignore`.

## Citation

If this repository supports your work, please cite the associated manuscript:

> Non-invasive detection and spatial visualization of deteriorative fungi on bone relics using hyperspectral imaging.

A formal citation with journal, DOI, and publication year can be added after publication.
