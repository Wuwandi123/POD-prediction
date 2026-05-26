# Postoperative Delirium (POD) Risk Prediction in Esophageal Cancer

[![R Version](https://img.shields.io/badge/R-%E2%89%A54.1.0-blue.svg)](https://cran.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview
This repository contains the complete, reproducible analytical pipeline, source code, and interactive web-based clinical calculator developed for predicting Postoperative Delirium (POD) following esophagectomy. To ensure full transparency and clinical utility while strictly protecting patient privacy, we provide a synthetic data generator alongside the preprocessing scripts, feature selection algorithms, model training/evaluation code, and the final trained model object (`.cbm`).

## Project Structure
The project is organized to allow researchers to reproduce the analysis step-by-step without needing access to sensitive patient records:

* **`data/`**: The designated folder for raw and preprocessed data. (You will generate the sample dataset here using the provided script).
* **`scripts/`**: R scripts containing the core analytical pipeline:
  * `01_data_preprocessing.R`: Missing value visualization, stratified train/test splitting, and MICE imputation.
  * `02_feature_selection.R`: Dual feature selection pipeline (Boruta algorithm & LASSO regression).
  * `03_model_training_evaluation.R`: Model training (8 algorithms), evaluation (ROC, DCA, Calibration), and SHAP value interpretation.
* **`models/`**: Stores the final optimized CatBoost model object (`catboost_model.cbm`) exported from the training script.
* **`app/`**: Contains the `app.R` file for the standalone Shiny web application, which loads the trained model to provide an interactive clinical risk calculator.
* **`output/`**: Generated plots (e.g., Venn diagrams, Radial plots, Heatmaps, SHAP waterfall plots) and performance evaluation tables are automatically saved here.

## Prerequisites & Installation
The analysis was performed using R. To run the scripts locally, ensure you have installed the following core packages:

```R
install.packages(c("dplyr", "ggplot2", "mice", "caret", "pROC", "PRROC", "glmnet", "randomForest", "xgboost", "lightgbm", "nnet", "class", "rmda", "rms", "shiny", "shinythemes", "VennDiagram", "ggridges", "ComplexHeatmap", "circlize"))
