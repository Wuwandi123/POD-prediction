# Postoperative Delirium (POD) Risk Prediction in Esophageal Cancer

[![R Version](https://img.shields.io/badge/R-%E2%89%A54.1.0-blue.svg)](https://cran.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Overview

This repository contains the complete, reproducible analytical pipeline, source code, and interactive web-based clinical calculator developed for predicting Postoperative Delirium (POD) following esophagectomy. To ensure full transparency and clinical utility while strictly protecting patient privacy, we provide a realistic synthetic dataset (clinical_dummy_data_realistic.csv) alongside the preprocessing scripts, feature selection algorithms, model training/evaluation code, and the final trained model object (.cbm).

Project Structure

The project is organized to allow researchers to reproduce the analysis step-by-step without needing access to sensitive patient records:

data/: The designated folder for raw and preprocessed data.

clinical_dummy_data_realistic.csv: A high-fidelity, anonymized synthetic dataset generated from real clinical distributions. It captures realistic clinical correlations and feature spaces to allow full pipeline replication.

scripts/: R scripts containing the core analytical pipeline:

01_data_preprocessing.R: Missing value visualization, stratified train/test splitting, and MICE imputation.

02_feature_selection.R: Dual feature selection pipeline (Boruta algorithm & LASSO regression).

03_model_training_evaluation.R: Model training (8 algorithms), evaluation (ROC, DCA, Calibration), and SHAP value interpretation.

models/: Stores the final optimized CatBoost model object (catboost_model.cbm) exported from the training script.

app/: Contains the app.R file for the standalone Shiny web application, which loads the trained model to provide an interactive clinical risk calculator.

output/: Generated plots (e.g., Venn diagrams, Radial plots, Heatmaps, SHAP waterfall plots) and performance evaluation tables are automatically saved here.

Prerequisites & Installation

The analysis was performed using R. To run the scripts locally, ensure you have installed the following core packages:

# Install required CRAN packages
required_packages <- c(
  "tidyverse",   # Data manipulation and visualization (ggplot2, dplyr, etc.)
  "mice",        # Multiple Imputation by Chained Equations
  "VIM",         # Visualization and Imputation of Missing Values
  "Boruta",      # Feature selection based on Random Forest
  "glmnet",      # LASSO and Elastic-Net Regularized Generalized Linear Models
  "pROC",        # ROC curve Analysis
  "caret",       # Machine learning toolkit for data splitting & tuning
  "shiny"        # Interactive web applications
)

new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) install.packages(new_packages)

# For CatBoost model deployment (if loading the .cbm object directly)
if(!requireNamespace("devtools", quietly = TRUE)) install.packages("devtools")
devtools::install_github('catboost/catboost', subdir = 'catboost/R-package')
Quick Start

Clone this repository to your local machine.

Ensure clinical_dummy_data_realistic.csv is placed inside the data/ folder.

Open the project in RStudio and execute the pipeline sequentially from scripts/01_data_preprocessing.R.

To launch the clinical calculator locally, run shiny::runApp('app/').
