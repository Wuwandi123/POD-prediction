# ==========================================
# 01: Data Preprocessing and MICE Imputation
# ==========================================
library(haven)
library(dplyr)
library(ggplot2)
library(mice)
library(caret)

# Ensure this script is run from the RStudio Project root directory
# 1. Load de-identified sample data
data <- read.csv("data/clinical_dummy_data_realistic.csv")

# ==========================================
# 2. Define variable types and convert formats
# ==========================================
# Categorical variables
cat_vars <- c(
  "Gender", "Smoking_status", "Drinking_status", "Hypertension",
  "Diabetes", "Cardiac_disease", "COPD", "Chronic_renal_insufficiency",
  "Stroke_or_TIA", "Obstructive_sleep_apnea", "Vision_hearing_impairment",
  "Preoperative_polypharmacy", "Dexmedetomidine", "Benzodiazepines",
  "Anticholinergics", "Propofol", "ASA_classification",
  "Neoadjuvant_treatment", "Clinical_tumor_stage", "Surgical_approach",
  "Tumor_location", "Blood_transfusion", "ICU_admission", "CRP"
)

# Ensure variables exist in the data and convert them to factors
cat_vars <- intersect(cat_vars, colnames(data))
data[cat_vars] <- lapply(data[cat_vars], factor)

# Continuous variables and their retained decimal places
cont_vars <- c(
  "Lymphocyte", "Neutrophil", "Monocytes", "BMI",
  "Anesthesia_duration", "BUN", "Scr", "Blood_potassium",
  "Blood_calcium", "WBC", "Platelet", "PLR", "NLR",
  "MLR", "PNI", "Serum_sodium"
)
cont_vars <- intersect(cont_vars, colnames(data))

cont_decimal <- c(
  "Lymphocyte" = 1, "Neutrophil" = 1, "Monocytes" = 2, "BMI" = 1,
  "Anesthesia_duration" = 1, "BUN" = 1, "Scr" = 1, "Blood_potassium" = 1,
  "Blood_calcium" = 1, "WBC" = 1, "Platelet" = 0, "PLR" = 2,
  "NLR" = 2, "MLR" = 2, "PNI" = 1, "Serum_sodium" = 0
)
cont_decimal <- cont_decimal[names(cont_decimal) %in% colnames(data)]

# ==========================================
# 3. Missing value visualization
# ==========================================
missing_stats <- data.frame(
  Variable = names(data),
  Missing_Count = colSums(is.na(data))
) %>%
  mutate(Missing_Percentage = (Missing_Count / nrow(data)) * 100) %>%
  filter(Missing_Percentage > 0) %>%
  arrange(desc(Missing_Percentage))

p <- ggplot(missing_stats, aes(x = Missing_Percentage, y = reorder(Variable, Missing_Percentage))) +
  geom_col(fill = "#009E73", width = 0.75) +
  geom_text(aes(label = sprintf("%.1f%%", Missing_Percentage)), hjust = -0.15, size = 3.5, color = "black") +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(title = "Missingness profile before imputation", x = "Missing values (%)", y = NULL) +
  theme_classic(base_size = 14)

print(p)
# Save the plot to the output directory
ggsave("output/Missing_Plot.png", plot = p, width = 8, height = 10, dpi = 300)

# ==========================================
# 4. Stratified split of training and testing sets to prevent Data Leakage
# ==========================================
target_var <- "Result" # Target variable
# Exclude target variable and potential ID columns from imputation
exclude_cols <- which(colnames(data) %in% c("Patient_ID", target_var)) 
feature_vars <- colnames(data)[-exclude_cols]

set.seed(345)
train_index <- createDataPartition(y = data[[target_var]], p = 0.7, list = FALSE)

train_data <- data[train_index, ]
test_data  <- data[-train_index, ]

# Separate features and labels
train_x <- train_data[, feature_vars]
test_x  <- test_data[, feature_vars]

train_y <- train_data[, exclude_cols, drop = FALSE]
test_y  <- test_data[, exclude_cols, drop = FALSE]

# Ensure categorical variable levels in the test set perfectly match the training set
for (v in intersect(cat_vars, feature_vars)) {
  train_x[[v]] <- factor(train_x[[v]])
  test_x[[v]]  <- factor(test_x[[v]], levels = levels(train_x[[v]]))
}

# ==========================================
# 5. MICE method configuration
# ==========================================
ini_train <- mice(train_x, maxit = 0, printFlag = FALSE)
meth_train <- ini_train$method

for (v in names(train_x)) {
  if (v %in% cont_vars) {
    meth_train[v] <- "pmm"
  } else if (v %in% cat_vars) {
    n_levels <- length(levels(train_x[[v]]))
    if (n_levels == 2) {
      meth_train[v] <- "logreg"
    } else if (is.ordered(train_x[[v]])) {
      meth_train[v] <- "polr"
    } else {
      meth_train[v] <- "polyreg"
    }
  } else {
    meth_train[v] <- ""
  }
}

# ==========================================
# 6. Execute MICE imputation (Impute separately)
# ==========================================
# Training set imputation
set.seed(12)
train_mice <- mice(train_x, m = 5, maxit = 10, method = meth_train, seed = 12, printFlag = TRUE)

# Test set independent imputation
meth_test <- meth_train[names(test_x)]
set.seed(12)
test_mice <- mice(test_x, m = 5, maxit = 10, method = meth_test, seed = 12, printFlag = TRUE)

# ==========================================
# 7. Extract the 1st set of imputed data and merge
# ==========================================
train_imp_x_1 <- complete(train_mice, action = 1)
test_imp_x_1  <- complete(test_mice, action = 1)

train_imputed_1 <- cbind(train_y, train_imp_x_1)
test_imputed_1  <- cbind(test_y, test_imp_x_1)

train_imputed_1$Cohort <- "Training"
test_imputed_1$Cohort  <- "Internal_test"

# Merge into the main analysis dataset
data_imputed_rounded <- rbind(train_imputed_1, test_imputed_1)

# Round to specified decimal places
for (col in names(cont_decimal)) {
  if (col %in% colnames(data_imputed_rounded)) {
    data_imputed_rounded[[col]] <- round(data_imputed_rounded[[col]], cont_decimal[col])
  }
}

# ==========================================
# 8. Save the processed data
# ==========================================
# Save as training and validation sets for downstream use
write.csv(train_imputed_1, "data/train.csv", row.names = FALSE)
write.csv(test_imputed_1, "data/vadi.csv", row.names = FALSE)

# Save the complete main analysis dataset
write.csv(data_imputed_rounded, "data/data_imputed_MICE_main.csv", row.names = FALSE)

cat("\nData preprocessing and imputation completed. Files saved to data/ directory.\n")