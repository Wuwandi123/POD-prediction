# ==============================================================================
# 03: Model Training, Evaluation, and Plotting
# ==============================================================================
# 0. Auto-create necessary directory structure (Prevent path errors)
# ==============================================================================
if (!dir.exists("models")) {
  dir.create("models")
  cat("✅ 'models' folder created successfully\n")
}

if (!dir.exists("output")) {
  dir.create("output")
  cat("✅ 'output' folder created successfully\n")
}
# ==============================================================================

# Load essential base packages
library(caret)
library(pROC)
library(PRROC)
library(doParallel)
library(glmnet)
library(randomForest)
library(xgboost)
library(lightgbm)
library(nnet)
library(class)
library(ComplexHeatmap)
library(circlize)
library(grid)
library(rmda)
library(rms)
library(ggplot2)
library(dplyr)
library(tidyr)
library(scales)
library(catboost)
library(shapviz)

cat("==================================== 1. Data Preparation ====================================\n")
# Read data (using relative paths)
train_set <- read.csv("data/train.csv", header = TRUE, encoding = "UTF-8")
test_set <- read.csv("data/vadi.csv", header = TRUE, encoding = "UTF-8")

# Factor conversion
train_set$Result <- factor(ifelse(train_set$Result == 1, "Yes", "No"), levels = c("No", "Yes"))
test_set$Result <- factor(ifelse(test_set$Result == 1, "Yes", "No"), levels = c("No", "Yes"))

# Selected core features
features <- c("Preoperative_polypharmacy", "ASA_classification", "Surgical_approach", 
              "Blood_transfusion", "CRP", "Age", "MLR", "PNI")

# Extract final modeling data
var <- c("Result", features)
train_base <- train_set[, var]
test_base <- test_set[, var]
train_base <- na.omit(train_base)
test_base <- na.omit(test_base)

cat("Training set dimensions:", nrow(train_base), "rows ×", ncol(train_base), "columns | Test set dimensions:", nrow(test_base), "rows ×", ncol(test_base), "columns\n")

threshold <- 0.5
model_results <- list() # Global list to store evaluation results

# ==============================================================================
# 2. Ultimate Upgraded Evaluation Function (with Bootstrapping 95% CI)
# ==============================================================================
evaluate_model <- function(pred, actual, prob, model_name = "Model") {
  cm <- confusionMatrix(pred, actual, positive = "Yes")
  actual_numeric <- ifelse(actual == "Yes", 1, 0)
  prob_clamped <- pmax(pmin(prob, 0.999), 0.001)
  
  # Native basic metrics calculation (single run)
  roc_obj <- pROC::roc(response = factor(actual_numeric, levels = c(0, 1)), predictor = prob_clamped, quiet = TRUE, levels = c(0, 1), direction = "<")
  auc_val <- as.numeric(pROC::auc(roc_obj))
  auc_ci <- pROC::ci(roc_obj)
  
  accuracy <- cm$overall["Accuracy"] * 100
  recall <- ifelse(is.na(cm$byClass["Sensitivity"]), 0, cm$byClass["Sensitivity"])
  precision <- ifelse(is.na(cm$byClass["Precision"]), 0, cm$byClass["Precision"])
  f1 <- ifelse(is.na(cm$byClass["F1"]), 0, cm$byClass["F1"])
  specificity <- ifelse(is.na(cm$byClass["Specificity"]), 0, cm$byClass["Specificity"])
  npv <- ifelse(is.na(cm$byClass["Neg Pred Value"]), 0, cm$byClass["Neg Pred Value"])
  youden <- recall + specificity - 1
  log_loss <- -mean(ifelse(actual_numeric == 1, log(prob_clamped), log(1 - prob_clamped)))
  brier_score <- mean((prob_clamped - actual_numeric)^2)
  
  # Calibration metrics (core single calculation)
  Calibration_Slope <- NA; Intercept_in_large <- NA
  if (length(prob_clamped) >= 50 && length(unique(prob_clamped)) > 1) {
    tryCatch({
      n_bins <- max(min(10, floor(length(prob_clamped) / 10)), 3)
      bin_breaks <- unique(quantile(prob_clamped, probs = seq(0, 1, length.out = n_bins + 1), na.rm = TRUE))
      if (length(bin_breaks) >= 3) {
        prob_bin <- cut(prob_clamped, breaks = bin_breaks, labels = FALSE, include.lowest = TRUE)
        calib_df <- data.frame(bin = prob_bin, prob = prob_clamped, actual = actual_numeric)
        calib_agg <- aggregate(list(mean_prob = calib_df$prob, mean_actual = calib_df$actual, bin_count = calib_df$prob),
                               by = list(bin = calib_df$bin), FUN = function(x) c(mean = mean(x, na.rm = TRUE), count = length(x[!is.na(x)])))
        calib_agg <- data.frame(bin = calib_agg$bin, mean_prob = calib_agg$mean_prob[, "mean"], mean_actual = calib_agg$mean_actual[, "mean"], bin_count = calib_agg$bin_count[, "count"])
        calib_agg <- calib_agg[calib_agg$bin_count >= 5, ]
        if (nrow(calib_agg) >= 3 && var(calib_agg$mean_prob) > 1e-6) {
          calib_model <- lm(mean_actual ~ mean_prob, data = calib_agg)
          Calibration_Slope <- coef(calib_model)[["mean_prob"]]
          Intercept_in_large <- coef(calib_model)[["(Intercept)"]]
        }
      }
    }, error = function(e) {})
  }
  
  # -------------------------- Bootstrapping 1000 times --------------------------
  set.seed(123)
  n_boot <- 1000
  boot_acc <- numeric(n_boot); boot_recall <- numeric(n_boot); boot_prec <- numeric(n_boot)
  boot_spec <- numeric(n_boot); boot_f1 <- numeric(n_boot); boot_brier <- numeric(n_boot)
  boot_logloss <- numeric(n_boot); boot_calib_slope <- rep(NA, n_boot); boot_calib_int <- rep(NA, n_boot)
  
  for(b in 1:n_boot) {
    idx <- sample(1:length(actual), replace = TRUE)
    b_actual <- actual[idx]; b_pred <- pred[idx]; b_prob <- prob_clamped[idx]
    
    TP <- sum(b_actual == "Yes" & b_pred == "Yes")
    TN <- sum(b_actual == "No" & b_pred == "No")
    FP <- sum(b_actual == "No" & b_pred == "Yes")
    FN <- sum(b_actual == "Yes" & b_pred == "No")
    
    boot_acc[b] <- (TP + TN) / length(b_actual) * 100
    boot_recall[b] <- ifelse((TP + FN) == 0, 0, TP / (TP + FN))
    boot_prec[b] <- ifelse((TP + FP) == 0, 0, TP / (TP + FP))
    boot_spec[b] <- ifelse((TN + FP) == 0, 0, TN / (TN + FP))
    boot_f1[b] <- ifelse((boot_recall[b] + boot_prec[b]) == 0, 0, 2 * (boot_recall[b] * boot_prec[b]) / (boot_recall[b] + boot_prec[b]))
    
    b_actual_num <- ifelse(b_actual == "Yes", 1, 0)
    boot_brier[b] <- mean((b_prob - b_actual_num)^2)
    boot_logloss[b] <- -mean(ifelse(b_actual_num == 1, log(b_prob), log(1 - b_prob)))
    
    if (length(b_prob) >= 50 && length(unique(b_prob)) > 1) {
      tryCatch({
        n_b <- max(min(10, floor(length(b_prob) / 10)), 3)
        b_breaks <- unique(quantile(b_prob, probs = seq(0, 1, length.out = n_b + 1), na.rm = TRUE))
        if (length(b_breaks) >= 3) {
          p_bin <- cut(b_prob, breaks = b_breaks, labels = FALSE, include.lowest = TRUE)
          c_df <- data.frame(bin = p_bin, prob = b_prob, actual = b_actual_num)
          c_agg <- aggregate(list(mean_prob = c_df$prob, mean_actual = c_df$actual, bin_count = c_df$prob),
                             by = list(bin = c_df$bin), FUN = function(x) c(mean = mean(x, na.rm = TRUE), count = length(x[!is.na(x)])))
          c_agg <- data.frame(bin = c_agg$bin, mean_prob = c_agg$mean_prob[, "mean"], mean_actual = c_agg$mean_actual[, "mean"], bin_count = c_agg$bin_count[, "count"])
          c_agg <- c_agg[c_agg$bin_count >= 5, ]
          if (nrow(c_agg) >= 3 && var(c_agg$mean_prob) > 1e-6) {
            c_model <- lm(mean_actual ~ mean_prob, data = c_agg)
            boot_calib_slope[b] <- coef(c_model)[["mean_prob"]]
            boot_calib_int[b] <- coef(c_model)[["(Intercept)"]]
          }
        }
      }, error = function(e) {})
    }
  }
  
  fmt_ci <- function(val, boot_vec, is_pct = FALSE, digits = 3) {
    if (is.na(val)) return("NA")
    ci <- quantile(boot_vec, c(0.025, 0.975), na.rm=TRUE)
    if (is_pct) return(paste0(round(val, 2), " (", round(ci[1], 2), "~", round(ci[2], 2), ")"))
    return(paste0(round(val, digits), " (", round(ci[1], digits), "~", round(ci[2], digits), ")"))
  }
  
  Balanced_Accuracy <- (recall + specificity) / 2 * 100
  
  return(list(
    Model = model_name, 
    Accuracy = accuracy, AUC_numeric = auc_val, Recall = recall, Precision = precision, 
    F1 = f1, Specificity = specificity, Log_Loss = log_loss, Brier_Score = brier_score, 
    Calibration_Slope = Calibration_Slope, Intercept_in_large = Intercept_in_large,
    Balanced_Accuracy = Balanced_Accuracy, NPV = npv, Youden_Index = youden,
    AUC_CI = paste0(round(auc_val, 3), " (", round(auc_ci[1], 3), "~", round(auc_ci[3], 3), ")"),
    Accuracy_CI_str = fmt_ci(accuracy, boot_acc, TRUE), Recall_CI_str = fmt_ci(recall, boot_recall, FALSE, 3), 
    Precision_CI_str = fmt_ci(precision, boot_prec, FALSE, 3), Specificity_CI_str = fmt_ci(specificity, boot_spec, FALSE, 3), 
    F1_CI_str = fmt_ci(f1, boot_f1, FALSE, 3), Brier_CI_str = fmt_ci(brier_score, boot_brier, FALSE, 3),
    Log_Loss_CI_str = fmt_ci(log_loss, boot_logloss, FALSE, 4), Calib_Slope_CI_str = fmt_ci(Calibration_Slope, boot_calib_slope, FALSE, 4), 
    Intercept_CI_str = fmt_ci(Intercept_in_large, boot_calib_int, FALSE, 4)
  ))
}

# ==============================================================================
# 3. Train 8 Major Models
# ==============================================================================

# --- 1. LR (Logistic Regression) ---
set.seed(12)
preproc_lr <- preProcess(train_base[, features], method = c("center", "scale", "YeoJohnson"))
train_lr <- as.matrix(predict(preproc_lr, train_base[, features]))
test_lr <- as.matrix(predict(preproc_lr, test_base[, features]))

lr_model <- glmnet(x = train_lr, y = ifelse(train_base$Result == "Yes", 1, 0), 
                   family = "binomial", alpha = 1.0, lambda = 0.05, maxit = 2000)

prob_train_lr <- as.numeric(predict(lr_model, newx = train_lr, type = "response", s = 0.05))
prob_test_lr <- as.numeric(predict(lr_model, newx = test_lr, type = "response", s = 0.05))
pred_train_lr <- factor(ifelse(prob_train_lr >= threshold, "Yes", "No"), levels = c("No", "Yes"))
pred_test_lr <- factor(ifelse(prob_test_lr >= threshold, "Yes", "No"), levels = c("No", "Yes"))

model_results[["LR_Train"]] <- evaluate_model(pred_train_lr, train_base$Result, prob_train_lr, "LR - Train")
model_results[["LR_Test"]] <- evaluate_model(pred_test_lr, test_base$Result, prob_test_lr, "LR - Test")

# --- 2. RF (Random Forest) ---
set.seed(12)
rf_model <- randomForest(Result ~ ., data = train_base, mtry = 2, ntree = 300, 
                         nodesize = 35, maxnodes = 30, sampsize = 250, replace = TRUE, 
                         strata = train_base$Result, importance = TRUE, proximity = TRUE)

prob_train_rf <- predict(rf_model, newdata = train_base, type = "prob")[,"Yes"]
prob_test_rf <- predict(rf_model, newdata = test_base, type = "prob")[,"Yes"]
pred_train_rf <- factor(ifelse(prob_train_rf >= threshold, "Yes", "No"), levels = c("No", "Yes"))
pred_test_rf <- factor(ifelse(prob_test_rf >= threshold, "Yes", "No"), levels = c("No", "Yes"))

model_results[["RF_Train"]] <- evaluate_model(pred_train_rf, train_base$Result, prob_train_rf, "RF - Train")
model_results[["RF_Test"]] <- evaluate_model(pred_test_rf, test_base$Result, prob_test_rf, "RF - Test")

# --- 3. XGBoost ---
set.seed(12)
dtrain_xgb <- xgb.DMatrix(data = as.matrix(train_base[, features]), 
                          label = ifelse(train_base$Result == "Yes", 1, 0), weight = ifelse(train_base$Result == "Yes", 1.1, 1))
dtest_xgb <- xgb.DMatrix(data = as.matrix(test_base[, features]), label = ifelse(test_base$Result == "Yes", 1, 0))

xgb_model <- xgb.train(data = dtrain_xgb, objective = "binary:logistic", max_depth = 2, 
                       eta = 0.01, subsample = 0.45, colsample_bytree = 0.45, 
                       reg_alpha = 0.5, reg_lambda = 4.5, gamma = 0.6, nrounds = 300, verbose = 0)

prob_train_xgb <- predict(xgb_model, dtrain_xgb)
prob_test_xgb <- predict(xgb_model, dtest_xgb)
pred_train_xgb <- factor(ifelse(prob_train_xgb >= threshold, "Yes", "No"), levels = c("No", "Yes"))
pred_test_xgb <- factor(ifelse(prob_test_xgb >= threshold, "Yes", "No"), levels = c("No", "Yes"))

model_results[["XGB_Train"]] <- evaluate_model(pred_train_xgb, train_base$Result, prob_train_xgb, "XGBoost - Train")
model_results[["XGB_Test"]] <- evaluate_model(pred_test_xgb, test_base$Result, prob_test_xgb, "XGBoost - Test")

# --- 4. LightGBM ---
set.seed(12)
dtrain_lgb <- lgb.Dataset(data = as.matrix(train_base[, features]), label = ifelse(train_base$Result == "Yes", 1, 0))
lgb_model <- lgb.train(params = list(objective = "binary", metric = "auc", num_leaves = 12, 
                                     learning_rate = 0.02, reg_lambda = 4.5, subsample = 0.7, 
                                     colsample_bytree = 0.8, min_data_in_leaf = 45, min_sum_hessian_in_leaf = 40, 
                                     reg_alpha = 0.4, verbose = -1), 
                       data = dtrain_lgb, nrounds = 600)

prob_train_lgb <- predict(lgb_model, as.matrix(train_base[, features]))
prob_test_lgb <- predict(lgb_model, as.matrix(test_base[, features]))
pred_train_lgb <- factor(ifelse(prob_train_lgb >= threshold, "Yes", "No"), levels = c("No", "Yes"))
pred_test_lgb <- factor(ifelse(prob_test_lgb >= threshold, "Yes", "No"), levels = c("No", "Yes"))

model_results[["LGBM_Train"]] <- evaluate_model(pred_train_lgb, train_base$Result, prob_train_lgb, "LightGBM - Train")
model_results[["LGBM_Test"]] <- evaluate_model(pred_test_lgb, test_base$Result, prob_test_lgb, "LightGBM - Test")

# --- 5. CatBoost (Save after training for Shiny App usage) ---
set.seed(12)
train_pool <- catboost.load_pool(data = as.matrix(train_base[, features]), label = ifelse(train_base$Result == "Yes", 1, 0))
test_pool <- catboost.load_pool(data = as.matrix(test_base[, features]), label = ifelse(test_set$Result == "Yes", 1, 0))

cat_model <- catboost.train(learn_pool = train_pool, 
                            params = list(loss_function = "Logloss", eval_metric = "AUC", depth = 2, 
                                          iterations = 300, learning_rate = 0.04, class_weights = c(1.2, 1.0), 
                                          reg_lambda = 1.0, verbose = 0))

# Calculate and obtain the optimal threshold
prob_train_cat <- catboost.predict(cat_model, train_pool, prediction_type = "Probability")
prob_test_cat <- catboost.predict(cat_model, test_pool, prediction_type = "Probability")
roc_obj_cat <- roc(train_base$Result, prob_train_cat)
best_result <- coords(roc_obj_cat, x = "best", ret = "threshold", best.method = "youden")
cat_threshold <- as.numeric(best_result[1])

pred_train_cat <- factor(ifelse(prob_train_cat >= cat_threshold, "Yes", "No"), levels = c("No", "Yes"))
pred_test_cat <- factor(ifelse(prob_test_cat >= cat_threshold, "Yes", "No"), levels = c("No", "Yes"))

model_results[["CAT_Train"]] <- evaluate_model(pred_train_cat, train_base$Result, prob_train_cat, "CatBoost - Train")
model_results[["CAT_Test"]] <- evaluate_model(pred_test_cat, test_base$Result, prob_test_cat, "CatBoost - Test")

# Core Step: Save CatBoost model to the 'models' folder for Shiny retrieval
catboost.save_model(cat_model, "models/catboost_model.cbm")
cat("\nCatBoost model saved successfully to models/catboost_model.cbm\n")

# --- 6. SVM ---
set.seed(12)
svm_grid <- expand.grid(C = 1, sigma = 0.1)
ctrl <- trainControl(method = "none", classProbs = TRUE) 
svm_model <- train(x = train_base[, features], y = train_base$Result, method = "svmRadial", 
                   trControl = ctrl, tuneGrid = svm_grid, preProcess = c("center", "scale"))

prob_train_svm <- predict(svm_model, newdata = train_base[, features], type = "prob")[, "Yes"]
prob_test_svm <- predict(svm_model, newdata = test_base[, features], type = "prob")[, "Yes"]
pred_train_svm <- predict(svm_model, newdata = train_base[, features])
pred_test_svm <- predict(svm_model, newdata = test_base[, features])

model_results[["SVM_Train"]] <- evaluate_model(pred_train_svm, train_base$Result, prob_train_svm, "SVM - Train")
model_results[["SVM_Test"]] <- evaluate_model(pred_test_svm, test_base$Result, prob_test_svm, "SVM - Test")

# --- 7. MLP ---
set.seed(12)
preproc_mlp <- preProcess(train_base[, features], method = c("center", "scale"))
train_mlp <- data.frame(predict(preproc_mlp, train_base[, features]), Result = train_base$Result)
test_mlp <- data.frame(predict(preproc_mlp, test_base[, features]), Result = test_base$Result)

mlp_model <- nnet(Result ~ ., data = train_mlp, size = 9, decay = 0.3, maxit = 500, trace = FALSE, MaxNWts = 10000)

prob_train_mlp <- pmax(pmin(as.vector(predict(mlp_model, newdata = train_mlp, type = "raw")), 1), 0)
prob_test_mlp <- pmax(pmin(as.vector(predict(mlp_model, newdata = test_mlp, type = "raw")), 1), 0)
pred_train_mlp <- factor(ifelse(prob_train_mlp >= threshold, "Yes", "No"), levels = c("No", "Yes"))
pred_test_mlp <- factor(ifelse(prob_test_mlp >= threshold, "Yes", "No"), levels = c("No", "Yes"))

model_results[["MLP_Train"]] <- evaluate_model(pred_train_mlp, train_base$Result, prob_train_mlp, "MLP - Train")
model_results[["MLP_Test"]] <- evaluate_model(pred_test_mlp, test_base$Result, prob_test_mlp, "MLP - Test")

# --- 8. KNN ---
set.seed(12)
preproc_knn <- preProcess(train_base[, features], method = c("center", "scale", "pca"), pcaComp = 0.95)
train_knn_mat <- as.matrix(predict(preproc_knn, train_base[, features]))
test_knn_mat <- as.matrix(predict(preproc_knn, test_base[, features]))
train_label_knn <- as.factor(train_base$Result)
test_label_knn <- as.factor(test_base$Result)

knn_train_res <- class::knn(train_knn_mat, train_knn_mat, train_label_knn, k = 15, prob = TRUE)
prob_train_knn <- attr(knn_train_res, "prob")
prob_train_knn <- ifelse(knn_train_res == "Yes", prob_train_knn, 1 - prob_train_knn)
pred_train_knn <- factor(ifelse(prob_train_knn >= threshold, "Yes", "No"), levels = c("No", "Yes"))

knn_test_res <- class::knn(train_knn_mat, test_knn_mat, train_label_knn, k = 15, prob = TRUE)
prob_test_knn <- attr(knn_test_res, "prob")
prob_test_knn <- ifelse(knn_test_res == "Yes", prob_test_knn, 1 - prob_test_knn)
pred_test_knn <- factor(ifelse(prob_test_knn >= threshold, "Yes", "No"), levels = c("No", "Yes"))

model_results[["KNN_Train"]] <- evaluate_model(pred_train_knn, train_label_knn, prob_train_knn, "KNN - Train")
model_results[["KNN_Test"]] <- evaluate_model(pred_test_knn, test_label_knn, prob_test_knn, "KNN - Test")


# ==============================================================================
# 4. Save the final table of all metrics (with 95% CI)
# ==============================================================================
results_summary <- do.call(rbind, lapply(model_results, function(x) {
  data.frame(
    Model = x$Model, AUC = x$AUC_CI, Accuracy = x$Accuracy_CI_str, 
    F1_Score = x$F1_CI_str, Recall = x$Recall_CI_str, Specificity = x$Specificity_CI_str,
    Precision = x$Precision_CI_str, Brier_Score = x$Brier_CI_str, Log_Loss = x$Log_Loss_CI_str,
    Calibration_Slope = x$Calib_Slope_CI_str, Intercept_in_large = x$Intercept_CI_str,
    Balanced_accuracy_percent = ifelse(is.na(x$Balanced_Accuracy), "NA", round(x$Balanced_Accuracy, 4)),
    stringsAsFactors = FALSE
  )
}))
write.csv(results_summary, "output/Model_Performance_Summary_with_95CI.csv", row.names = FALSE, fileEncoding = "UTF-8")


# ==============================================================================
# 5. Plot Full-English Metrics Heatmap
# ==============================================================================
results_df <- data.frame()
for (model_name in names(model_results)) {
  current_res <- model_results[[model_name]]
  res_row <- data.frame(
    Model = current_res$Model, AUC = current_res$AUC_numeric, Accuracy = current_res$Accuracy,
    Log_Loss = current_res$Log_Loss, Recall = current_res$Recall, Specificity = current_res$Specificity,
    Precision = current_res$Precision, F1 = current_res$F1, Brier_Score = current_res$Brier_Score,
    Calibration_Slope = ifelse(is.na(current_res$Calibration_Slope), NA, current_res$Calibration_Slope),
    Intercept_in_large = ifelse(is.na(current_res$Intercept_in_large), NA, current_res$Intercept_in_large),
    stringsAsFactors = FALSE
  )
  results_df <- rbind(results_df, res_row)
  rownames(results_df)[nrow(results_df)] <- model_name
}

train_rows <- grep("_Train$", rownames(results_df), value = TRUE)
test_rows <- grep("_Test$", rownames(results_df), value = TRUE)
train_results <- results_df[train_rows, -1, drop = FALSE]
test_results <- results_df[test_rows, -1, drop = FALSE]

model_abbr <- function(full_row_names) {
  base_name <- gsub("_Train$|_Test$", "", full_row_names)
  base_name <- dplyr::case_when(
    base_name == "LR" ~ "LR", base_name == "RF" ~ "RF", base_name == "XGB" ~ "XGB",
    base_name == "LGBM" ~ "LGBM", base_name == "KNN" ~ "KNN", base_name == "CAT" ~ "CAT",
    base_name == "SVM" ~ "SVM", base_name == "MLP" ~ "MLP", TRUE ~ base_name
  )
  return(base_name)
}
rownames(train_results) <- model_abbr(rownames(train_results))
rownames(test_results) <- model_abbr(rownames(test_results))

score_direction <- list(
  AUC = "higher", Accuracy = "higher", Recall = "higher", Specificity = "higher",
  Precision = "higher", F1 = "higher", Log_Loss = "lower", Brier_Score = "lower",
  Calibration_Slope = "near_one", Intercept_in_large = "near_zero"
)

calculate_score_matrix <- function(data_df, direction_list, model_num) {
  score_mat <- matrix(NA, nrow = model_num, ncol = ncol(data_df))
  rownames(score_mat) <- rownames(data_df); colnames(score_mat) <- colnames(data_df)
  for (col in colnames(data_df)) {
    values <- as.numeric(data_df[[col]])
    if (all(is.na(values))) { values <- rep(0, model_num) } else {
      if (direction_list[[col]] == "near_one") {
        values[is.na(values)] <- max(abs(values - 1), na.rm = TRUE)
        ranks <- rank(abs(values - 1), ties.method = "min")
      } else if (direction_list[[col]] == "near_zero") {
        values[is.na(values)] <- max(abs(values - 0), na.rm = TRUE)
        ranks <- rank(abs(values - 0), ties.method = "min")
      } else if (direction_list[[col]] == "higher") {
        values[is.na(values)] <- 0
        ranks <- rank(-values, ties.method = "min")
      } else if (direction_list[[col]] == "lower") {
        values[is.na(values)] <- max(values, na.rm = TRUE)
        ranks <- rank(values, ties.method = "min")
      }
    }
    score_mat[, col] <- model_num + 1 - ranks
  }
  return(score_mat)
}

train_score_mat <- calculate_score_matrix(train_results, score_direction, 8)
test_score_mat <- calculate_score_matrix(test_results, score_direction, 8)

col_fun <- colorRamp2(breaks = seq(1, 8, by = 1), colors = colorRampPalette(c("#3a5a95", "white", "red"))(8))

plot_heatmap <- function(score_mat, original_mat, title_suffix, filename) {
  png(filename, width = 2400, height = 1800, res = 300)
  grid.newpage()
  ht <- Heatmap(
    score_mat, name = "Score", row_names_side = "left", row_names_gp = gpar(fontsize = 12, hjust = 0.5),
    column_names_rot = 45, column_names_gp = gpar(fontsize = 12, hjust = 0.5, vjust = 0.5),
    cluster_rows = FALSE, cluster_columns = FALSE, col = col_fun,
    cell_fun = function(j, i, x, y, width, height, fill) {
      original_val <- original_mat[i, colnames(score_mat)[j]]
      display_label <- ifelse(is.na(original_val), "NA", sprintf("%.3f", original_val))
      grid.text(label = display_label, x = x, y = y, gp = gpar(fontsize = 11, fontface = "bold"))
    },
    heatmap_legend_param = list(title = "Score", direction = "vertical", at = 1:8, labels = c("Low", "", "", "", "", "", "", "High"), legend_height = unit(6, "cm"))
  )
  draw(ht, padding = unit(c(5, 5, 10, 5), "mm"))
  grid.text(label = paste("Metrics Heatmap (", title_suffix, ")"), x = unit(0.5, "npc"), y = unit(0.96, "npc"), gp = gpar(fontsize = 14, col = "black"))
  dev.off()
}

plot_heatmap(train_score_mat, train_results, "Train Set", "output/Heatmap_Train.png")
plot_heatmap(test_score_mat, test_results, "Test Set", "output/Heatmap_Test.png")


# ==============================================================================
# 6. ROC, DCA, and Calibration Curves
# ==============================================================================
model_names <- c("LR", "KNN", "RF", "XGBoost", "LGBM", "SVM", "MLP", "CAT")
model_colors <- c("LR" = "red", "KNN" = "#3f38eb", "RF" = "#ff8f00", "XGBoost" = "#7a2a9d", "LGBM" = "#4fbd4e", "SVM" = "#ffb3d9", "MLP" = "#3d7a9d", "CAT" = "#ffeb3b")

prob_var_map_train <- list("LR" = prob_train_lr, "KNN" = prob_train_knn, "RF" = prob_train_rf, "XGBoost" = prob_train_xgb, "LGBM" = prob_train_lgb, "SVM" = prob_train_svm, "MLP" = prob_train_mlp, "CAT" = prob_train_cat)
prob_var_map_test <- list("LR" = prob_test_lr, "KNN" = prob_test_knn, "RF" = prob_test_rf, "XGBoost" = prob_test_xgb, "LGBM" = prob_test_lgb, "SVM" = prob_test_svm, "MLP" = prob_test_mlp, "CAT" = prob_test_cat)

# ---- ROC Curves ----
roc_train_list <- list(); auc_train <- numeric(length(model_names)); names(auc_train) <- model_names
for (model in model_names) {
  prob <- as.numeric(if (is.matrix(prob_var_map_train[[model]]) && ncol(prob_var_map_train[[model]]) >= 2) prob_var_map_train[[model]][, 2] else prob_var_map_train[[model]])
  roc_obj <- pROC::roc(response = ifelse(train_base$Result == "Yes", 1, 0), predictor = prob, quiet = TRUE, levels = c(0, 1), direction = "<")
  roc_train_list[[model]] <- roc_obj; auc_train[model] <- round(pROC::auc(roc_obj), 3)
}

png("output/ROC_Train.png", width = 2000, height = 2000, res = 300)
plot(roc_train_list[["LR"]], col = model_colors["LR"], lwd = 1.5, main = "ROC Curve (Train Set)", xlab = "1 - Specificity", ylab = "Sensitivity", xlim = c(1, 0), ylim = c(0, 1))
for (model in model_names[-which(model_names == "LR")]) { lines(roc_train_list[[model]], col = model_colors[model], lwd = 1.5) }
legend("bottomright", inset = c(0.01, 0), legend = paste0(model_names, " (AUC = ", sprintf("%.3f", auc_train), ")"), col = model_colors[model_names], lty = 1, lwd = 1.5, cex = 0.8, bty = "n")
dev.off()

roc_test_list <- list(); auc_test <- numeric(length(model_names)); names(auc_test) <- model_names
for (model in model_names) {
  prob <- as.numeric(if (is.matrix(prob_var_map_test[[model]]) && ncol(prob_var_map_test[[model]]) >= 2) prob_var_map_test[[model]][, 2] else prob_var_map_test[[model]])
  roc_obj <- pROC::roc(response = ifelse(test_base$Result == "Yes", 1, 0), predictor = prob, quiet = TRUE, levels = c(0, 1), direction = "<")
  roc_test_list[[model]] <- roc_obj; auc_test[model] <- round(pROC::auc(roc_obj), 3)
}

png("output/ROC_Test.png", width = 2000, height = 2000, res = 300)
plot(roc_test_list[["LR"]], col = model_colors["LR"], lwd = 1.5, main = "ROC Curve (Test Set)", xlab = "1 - Specificity", ylab = "Sensitivity", xlim = c(1, 0), ylim = c(0, 1))
for (model in model_names[-which(model_names == "LR")]) { lines(roc_test_list[[model]], col = model_colors[model], lwd = 1.5) }
legend("bottomright", inset = c(0.01, 0), legend = paste0(model_names, " (AUC = ", sprintf("%.3f", auc_test), ")"), col = model_colors[model_names], lty = 1, lwd = 1.5, cex = 0.8, bty = "n")
dev.off()

# ---- DCA Curves ----
dca_data_train <- data.frame(outcome = as.numeric(train_base$Result == "Yes"), LR = prob_train_lr, NNet = prob_train_knn, RF = prob_train_rf, SVM = prob_train_svm, NB = prob_train_mlp, XGB = prob_train_xgb, LGBM = prob_train_lgb, CAT = prob_train_cat)
dca_data_test <- data.frame(outcome = as.numeric(test_base$Result == "Yes"), LR = prob_test_lr, NNet = prob_test_knn, RF = prob_test_rf, SVM = prob_test_svm, NB = prob_test_mlp, XGB = prob_test_xgb, LGBM = prob_test_lgb, CAT = prob_test_cat)
thresholds <- seq(0, 1, by = 0.01)

dca_list_train <- lapply(c("LR", "NNet", "RF", "SVM", "NB", "XGB", "LGBM", "CAT"), function(x) decision_curve(as.formula(paste("outcome ~", x)), data = dca_data_train, family = binomial(), thresholds = thresholds, confidence.interval = FALSE))
dca_list_test <- lapply(c("LR", "NNet", "RF", "SVM", "NB", "XGB", "LGBM", "CAT"), function(x) decision_curve(as.formula(paste("outcome ~", x)), data = dca_data_test, family = binomial(), thresholds = thresholds, confidence.interval = FALSE))

png("output/DCA_Train.png", width = 2000, height = 2000, res = 300)
plot_decision_curve(dca_list_train, curve.names = model_names, col = model_colors[model_names], lwd = 2, confidence.intervals = FALSE, main = "DCA (Train Set)", xlab = "Threshold Probability", ylab = "Net Benefit", xlim = c(0, 1), ylim = c(-0.1, 1), legend.position = "bottomleft")
dev.off()

png("output/DCA_Test.png", width = 2000, height = 2000, res = 300)
plot_decision_curve(dca_list_test, curve.names = model_names, col = model_colors[model_names], lwd = 2, confidence.intervals = FALSE, main = "DCA (Test Set)", xlab = "Threshold Probability", ylab = "Net Benefit", xlim = c(0, 1), ylim = c(-0.1, 1), legend.position = "bottomleft")
dev.off()

# ---- Calibration Curves ----
get_calibration_obj <- function(pred_prob, actual_label) {
  cal_data <- data.frame(Predicted = pred_prob, Actual = actual_label)
  dd <- datadist(cal_data); assign("dd", dd, envir = .GlobalEnv); options(datadist = "dd")
  fit <- lrm(Actual ~ Predicted, data = cal_data, x = TRUE, y = TRUE)
  return(calibrate(fit, method = "boot", B = 100))
}
extract_cal_data <- function(cal_obj) { data.frame(x = cal_obj[, 1], y = cal_obj[, 2]) }

png("output/Calibration_Train.png", width = 2000, height = 2000, res = 300)
first_data <- extract_cal_data(get_calibration_obj(prob_train_lr, ifelse(train_base$Result == "Yes", 1, 0)))
plot(x = first_data$x, y = first_data$y, type = "l", col = model_colors["LR"], lwd = 2, main = "Calibration Plot (Train Set)", xlab = "Predicted Probability", ylab = "Observed Probability", xlim = c(0, 1), ylim = c(0, 1))
for (model in model_names[-which(model_names == "LR")]) {
  tryCatch({ lines(x = extract_cal_data(get_calibration_obj(prob_var_map_train[[model]], ifelse(train_base$Result == "Yes", 1, 0)))$x, y = extract_cal_data(get_calibration_obj(prob_var_map_train[[model]], ifelse(train_base$Result == "Yes", 1, 0)))$y, col = model_colors[model], lwd = 2, type = "l") }, error = function(e){})
}
abline(0, 1, lty = 2, col = "gray50", lwd = 1.5)
legend("bottomright", legend = c(model_names, "Ideal"), col = c(model_colors[model_names], "gray50"), lty = c(rep(1, length(model_names)), 2), lwd = 2, bty = "n")
dev.off()

png("output/Calibration_Test.png", width = 2000, height = 2000, res = 300)
first_data_test <- extract_cal_data(get_calibration_obj(prob_test_lr, ifelse(test_base$Result == "Yes", 1, 0)))
plot(x = first_data_test$x, y = first_data_test$y, type = "l", col = model_colors["LR"], lwd = 2, main = "Calibration Plot (Test Set)", xlab = "Predicted Probability", ylab = "Observed Probability", xlim = c(0, 1), ylim = c(0, 1))
for (model in model_names[-which(model_names == "LR")]) {
  tryCatch({ lines(x = extract_cal_data(get_calibration_obj(prob_var_map_test[[model]], ifelse(test_base$Result == "Yes", 1, 0)))$x, y = extract_cal_data(get_calibration_obj(prob_var_map_test[[model]], ifelse(test_base$Result == "Yes", 1, 0)))$y, col = model_colors[model], lwd = 2, type = "l") }, error = function(e){})
}
abline(0, 1, lty = 2, col = "gray50", lwd = 1.5)
legend("bottomright", legend = c(model_names, "Ideal"), col = c(model_colors[model_names], "gray50"), lty = c(rep(1, length(model_names)), 2), lwd = 2, bty = "n")
dev.off()


# ==============================================================================
# 7. CatBoost SHAP Value Visualization
# ==============================================================================
train_features_matrix <- as.matrix(train_base[, features])
train_pool_shap <- catboost.load_pool(data = train_features_matrix)
shap_values_cat <- catboost.get_feature_importance(model = cat_model, pool = train_pool_shap, type = "ShapValues")
shap_matrix_cat <- shap_values_cat[, 1:length(features)]
colnames(shap_matrix_cat) <- features

sv <- shapviz(object = shap_matrix_cat, X = train_features_matrix, X_pred = train_features_matrix, model_class = "classification")

axis_theme <- theme(axis.title = element_text(size = 16), axis.text = element_text(size = 12), plot.title = element_text(hjust = 0.5, color = "black"))

p1 <- sv_importance(sv, kind = "bar", show_numbers = TRUE, fill = "#fca50a") + theme_bw() + ggtitle("CatBoost Feature Importance") + axis_theme
ggsave("output/SHAP_Feature_Importance_Bar.png", p1, width = 8, height = 6, dpi = 300)

p2 <- sv_importance(sv, kind = "beeswarm", viridis_args = list(begin = 0.25, end = 0.85, option = "B")) + theme_bw() + ggtitle("CatBoost SHAP Summary Plot") + axis_theme
ggsave("output/SHAP_Summary_Beeswarm.png", p2, width = 8, height = 6, dpi = 300)

# Waterfall plots for high and low-risk samples
high_risk_idx <- 50
p6 <- sv_waterfall(sv, row_id = high_risk_idx, fill_colors = c("#f7d13d", "#a52c60")) + theme_bw() + ggtitle(paste0("CatBoost - High Risk Sample (ID:", high_risk_idx, ")")) + axis_theme
ggsave("output/SHAP_Waterfall_HighRisk.png", p6, width = 8, height = 6, dpi = 300)

low_risk_idx <- 500 # Modified from the original 500 to prevent out-of-bounds error if the training set is small
if (low_risk_idx <= nrow(train_base)) {
  p7 <- sv_waterfall(sv, row_id = low_risk_idx, fill_colors = c("#f7d13d", "#a52c60")) + theme_bw() + ggtitle(paste0("CatBoost - Low Risk Sample (ID:", low_risk_idx, ")")) + axis_theme
  ggsave("output/SHAP_Waterfall_LowRisk.png", p7, width = 8, height = 6, dpi = 300)
}

cat("\n==================================== Execution Successfully Completed ====================================\n")