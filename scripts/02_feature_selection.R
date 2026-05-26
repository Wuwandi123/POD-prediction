# ==========================================
# 02: Feature Selection (Boruta & LASSO)
# ==========================================
# Load required packages
library(readr)
library(Boruta)
library(ggplot2)
library(ggridges)
library(glmnet)
library(VennDiagram)
library(grid)
library(dplyr)
library(tidyr)

# Ensure this script is run from the RStudio Project root directory
cat("\n=== 1. Load training set ===\n")
dev <- read.csv("data/train.csv")
dev <- na.omit(dev)
dev$Result <- as.factor(dev$Result)

# Define columns to exclude
drop_cols <- c("Result", "Cohort")
x_vars <- setdiff(colnames(dev), drop_cols)

# Define specific variables to exclude during plotting
exclude_vars <- c("Albumin", "Platelet", "Lymphocyte", "Neutrophil", "Monocytes", "ID")


# ==========================================
# 2. Boruta Algorithm Feature Selection
# ==========================================
cat("\n=== 2. Start running Boruta feature selection ===\n")
set.seed(123) 
boruta_fit <- Boruta(x = dev[, x_vars], 
                     y = dev$Result, 
                     maxRuns = 200, 
                     doTrace = 2) 

# Process tentative features
boruta_final <- TentativeRoughFix(boruta_fit)
cat("\nBoruta execution completed.\n")

# Extract feature decision information
feature_names <- colnames(boruta_fit$ImpHistory)
decision_df <- data.frame(
  Feature = feature_names,
  Decision = as.character(boruta_fit$finalDecision[match(feature_names, names(boruta_fit$finalDecision))]),
  stringsAsFactors = FALSE
)
decision_df$Decision[grepl("^shadow", decision_df$Feature)] <- "Shadow"
decision_df$Decision <- factor(decision_df$Decision, levels = c("Confirmed", "Tentative", "Rejected", "Shadow"))


# ==========================================
# Boruta Plotting Section
# ==========================================
cat("\n=== Start plotting Boruta charts ===\n")

# Plot 1: Ridge plot with green gradient for Confirmed features
imp_data_confirmed <- as.data.frame(boruta_final$ImpHistory) %>%
  tidyr::pivot_longer(cols = everything(), names_to = "Feature", values_to = "Importance") %>%
  dplyr::left_join(decision_df, by = "Feature") %>%
  dplyr::filter(Decision == "Confirmed" & !is.na(Importance) & !(Feature %in% exclude_vars))

feature_medians <- imp_data_confirmed %>%
  dplyr::group_by(Feature) %>%
  dplyr::summarise(
    median_imp = median(Importance, na.rm = TRUE),
    max_imp = max(Importance, na.rm = TRUE),
    min_imp = min(Importance, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  dplyr::arrange(desc(median_imp))

imp_data_confirmed$Feature <- factor(imp_data_confirmed$Feature, levels = feature_medians$Feature)
gradient_colors <- colorRampPalette(c("#BEE3BB", "#347A32"))(nrow(feature_medians))
darker_green <- "#2A5C2A"
highlight_color <- "#E74C3C"

p1 <- ggplot(imp_data_confirmed, aes(x = Importance, y = Feature, fill = Feature)) +
  geom_density_ridges(alpha = 0.85, scale = 1.2, rel_min_height = 0.01, bandwidth = 0.8, panel_scaling = FALSE, jittered_points = TRUE, point_size = 0.4, point_alpha = 0.5, point_color = darker_green, color = darker_green) +
  geom_hline(yintercept = 1:nrow(feature_medians), color = "#E0E0E0", linewidth = 0.3) +
  geom_vline(xintercept = seq(floor(min(imp_data_confirmed$Importance)), ceiling(max(imp_data_confirmed$Importance)), by = 2), color = "#E0E0E0", linewidth = 0.3) +
  geom_vline(xintercept = 0, color = "grey40", linetype = "dashed", linewidth = 0.6) +
  geom_point(data = feature_medians, aes(x = median_imp, y = Feature), size = 3, color = highlight_color, shape = 18, inherit.aes = FALSE) +
  geom_point(data = feature_medians, aes(x = median_imp, y = Feature), size = 5, color = highlight_color, shape = 1, stroke = 1.2, alpha = 0.7, inherit.aes = FALSE) +
  geom_text(data = feature_medians, aes(x = max_imp + 0.8, y = Feature, label = sprintf("%.2f", median_imp)), hjust = 0, size = 3.5, fontface = "bold", color = darker_green, inherit.aes = FALSE) +
  scale_fill_manual(values = gradient_colors) +
  scale_x_continuous(limits = c(min(feature_medians$min_imp) - 1, max(feature_medians$max_imp) + 4), expand = expansion(mult = c(0.02, 0.05)), breaks = seq(floor(min(imp_data_confirmed$Importance)), ceiling(max(imp_data_confirmed$Importance)), by = 1)) +
  guides(fill = "none") +
  labs(title = "Ridge Plot of Confirmed Features Importance", subtitle = "Filtered explicitly specified variables", x = "Variable Importance (Z-score)", y = NULL) +
  theme_ridges(font_size = 12, grid = FALSE) +
  theme(plot.background = element_rect(fill = "#FAFAFA", color = NA))

print(p1)
ggsave("output/1_Boruta_Confirmed_Ridge.png", p1, width = 10, height = 8, dpi = 300)

# Plot 2: Ridge plot for decision status of all features
imp_data_all <- as.data.frame(boruta_fit$ImpHistory) %>%
  tidyr::pivot_longer(cols = everything(), names_to = "Feature", values_to = "Importance", values_drop_na = FALSE) %>%
  dplyr::left_join(decision_df, by = "Feature") %>%
  dplyr::filter(!is.na(Decision) & !is.na(Importance) & Importance != Inf & Importance != -Inf & !(Feature %in% exclude_vars))

feature_order_all <- imp_data_all %>%
  dplyr::group_by(Feature) %>%
  dplyr::summarise(mean_imp = mean(Importance, na.rm = TRUE), .groups = "drop") %>%
  dplyr::arrange(dplyr::desc(mean_imp)) %>%
  dplyr::pull(Feature)

imp_data_all$Feature <- factor(imp_data_all$Feature, levels = feature_order_all)

p2 <- ggplot(imp_data_all, aes(x = Importance, y = Feature, fill = Decision)) +
  geom_density_ridges(alpha = 0.8, scale = 1.2, rel_min_height = 0.001, na.rm = TRUE, jittered_points = FALSE, bandwidth = 0.5) +
  scale_fill_manual(values = c("Confirmed" = "#4daf4a", "Tentative" = "#fdae61", "Rejected" = "#d7191c", "Shadow" = "#00c"), drop = FALSE) +
  labs(title = "Feature Importance Analysis (Boruta Algorithm)", subtitle = "Filtered explicitly specified variables", x = "Importance (Z-score)", y = "Features") +
  theme_ridges(center_axis_labels = TRUE) +
  xlim(c(floor(min(imp_data_all$Importance, na.rm = TRUE)) - 1, ceiling(max(imp_data_all$Importance, na.rm = TRUE)) + 1))

print(p2)
ggsave("output/2_Boruta_AllFeatures_Ridge.png", p2, width = 10, height = 10, dpi = 300)

# Plot 3: Bar plot of important features
selected_features <- getSelectedAttributes(boruta_final, withTentative = FALSE)
selected_features <- setdiff(selected_features, exclude_vars)

feature_importance <- attStats(boruta_final)
feature_importance$Feature <- rownames(feature_importance)
feature_importance <- feature_importance[!(feature_importance$Feature %in% exclude_vars), c("Feature", "meanImp", "decision")]
important_features_detail <- feature_importance[feature_importance$Feature %in% selected_features, ]

p3 <- ggplot(important_features_detail, aes(x = reorder(Feature, meanImp), y = meanImp)) +
  geom_bar(stat = "identity", fill = "#4daf4a", width = 0.7) +
  coord_flip() +
  labs(title = "Selected Features by Mean Importance", x = "Feature", y = "Mean Importance Score") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5, face = "bold"))

print(p3)
ggsave("output/3_Boruta_BarPlot.png", p3, width = 8, height = 6, dpi = 300)



# 3. LASSO Regression Feature Selection (including Profile and Selection plots)
# ==========================================
library(glmnet)
library(Matrix)
library(foreign)
library(psych)
# Ensure ggplot2 is loaded for plotting bar charts
library(ggplot2) 

str(dev)
# Build x matrix (adapt column numbers for k-1 dummy variables, excluding dataset column)
# Extract columns dynamically to avoid manual calculation
x <- as.matrix(dev[, c(8:(ncol(dev)-1))])  
y <- as.matrix(dev$Result)

# ------------------------------------------
# 3.1 Fit model and save Profile plot
# ------------------------------------------
fit <- glmnet(x, y, alpha = 1, family = "binomial")

# Save LASSO coefficient path plot
png("output/3a_LASSO_Profile.png", width = 1800, height = 1400, res = 300)
par(mar = c(5, 4, 4, 2) + 0.1)
plot(fit, xvar = "lambda", label = TRUE)
title(main = "LASSO Coefficient Path", line = 2.5)
dev.off()

print(fit)

# ------------------------------------------
# 3.2 Cross-validation and save CV plot
# ------------------------------------------
set.seed(123)
cv.fit <- cv.glmnet(x, y, alpha = 1, nfolds = 10, family = "binomial")

# Save cross-validation plot
png("output/3b_LASSO_CV_Selection.png", width = 1800, height = 1400, res = 300)
par(mar = c(5, 4, 4, 2) + 0.1)
plot(cv.fit)
title(main = "LASSO Cross-Validation", line = 2.5)
abline(v = log(c(cv.fit$lambda.min, cv.fit$lambda.1se)), lty = 2, col = c("red", "blue"))
dev.off()

# ------------------------------------------
# 3.3 Extract features and plot importance bar chart
# ------------------------------------------
# Extract coefficients at 1 standard error (lambda.1se)
coefficients <- coef(cv.fit, s = "lambda.1se")

# Process sparse matrix to extract non-zero features
coefficients_df <- data.frame(
  Coefficient = coefficients@x,  
  variable = rownames(coefficients)[coefficients@i + 1]  
)

# Exclude the intercept
coefficients_df <- coefficients_df[coefficients_df$variable != "(Intercept)", ]
lasso_features <- as.character(coefficients_df$variable)

# Plot LASSO coefficient bar chart
p_lasso_bar <- ggplot(coefficients_df, aes(x = Coefficient, y = variable)) +
  geom_col(fill = "#fca50a", width = 0.6) +
  labs(
    title = "Feature Coefficients - LASSO Regression",
    x = "Coefficient Value",
    y = ""
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 14),
    axis.title.x = element_text(size = 12),
    axis.title.y = element_text(size = 12),
    axis.text.x = element_text(size = 12),
    axis.text.y = element_text(size = 12)
  )

print(p_lasso_bar)

# Save bar chart
ggsave("output/3c_LASSO_Coefficients_Bar.png", p_lasso_bar, width = 8, height = 6, dpi = 300)


# ==========================================
# 4. Compare LASSO and Boruta (Venn Diagram and Radial Plot)
# ==========================================
cat("\n=== 4. Generate comparison charts ===\n")
common_features <- intersect(lasso_features, selected_features)
lasso_only <- setdiff(lasso_features, common_features)
boruta_only <- setdiff(selected_features, common_features)

cat("Number of features unique to LASSO: ", length(lasso_only), "\n")
cat("Number of features unique to Boruta: ", length(boruta_only), "\n")
cat("Number of commonly selected features: ", length(common_features), "\n")
print(common_features)

# Plot Venn Diagram
png("output/5_feature_venn_diagram.png", width = 800, height = 800, res = 300)
grid.newpage()
draw.pairwise.venn(
  area1 = length(lasso_features),
  area2 = length(selected_features),
  cross.area = length(common_features),
  category = c("LASSO", "Boruta"),
  fill = c("#FF6B6B", "#4ECDC4"),
  alpha = 0.7, lty = "blank", fontface = "bold", fontfamily = "serif",
  cat.cex = 1.4, cat.pos = c(-30, 30), cat.dist = c(-0.05, -0.05), 
  main = "LASSO vs Boruta Features", main.cex = 1.5, cex = 1.2, label.col = "black"
)
dev.off()

# Plot Radial Plot
p_radial <- ggplot() +
  geom_segment(data = connect_data, aes(x = x1, y = y1, xend = x2, yend = y2), color = "gray70", linetype = "dashed", linewidth = 1) +
  geom_point(data = radial_data, aes(x = x, y = y, color = Method), size = 6, alpha = 0.9) +
  geom_text(data = radial_data, aes(x = label_x, y = label_y, label = Feature), size = 4, angle = 0, hjust = 0.5, vjust = 0.5, color = "black") +
  scale_color_manual(values = c("LASSO" = "#FF9900", "Boruta" = "#3366CC")) +
  theme_void() +
  theme(
    #  ggplot2::margin
    plot.title = element_text(hjust = 0.5, size = 16, face = "bold", margin = ggplot2::margin(b = 20)),
    legend.position = c(0.85, 0.9), 
    legend.justification = c(0, 0.5), 
    legend.title = element_blank(),
    legend.background = element_rect(fill = "white", color = NA), 
    legend.key = element_blank(), 
    legend.text = element_text(size = 12, hjust = 0)
  ) +
  coord_cartesian(xlim = c(-3.5, 3.5), ylim = c(-3.5, 3.5)) +
  labs(title = "Radial Plot: LASSO vs Boruta Features")

# Save Radial Plot
print(p_radial)