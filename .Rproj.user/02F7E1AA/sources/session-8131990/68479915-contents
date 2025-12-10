# save_rf_plot.R  ---- run this once locally
library(dplyr)
library(caret)
library(randomForest)
library(ggplot2)
library(plotly)
library(htmlwidgets)

# 1. load dataset (adjust path)
df <- read.csv("/Users/cynthiak/Downloads/Cleaned_Solar_Footprints.csv",
               stringsAsFactors = FALSE)

# 2. prepare data (same as your model pipeline)
df_model <- df %>% select(-objectid, -shape__area, -shape__length)
y <- df_model$acres
X <- df_model %>% select(-acres)
char_cols <- sapply(X, is.character)
X[char_cols] <- lapply(X[char_cols], factor)
dummies <- dummyVars(~ ., data = X)
X_transformed <- as.data.frame(predict(dummies, newdata = X))

# 3. (Optional) speedups for development: smaller model
set.seed(42)
rf_reg <- randomForest(
  x = X_transformed,
  y = y,
  ntree = 200,                     # reduce during dev (use 500 for final)
  mtry = floor(sqrt(ncol(X_transformed))),
  importance = TRUE
)

# 4. feature importance
imp <- importance(rf_reg, type = 1)
importance_df <- as.data.frame(imp)
importance_df$Feature <- rownames(importance_df)
importance_top <- importance_df %>% arrange(desc(`%IncMSE`)) %>% head(15)

# 5. plot
p_imp <- ggplot(importance_top, aes(x = reorder(Feature, `%IncMSE`), y = `%IncMSE`)) +
  geom_col() + coord_flip() +
  labs(title = "Top 15 Feature Importances – Predicting Acres",
       x = "Feature", y = "Importance (%IncMSE)") +
  theme_minimal()

# 6. save interactive plot as standalone HTML widget
widget <- plotly::ggplotly(p_imp)

# OPTION A: self-contained (single file — might be large)
htmlwidgets::saveWidget(widget, "rf_feature_importance.html", selfcontained = TRUE)

# OPTION B (recommended for very large widgets): not selfcontained
# This creates rf_feature_importance.html + a folder rf_feature_importance_files/
# htmlwidgets::saveWidget(widget, "rf_feature_importance.html", selfcontained = FALSE)
