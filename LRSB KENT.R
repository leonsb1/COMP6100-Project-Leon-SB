install.packages("dplyr")
install.packages("ggplot2")
install.packages("MASS")
install.packages("e1071")
install.packages("pROC")
install.packages("PRROC")
install.packages("keras3")
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(MASS)
  library(e1071)
  library(pROC)
  library(PRROC)
  library(keras3)
})

set.seed(6100)

dir.create("figures", showWarnings = FALSE)

cat("\nPackages loaded successfully.\n")
# 2. Load and check the data
dat <- read.csv(
  "online_shoppers_intention.csv",
  stringsAsFactors = FALSE
)

stopifnot("Revenue" %in% names(dat))

dat$Revenue <- factor(
  toupper(as.character(dat$Revenue)),
  levels = c("FALSE", "TRUE")
)

factor_vars <- c(
  "Month",
  "OperatingSystems",
  "Browser",
  "Region",
  "TrafficType",
  "VisitorType",
  "Weekend"
)

dat[factor_vars] <- lapply(dat[factor_vars], factor)

cat("\nDataset rows:", nrow(dat), "\n")
cat("Dataset columns:", ncol(dat), "\n")
cat("Missing cells:", sum(is.na(dat)), "\n")

print(table(dat$Revenue))
print(round(100 * prop.table(table(dat$Revenue)), 2))

if (anyNA(dat)) {
  stop("Missing data found. Check the dataset before continuing.")
}
# Show the class balance
p_class <- ggplot(dat, aes(Revenue, fill = Revenue)) +
  geom_bar() +
  labs(
    title = "Distribution of purchase outcome",
    x = "Revenue",
    y = "Number of sessions"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

ggsave(
  "figures/class_balance_R.png",
  p_class,
  width = 7,
  height = 4,
  dpi = 300
)

cat("\nClass balance figure saved.\n")
# 3. Split the data
stratified_sample <- function(y, prop) {
  unlist(
    lapply(split(seq_along(y), y), function(ii) {
      sample(ii, size = floor(length(ii) * prop))
    }),
    use.names = FALSE
  )
}

set.seed(6100)

train_id <- sort(
  stratified_sample(dat$Revenue, 0.70)
)

remain_id <- setdiff(
  seq_len(nrow(dat)),
  train_id
)

set.seed(6101)

val_local <- stratified_sample(
  dat$Revenue[remain_id],
  0.50
)

valid_id <- sort(remain_id[val_local])

test_id <- setdiff(
  remain_id,
  valid_id
)

train <- dat[train_id, , drop = FALSE]
valid <- dat[valid_id, , drop = FALSE]
test <- dat[test_id, , drop = FALSE]
# Use the training categories in the validation and test data
for (v in factor_vars) {
  
  train_levels <- levels(droplevels(train[[v]]))
  
  fallback <- names(which.max(table(train[[v]])))
  
  valid_values <- as.character(valid[[v]])
  valid_values[!valid_values %in% train_levels] <- fallback
  
  valid[[v]] <- factor(
    valid_values,
    levels = train_levels
  )
  
  test_values <- as.character(test[[v]])
  test_values[!test_values %in% train_levels] <- fallback
  
  test[[v]] <- factor(
    test_values,
    levels = train_levels
  )
}

cat("\nData split completed.\n")

cat(
  "Training:", nrow(train),
  "| Validation:", nrow(valid),
  "| Test:", nrow(test),
  "\n"
)

print(
  rbind(
    Training = prop.table(table(train$Revenue)),
    Validation = prop.table(table(valid$Revenue)),
    Test = prop.table(table(test$Revenue))
  )
)
# 4. Fit logistic regression
cat("\nFitting logistic regression model...\n")

glm_fit <- glm(
  Revenue ~ .,
  data = train,
  family = binomial(link = "logit")
)

glm_prob <- as.numeric(
  predict(glm_fit, newdata = test, type = "response")
)

cat("Logistic regression completed.\n")
# 5. Prepare the data for the other models
form_x <- ~ . - Revenue

x_train0 <- model.matrix(form_x, data = train)
x_valid0 <- model.matrix(form_x, data = valid)
x_test0 <- model.matrix(form_x, data = test)

drop_intercept <- function(x) {
  x[, colnames(x) != "(Intercept)", drop = FALSE]
}

x_train0 <- drop_intercept(x_train0)
x_valid0 <- drop_intercept(x_valid0)
x_test0 <- drop_intercept(x_test0)

align_cols <- function(x, cols) {
  
  missing <- setdiff(cols, colnames(x))
  
  if (length(missing) > 0) {
    
    z <- matrix(
      0,
      nrow(x),
      length(missing),
      dimnames = list(NULL, missing)
    )
    
    x <- cbind(x, z)
  }
  
  x[, cols, drop = FALSE]
}

cols <- colnames(x_train0)

x_valid0 <- align_cols(x_valid0, cols)
x_test0 <- align_cols(x_test0, cols)

keep <- apply(
  x_train0,
  2,
  function(z) is.finite(sd(z)) && sd(z) > 0
)

x_train <- x_train0[, keep, drop = FALSE]
x_valid <- x_valid0[, keep, drop = FALSE]
x_test <- x_test0[, keep, drop = FALSE]
# 6. Fit LDA
cat("\nFitting LDA model...\n")

lda_fit <- MASS::lda(
  x = x_train,
  grouping = train$Revenue
)

lda_prob <- predict(
  lda_fit,
  newdata = x_test
)$posterior[, "TRUE"]

cat("LDA completed.\n")
# 7. Scale the data using the training set
mu <- colMeans(x_train)
sig <- apply(x_train, 2, sd)

sig[!is.finite(sig) | sig == 0] <- 1

scale_train_stats <- function(x) {
  
  sweep(
    sweep(x, 2, mu, "-"),
    2, sig, "/"
  )
}

sx_train <- as.data.frame(
  scale_train_stats(x_train)
)

sx_valid <- as.data.frame(
  scale_train_stats(x_valid)
)

sx_test <- as.data.frame(
  scale_train_stats(x_test)
)

sx_train$Revenue <- train$Revenue
# 8. Fit and tune the radial SVM
cat("\nStarting radial SVM tuning.\n")
cat("This section may take several minutes.\n")

set.seed(6102)

svm_tune <- e1071::tune(
  e1071::svm,
  Revenue ~ .,
  data = sx_train,
  kernel = "radial",
  probability = TRUE,
  scale = FALSE,
  ranges = list(
    cost = c(1, 10),
    gamma = c(0.001, 0.01, 0.1)
  ),
  tunecontrol = e1071::tune.control(cross = 3)
)

print(summary(svm_tune))

svm_fit <- svm_tune$best.model

svm_raw <- predict(
  svm_fit,
  newdata = sx_test,
  probability = TRUE
)

svm_prob <- attr(
  svm_raw,
  "probabilities"
)[, "TRUE"]

cat("SVM completed.\n")
# 9. Train the neural network
cat("\nStarting neural network training.\n")

sx_train_x <- dplyr::select(sx_train, -Revenue)

xtr_nn <- as.matrix(sx_train_x)
xva_nn <- as.matrix(sx_valid)
xte_nn <- as.matrix(sx_test)

ytr_nn <- as.numeric(train$Revenue == "TRUE")
yva_nn <- as.numeric(valid$Revenue == "TRUE")

keras3::clear_session()

nn <- keras_model_sequential(
  input_shape = c(ncol(xtr_nn))
) |>
  layer_dense(
    units = 64,
    activation = "relu"
  ) |>
  layer_dropout(rate = 0.30) |>
  layer_dense(
    units = 32,
    activation = "relu"
  ) |>
  layer_dropout(rate = 0.20) |>
  layer_dense(
    units = 1,
    activation = "sigmoid"
  )

nn |> compile(
  optimizer = optimizer_adam(learning_rate = 0.001),
  loss = "binary_crossentropy",
  metrics = c("accuracy")
)

early_stop <- callback_early_stopping(
  monitor = "val_loss",
  patience = 8,
  restore_best_weights = TRUE
)

history <- nn |> fit(
  xtr_nn,
  ytr_nn,
  validation_data = list(xva_nn, yva_nn),
  epochs = 100,
  batch_size = 128,
  callbacks = list(early_stop),
  verbose = 1
)

nn_prob <- as.numeric(
  predict(nn, xte_nn)
)

cat("Neural network completed.\n")
# 10. Evaluate the models
evaluate <- function(prob, truth, name, threshold = 0.5) {
  
  truth <- factor(
    truth,
    levels = c("FALSE", "TRUE")
  )
  
  pred <- factor(
    ifelse(prob >= threshold, "TRUE", "FALSE"),
    levels = c("FALSE", "TRUE")
  )
  
  cm <- table(
    Predicted = pred,
    Actual = truth
  )
  
  tn <- as.numeric(cm["FALSE", "FALSE"])
  fp <- as.numeric(cm["TRUE", "FALSE"])
  fn <- as.numeric(cm["FALSE", "TRUE"])
  tp <- as.numeric(cm["TRUE", "TRUE"])
  
  prec <- ifelse(tp + fp == 0, NA, tp / (tp + fp))
  rec <- ifelse(tp + fn == 0, NA, tp / (tp + fn))
  spec <- ifelse(tn + fp == 0, NA, tn / (tn + fp))
  
  f1 <- ifelse(
    is.na(prec + rec) || prec + rec == 0,
    NA,
    2 * prec * rec / (prec + rec)
  )
  
  roc_obj <- pROC::roc(
    truth,
    prob,
    levels = c("FALSE", "TRUE"),
    direction = "<",
    quiet = TRUE
  )
  
  pr_obj <- PRROC::pr.curve(
    scores.class0 = prob[truth == "TRUE"],
    scores.class1 = prob[truth == "FALSE"],
    curve = FALSE
  )
  
  data.frame(
    Model = name,
    Threshold = threshold,
    Accuracy = (tp + tn) / sum(cm),
    Precision = prec,
    Recall = rec,
    Specificity = spec,
    F1 = f1,
    Balanced_Accuracy = (rec + spec) / 2,
    ROC_AUC = as.numeric(pROC::auc(roc_obj)),
    PR_AUC = pr_obj$auc.integral,
    TN = tn,
    FP = fp,
    FN = fn,
    TP = tp
  )
}
# Compare the four models
results <- dplyr::bind_rows(
  
  evaluate(
    glm_prob,
    test$Revenue,
    "Logistic GLM"
  ),
  
  evaluate(
    lda_prob,
    test$Revenue,
    "LDA"
  ),
  
  evaluate(
    svm_prob,
    test$Revenue,
    "Radial SVM"
  ),
  
  evaluate(
    nn_prob,
    test$Revenue,
    "Neural network"
  )
)

print(results)

write.csv(
  results,
  "model_comparison_R_results.csv",
  row.names = FALSE
)

cat("\nModel comparison results saved.\n")
# 11. Save the confusion matrices
prob_list <- list(
  "Logistic GLM" = glm_prob,
  "LDA" = lda_prob,
  "Radial SVM" = svm_prob,
  "Neural network" = nn_prob
)

for (nm in names(prob_list)) {
  
  pr <- prob_list[[nm]]
  
  cm <- table(
    Predicted = factor(
      ifelse(pr >= 0.5, "TRUE", "FALSE"),
      levels = c("FALSE", "TRUE")
    ),
    Actual = test$Revenue
  )
  
  safe_nm <- gsub(
    "[^A-Za-z0-9]+",
    "_",
    nm
  )
  
  write.csv(
    as.data.frame(cm),
    paste0("confusion_", safe_nm, ".csv"),
    row.names = FALSE
  )
}
# 12. Plot the ROC curves
roc_objs <- lapply(
  prob_list,
  function(pr) {
    pROC::roc(
      test$Revenue,
      pr,
      levels = c("FALSE", "TRUE"),
      direction = "<",
      quiet = TRUE
    )
  }
)

png(
  "figures/roc_comparison_R.png",
  width = 1800,
  height = 1400,
  res = 220
)

plot(
  roc_objs[[1]],
  lwd = 2,
  main = "ROC curves: held-out test set"
)

for (i in 2:length(roc_objs)) {
  plot(
    roc_objs[[i]],
    add = TRUE,
    lwd = 2,
    col = i
  )
}

legend(
  "bottomright",
  legend = names(roc_objs),
  lwd = 2,
  col = seq_along(roc_objs)
)

dev.off()
# 13. Plot the precision-recall curves
pr_objs <- lapply(
  prob_list,
  function(pr) {
    PRROC::pr.curve(
      scores.class0 = pr[test$Revenue == "TRUE"],
      scores.class1 = pr[test$Revenue == "FALSE"],
      curve = TRUE
    )
  }
)

png(
  "figures/pr_comparison_R.png",
  width = 1800,
  height = 1400,
  res = 220
)

plot(
  pr_objs[[1]],
  lwd = 2,
  main = "Precision-recall curves: held-out test set"
)

for (i in 2:length(pr_objs)) {
  plot(
    pr_objs[[i]],
    add = TRUE,
    lwd = 2,
    col = i
  )
}

legend(
  "topright",
  legend = names(pr_objs),
  lwd = 2,
  col = seq_along(pr_objs)
)

dev.off()
# 14. Save the neural network training plot
png(
  "figures/neural_network_training_R.png",
  width = 1600,
  height = 1000,
  res = 200
)

plot(history)

dev.off()

