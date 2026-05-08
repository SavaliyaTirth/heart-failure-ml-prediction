
library(readxl)
library(janitor)
library(dplyr)
library(ggplot2)
library(caret)
library(pROC)
library(rpart)
library(rpart.plot)
library(randomForest)
library(gbm)

df <- read_excel("Downloads/heart_failure_clinical_records_dataset.xlsx") |>
  clean_names()

str(df)
summary(df)
colSums(is.na(df))

df$anaemia <- factor(df$anaemia, levels = c(0, 1), labels = c("No", "Yes"))
df$diabetes <- factor(df$diabetes, levels = c(0, 1), labels = c("No", "Yes"))
df$high_blood_pressure <- factor(df$high_blood_pressure, levels = c(0, 1), labels = c("No", "Yes"))
df$sex <- factor(df$sex, levels = c(0, 1), labels = c("Female", "Male"))
df$smoking <- factor(df$smoking, levels = c(0, 1), labels = c("No", "Yes"))
df$death_event <- factor(df$death_event, levels = c(0, 1), labels = c("Survived", "Died"))

table(df$death_event)
prop.table(table(df$death_event))

num_vars <- df |>
  select(where(is.numeric))

cor(num_vars)

ggplot(df, aes(x = death_event, fill = death_event)) +
  geom_bar() +
  labs(title = "Death Event Distribution", x = "Outcome", y = "Count") +
  theme_minimal()

ggplot(df, aes(x = death_event, y = age, fill = death_event)) +
  geom_boxplot() +
  theme_minimal()

ggplot(df, aes(x = death_event, y = ejection_fraction, fill = death_event)) +
  geom_boxplot() +
  theme_minimal()

ggplot(df, aes(x = death_event, y = serum_creatinine, fill = death_event)) +
  geom_boxplot() +
  theme_minimal()

ggplot(df, aes(x = death_event, y = serum_sodium, fill = death_event)) +
  geom_boxplot() +
  theme_minimal()

ggplot(df, aes(x = death_event, y = platelets, fill = death_event)) +
  geom_boxplot() +
  theme_minimal()

ggplot(df, aes(x = age, fill = death_event)) +
  geom_histogram(bins = 20, alpha = 0.6, position = "identity") +
  theme_minimal()

ggplot(df, aes(x = ejection_fraction, fill = death_event)) +
  geom_histogram(bins = 20, alpha = 0.6, position = "identity") +
  theme_minimal()

ggplot(df, aes(x = serum_creatinine, fill = death_event)) +
  geom_histogram(bins = 20, alpha = 0.6, position = "identity") +
  theme_minimal()

set.seed(123)
train_id <- createDataPartition(df$death_event, p = 0.8, list = FALSE)
train <- df[train_id, ]
test <- df[-train_id, ]

ctrl <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

fit_logit <- train(
  death_event ~ .,
  data = train,
  method = "glm",
  family = binomial,
  metric = "ROC",
  trControl = ctrl
)

fit_knn <- train(
  death_event ~ .,
  data = train,
  method = "knn",
  metric = "ROC",
  trControl = ctrl,
  preProcess = c("center", "scale"),
  tuneLength = 10
)

fit_tree <- train(
  death_event ~ .,
  data = train,
  method = "rpart",
  metric = "ROC",
  trControl = ctrl,
  tuneLength = 10
)

fit_rf <- train(
  death_event ~ .,
  data = train,
  method = "rf",
  metric = "ROC",
  trControl = ctrl,
  tuneLength = 10
)

fit_gbm <- train(
  death_event ~ .,
  data = train,
  method = "gbm",
  metric = "ROC",
  trControl = ctrl,
  verbose = FALSE,
  tuneLength = 10
)

fit_logit
fit_knn
fit_tree
fit_rf
fit_gbm

pred_prob_logit <- predict(fit_logit, newdata = test, type = "prob")[, "Died"]
pred_prob_knn <- predict(fit_knn, newdata = test, type = "prob")[, "Died"]
pred_prob_tree <- predict(fit_tree, newdata = test, type = "prob")[, "Died"]
pred_prob_rf <- predict(fit_rf, newdata = test, type = "prob")[, "Died"]
pred_prob_gbm <- predict(fit_gbm, newdata = test, type = "prob")[, "Died"]

pred_class_logit <- predict(fit_logit, newdata = test)
pred_class_knn <- predict(fit_knn, newdata = test)
pred_class_tree <- predict(fit_tree, newdata = test)
pred_class_rf <- predict(fit_rf, newdata = test)
pred_class_gbm <- predict(fit_gbm, newdata = test)

cm_logit <- confusionMatrix(pred_class_logit, test$death_event, positive = "Died")
cm_knn <- confusionMatrix(pred_class_knn, test$death_event, positive = "Died")
cm_tree <- confusionMatrix(pred_class_tree, test$death_event, positive = "Died")
cm_rf <- confusionMatrix(pred_class_rf, test$death_event, positive = "Died")
cm_gbm <- confusionMatrix(pred_class_gbm, test$death_event, positive = "Died")

roc_logit <- roc(response = test$death_event, predictor = pred_prob_logit, levels = c("Survived", "Died"))
roc_knn <- roc(response = test$death_event, predictor = pred_prob_knn, levels = c("Survived", "Died"))
roc_tree <- roc(response = test$death_event, predictor = pred_prob_tree, levels = c("Survived", "Died"))
roc_rf <- roc(response = test$death_event, predictor = pred_prob_rf, levels = c("Survived", "Died"))
roc_gbm <- roc(response = test$death_event, predictor = pred_prob_gbm, levels = c("Survived", "Died"))

results <- data.frame(
  Model = c("Logistic Regression", "KNN", "Decision Tree", "Random Forest", "Gradient Boosting"),
  Accuracy = c(
    cm_logit$overall["Accuracy"],
    cm_knn$overall["Accuracy"],
    cm_tree$overall["Accuracy"],
    cm_rf$overall["Accuracy"],
    cm_gbm$overall["Accuracy"]
  ),
  Sensitivity = c(
    cm_logit$byClass["Sensitivity"],
    cm_knn$byClass["Sensitivity"],
    cm_tree$byClass["Sensitivity"],
    cm_rf$byClass["Sensitivity"],
    cm_gbm$byClass["Sensitivity"]
  ),
  Specificity = c(
    cm_logit$byClass["Specificity"],
    cm_knn$byClass["Specificity"],
    cm_tree$byClass["Specificity"],
    cm_rf$byClass["Specificity"],
    cm_gbm$byClass["Specificity"]
  ),
  AUC = c(
    auc(roc_logit),
    auc(roc_knn),
    auc(roc_tree),
    auc(roc_rf),
    auc(roc_gbm)
  )
)

print(results)

plot(roc_logit, col = "black", lwd = 2, main = "ROC Curves for All Models")
lines(roc_knn, col = "blue", lwd = 2)
lines(roc_tree, col = "red", lwd = 2)
lines(roc_rf, col = "green", lwd = 2)
lines(roc_gbm, col = "purple", lwd = 2)
legend(
  "bottomright",
  legend = c(
    paste0("Logistic Regression AUC = ", round(auc(roc_logit), 3)),
    paste0("KNN AUC = ", round(auc(roc_knn), 3)),
    paste0("Decision Tree AUC = ", round(auc(roc_tree), 3)),
    paste0("Random Forest AUC = ", round(auc(roc_rf), 3)),
    paste0("Gradient Boosting AUC = ", round(auc(roc_gbm), 3))
  ),
  col = c("black", "blue", "red", "green", "purple"),
  lwd = 2,
  cex = 0.8
)

varImp(fit_logit)
varImp(fit_tree)
varImp(fit_rf)
varImp(fit_gbm)

plot(varImp(fit_rf), top = 10, main = "Random Forest Variable Importance")
plot(varImp(fit_gbm), top = 10, main = "Gradient Boosting Variable Importance")

rpart.plot(fit_tree$finalModel)

results |>
  arrange(desc(AUC))

