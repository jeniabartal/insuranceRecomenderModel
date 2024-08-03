#######################################################################
### Task2 - Q1a - binary classification
### Itamar Glick
### Jenya Bartal

import pandas as pd
import warnings
from sklearn.exceptions import ConvergenceWarning
# Filter out SVC convergence warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from xgboost import XGBClassifier


# Making sure all the columns are shown when printing
pd.set_option('display.max_columns', None)
## Load the Churn_Modelling.csv into data frame
churn_df = pd.read_csv("Churn_Modelling.csv")
churn_features = pd.read_csv("churn_modeling_features-normalized.csv")
churn_target = pd.read_csv("churn_modeling_target.csv")



X_train, X_test, y_train, y_test = train_test_split(churn_features, churn_target.values.ravel(), test_size=0.2, random_state=1146)


#
# Q1a-a CLF
# 1: Build the decision tree - Overfitting
print("Q1a - binary")
overfit_model = DecisionTreeClassifier(max_depth=None, min_samples_split=2)
overfit_model.fit(X_train, y_train)

# 2: Build the decision tree - Underfitting
underfit_model = DecisionTreeClassifier(max_depth=1)
underfit_model.fit(X_train, y_train)

# 3: Evaluate the decision trees
y_pred_overfit = overfit_model.predict(X_test)
y_train_pred_overfit = overfit_model.predict(X_train)
accuracy_overfit_test = accuracy_score(y_test, y_pred_overfit)
accuracy_overfit_train = accuracy_score(y_train, y_train_pred_overfit)
print(f"Overfitting Model Accuracy  (train set): {accuracy_overfit_train}")
print(f"Overfitting Model Accuracy (test set): {accuracy_overfit_test}")

y_pred_underfit = underfit_model.predict(X_test)
y_train_pred_underfit = underfit_model.predict(X_train)
accuracy_underfit_test = accuracy_score(y_test, y_pred_underfit)
accuracy_underfit_train = accuracy_score(y_train, y_train_pred_underfit)
print(f"Underfitting Model Accuracy (train set): {accuracy_underfit_train}")
print(f"Underfitting Model Accuracy (test set): {accuracy_underfit_test}")

# 4: Visualize the decision trees
plot_tree(overfit_model)
plt.title("Overfitting Decision Tree")
plt.show()

plot_tree(underfit_model)
plt.title("Underfitting Decision Tree")
plt.show()

# Q1b-a
# Step 1: Define the parameter grid for hyperparameter tuning
print("Q1b - binary")
param_grid = {
    'max_depth': [4,5,6, 8, None],
    'min_samples_split': [2, 3, 4],
    'min_samples_leaf': [5,10,15,20]
}

# Step 2: Perform hyperparameter tuning using GridSearchCV
model = DecisionTreeClassifier(random_state=1146)
grid_search = GridSearchCV(model, param_grid, cv=5)
grid_search.fit(X_train, y_train)

# Step 3: Get the best model and its hyperparameters
best_model = grid_search.best_estimator_
best_params = grid_search.best_params_
print("Best Hyperparameters:", best_params)

# Step 4: Evaluate the best model on the train and test sets
y_pred_train = best_model.predict(X_train)
accuracy_train = accuracy_score(y_train, y_pred_train)
print(f"Train Set Accuracy: {accuracy_train}")

y_pred_test = best_model.predict(X_test)
accuracy_test = accuracy_score(y_test, y_pred_test)
print(f"Test Set Accuracy: {accuracy_test}")

plot_tree(best_model)
plt.title("Best model Decision Tree")
plt.show()

#Q1c-a
print("Q1c - binary")
# Step 1: Determine the strongest predictor feature
strongest_feature = churn_features.columns[best_model.feature_importances_.argmax()]
print("Strongest Predictor Feature:", strongest_feature)

# Function to characterize the rules for each label
def characterize_rules(decision_tree, feature_names, target_labels):
    rules = {}
    tree = decision_tree.tree_

    # Traverse the decision tree
    def traverse(node, depth):
        if tree.feature[node] != -2:
            feature_name = feature_names[tree.feature[node]]
            threshold = tree.threshold[node]

            if feature_name not in rules:
                rules[feature_name] = []

            if tree.children_left[node] != -1:
                condition = f"{feature_name} <= {threshold}"
                child = tree.children_left[node]
            else:
                condition = f"{feature_name} > {threshold}"
                child = tree.children_right[node]

            rules[feature_name].append((condition, depth))
            traverse(child, depth + 1)

    # Start traversing from the root node
    traverse(0, 0)

    # Print the rules for each label
    for label in target_labels:
        print(f"Rules for Label: {label}")
        print("---------")
        for feature_name, conditions in rules.items():
            print(f"Feature: {feature_name}")
            print("Conditions:")
            for condition, depth in conditions:
                print(f"{' ' * (depth * 2)}- {condition}")
            print()
        print("---------")
        print()


# Define the target labels
target_labels = ['False', 'True']

# Characterize the rules for each label
characterize_rules(best_model, churn_features.columns, target_labels)


# Q2-a
print("Q2 - binary")
# Activate and train AdaBoost Classifier
ada_boost = AdaBoostClassifier(random_state=42)

ada_boost_params = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.1, 0.5, 1.0]
}

ada_boost_grid = GridSearchCV(ada_boost, ada_boost_params, cv=5)
ada_boost_grid.fit(X_train, y_train)

ada_boost_best = ada_boost_grid.best_estimator_
ada_best_params = ada_boost_grid.best_params_
ada_boost_train_accuracy = accuracy_score(y_train, ada_boost_best.predict(X_train))
ada_boost_test_accuracy = accuracy_score(y_test, ada_boost_best.predict(X_test))

# Activate and optimize Random Forest Classifier
random_forest = RandomForestClassifier(random_state=42)

random_forest_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10]
}

random_forest_grid = GridSearchCV(random_forest, random_forest_params, cv=5)
random_forest_grid.fit(X_train, y_train)
random_best_params = random_forest_grid.best_params_
random_forest_best = random_forest_grid.best_estimator_
random_forest_train_accuracy = accuracy_score(y_train, random_forest_best.predict(X_train))
random_forest_test_accuracy = accuracy_score(y_test, random_forest_best.predict(X_test))

# Activate and optimize XGBoost Classifier
xgboost = XGBClassifier(random_state=42)

xgboost_params = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.1, 0.5, 1.0],
    'max_depth': [3, 5, 7]
}

xgboost_grid = GridSearchCV(xgboost, xgboost_params, cv=5)
xgboost_grid.fit(X_train, y_train)

xgboost_best_params = xgboost_grid.best_params_
xgboost_best = xgboost_grid.best_estimator_
xgboost_train_accuracy = accuracy_score(y_train, xgboost_best.predict(X_train))
xgboost_test_accuracy = accuracy_score(y_test, xgboost_best.predict(X_test))

# Display accuracy indices
print("Accuracy Indices:")
print("-----------------")
print("AdaBoost - params:", ada_best_params)
print("AdaBoost - Train Accuracy:", ada_boost_train_accuracy)
print("AdaBoost - Test Accuracy:", ada_boost_test_accuracy)
print("-----------------")
print("Random Forest - params:", random_best_params)
print("Random Forest - Train Accuracy:", random_forest_train_accuracy)
print("Random Forest - Test Accuracy:", random_forest_test_accuracy)
print("-----------------")
print("XGBoost - params:", xgboost_best_params)
print("XGBoost - Train Accuracy:", xgboost_train_accuracy)
print("XGBoost - Test Accuracy:", xgboost_test_accuracy)


# Q3-a
print("Q3 - binary")
# SVM with rbf kernel (overfitting)
overfit_svm_rbf = SVC(kernel='rbf', C=1000,gamma=10.0, random_state=1146)
overfit_svm_rbf.fit(X_train, y_train)

overfit_train_accuracy_rbf = accuracy_score(y_train, overfit_svm_rbf.predict(X_train))
overfit_test_accuracy_rbf = accuracy_score(y_test, overfit_svm_rbf.predict(X_test))

print("Accuracy Indices:")
print("-----------------")
print("Overfitting SVM with RBF Kernel- Train Accuracy:", overfit_train_accuracy_rbf)
print("Overfitting SVM with RBF Kernel - Test Accuracy:", overfit_test_accuracy_rbf)
#
# # SVM with linear kernel (underfitting)
underfit_svm_linear = SVC(kernel='linear',C=100, max_iter=500, random_state=1146)
underfit_svm_linear.fit(X_train, y_train)

underfit_train_accuracy_linear = accuracy_score(y_train, underfit_svm_linear.predict(X_train))
underfit_test_accuracy_linear = accuracy_score(y_test, underfit_svm_linear.predict(X_test))

print("-----------------")
print("Underfitting SVM with Linear Kernel - Train Accuracy:", underfit_train_accuracy_linear)
print("Underfitting SVM with Linear Kernel - Test Accuracy:", underfit_test_accuracy_linear)

# SVM with grid search for best hyperparameters
parameters = {'kernel': ['linear', 'rbf'], 'C': [0.1, 1, 10], 'gamma': [0.1, 0.01, 0.001]}
svm_grid = SVC(random_state=1146)
svm_grid_search = GridSearchCV(svm_grid, parameters)
svm_grid_search.fit(X_train, y_train)

best_svm = svm_grid_search.best_estimator_
best_svm_params = svm_grid_search.best_params_
best_train_accuracy = accuracy_score(y_train, best_svm.predict(X_train))
best_test_accuracy = accuracy_score(y_test, best_svm.predict(X_test))


print("-----------------")
print("Best SVM Model - params:", best_svm_params )
print("Best SVM Model - Train Accuracy:", best_train_accuracy)
print("Best SVM Model - Test Accuracy:", best_test_accuracy)


# Q4-a
print("Q4 - binary")
# Gaussian Naive Bayes
gnb = GaussianNB()
gnb.fit(X_train, y_train)

train_accuracy = accuracy_score(y_train, gnb.predict(X_train))
test_accuracy = accuracy_score(y_test, gnb.predict(X_test))

# Display accuracy indices
print("Accuracy Indices:")
print("-----------------")
print("Naive Bayes - Train Accuracy:", train_accuracy)
print("Naive Bayes - Test Accuracy:", test_accuracy)
