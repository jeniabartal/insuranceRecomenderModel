#### getting top 5 for each model
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import glob
import numpy as np

files = glob.glob('../data/supervised/*.csv')
print(files)
dataframes_dict = {}
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
for file in files:
    key = file.split('/')[-1]
    dataframes_dict[key] = pd.read_csv(file)

id_to_predict = 8

# Initialize dictionaries to store models, encoders, scalers, feature names, and person rows
models_dict = {}
label_encoders_dict = {}
scalers_dict = {}
feature_names_dict = {}
person_rows_dict = {}

# Create a global label encoder for consistency across datasets
global_label_encoder = LabelEncoder()

# Collect all unique product values from all datasets for consistent encoding
all_products = pd.concat([df['product'] for df in dataframes_dict.values()]).unique()
global_label_encoder.fit(all_products)

# Preprocess each dataframe in the dictionary
for key, df in dataframes_dict.items():
    print(f"Unique product before encoding in {key}: {df['product'].unique()}")

    # Encode categorical variables for the target column using global encoder
    df['product'] = global_label_encoder.transform(df['product'])
    print(f"Unique product after encoding in {key}: {df['product'].unique()}")
    label_encoders_dict[key] = global_label_encoder

    # Identify categorical columns and encode them (excluding 'product')
    categorical_cols = df.select_dtypes(include=['object']).columns.difference(['product'])
    for col in categorical_cols:
        if col in df.columns:
            df[col] = LabelEncoder().fit_transform(df[col])

    # Scale numerical features (excluding the target column 'product')
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.difference(
        ['person_id', 'household_id', 'product'])

    scaler = StandardScaler()
    if not numerical_cols.empty:
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
        scalers_dict[key] = scaler
    else:
        scalers_dict[key] = None

    # Drop non-feature columns and store feature names for consistency
    X = df.drop(columns=['person_id', 'household_id', 'product'], errors='ignore')
    feature_names_dict[key] = X.columns.tolist()

    y = df['product']
    y = y.astype(int)

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Add dummy samples for missing classes in training set to avoid class mismatch error
    unique_classes_in_y_train = np.unique(y_train)
    missing_classes_in_y_train = set(global_label_encoder.transform(global_label_encoder.classes_)) - set(
        unique_classes_in_y_train)

    if missing_classes_in_y_train:
        print(f"Adding dummy samples for missing classes: {missing_classes_in_y_train}")
        for missing_class in missing_classes_in_y_train:
            X_train_dummy_sample = np.zeros((1, X_train.shape[1]))  # Create a dummy sample with zero values
            y_train_dummy_sample = np.array([missing_class])
            X_train = np.vstack([X_train, X_train_dummy_sample])
            y_train = np.hstack([y_train, y_train_dummy_sample])

    # Train XGBoost model
    model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)

    try:
        model.fit(X_train, y_train)
        print(f"Model trained successfully for {key}.")

        models_dict[key] = model

        # Evaluate the model
        y_pred = model.predict(X_test)

        print("Classification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        print("Accuracy Score:", accuracy_score(y_test, y_pred))

        f1_weighted = f1_score(y_test, y_pred, average='weighted')

        print(f"Weighted F1 Score: {f1_weighted}")

        # Plot confusion matrix
        plt.figure(figsize=(10, 7))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix for {key}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

    except ValueError as e:
        print(f"Error during model training for {key}: {e}")

    person_rows = df[df['person_id'] == id_to_predict]

    if not person_rows.empty:
        person_row_index = person_rows.index[0]
        person_row = df.loc[person_row_index].drop(labels=['person_id', 'household_id', 'product'], errors='ignore')

        person_row_df = pd.DataFrame([person_row])

        missing_features = set(feature_names_dict[key]) - set(person_row_df.columns)

        for feature in missing_features:
            person_row_df[feature] = 0

        person_row_df = person_row_df[feature_names_dict[key]]

        if scalers_dict[key] is not None:
            existing_numerical_cols_in_person_row_df = [col for col in numerical_cols if col in person_row_df.columns]
            person_row_df[existing_numerical_cols_in_person_row_df] = scalers_dict[key].transform(
                person_row_df[existing_numerical_cols_in_person_row_df])

        person_rows_dict[key] = person_row_df

# Get top 5 predictions from each model's test set using stored person rows
for key, model in models_dict.items():
    if key in person_rows_dict:
        person_row_df = person_rows_dict[key]

        prediction_probs = model.predict_proba(person_row_df)[0]

        # Get top 5 predicted classes with highest probabilities
        top_5_indices = np.argsort(prediction_probs)[-5:][::-1]

        top_5_predictions_labels_encoded = global_label_encoder.inverse_transform(top_5_indices)

        print(f"\nTop 5 Product Recommendations for {key} and person_id {id_to_predict}:")

        for idx in top_5_indices:
            product_label_encoded = global_label_encoder.inverse_transform([idx])[0]
            probability_score_for_product_label_encoded_idx = prediction_probs[idx]

            print(
                f"Product: {product_label_encoded}, Probability: {probability_score_for_product_label_encoded_idx:.4f}")
