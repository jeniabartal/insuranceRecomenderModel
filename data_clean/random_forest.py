import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import glob


files = glob.glob('../data/supervised/*.csv')
print(files)
dataframes = []
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
for file in files:
    dataframes.append(pd.read_csv(file))

# List of person_ids to remove
ids_to_remove = [102]  # Replace with the actual IDs you want to remove

# Initialize an empty list to store modified DataFrames
removed_rows_list = []

# Iterate over each DataFrame in the list
for i, df in enumerate(dataframes):
    # Select rows with the specified person_ids to be removed
    removed_rows = df[df['person_id'].isin(ids_to_remove)]
    # Append these rows to the removed_rows_list
    removed_rows_list.append(removed_rows)
    # Remove these rows from the original DataFrame
    dataframes[i] = df[~df['person_id'].isin(ids_to_remove)]

# Concatenate all removed rows into a single DataFrame
final_test_df = pd.concat(removed_rows_list, ignore_index=True)

# Display the resulting DataFrame
# print(final_test_df)




# Initialize the Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)


def prepare_onehot(df):
    # Identify categorical columns
    categorical_columns = df.select_dtypes(include=['object']).columns.tolist()

    # Initialize and fit the encoder
    encoder = OneHotEncoder(sparse_output=False)
    encoded_data = encoder.fit_transform(df[categorical_columns])

    # Create a new dataframe with encoded columns
    encoded_df = pd.DataFrame(encoded_data, columns=encoder.get_feature_names_out(categorical_columns))

    # Concatenate with original numeric columns
    final_df = pd.concat([df.select_dtypes(exclude=['object']), encoded_df], axis=1)

    return final_df


# Function to prepare a single dataframe
def prepare_dataframe(df, target_column):
    if target_column not in df.columns:
        return None, None

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Handle categorical variables
    X = prepare_onehot(X)

    # Impute missing values
    imputer = SimpleImputer(strategy='mean')
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    return X, y


# Train the model in batches
for i, df in enumerate(dataframes):
    print(f"Processing dataframe {i + 1}")

    # Identify the target column (you might need to adjust this logic)
    target_column = 'product' if 'product' in df.columns else None

    if target_column is None:
        print(f"Skipping dataframe {i + 1} - no target column found")
        continue

    X, y = prepare_dataframe(df, target_column)

    if X is None or y is None:
        print(f"Skipping dataframe {i + 1} - preparation failed")
        continue

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Partial fit (for online learning)
    rf_model.fit(X_train, y_train)

    # Evaluate on this batch
    y_pred = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"Batch {i + 1} - Accuracy: {accuracy:.4f}, F1 Score: {f1:.4f}")
    print(classification_report(y_test, y_pred))
    print("\n")

# Final evaluation (optional, if you have a separate test set)

X_final, y_final = prepare_dataframe(final_test_df, 'product')
y_final_pred = rf_model.predict(X_final)
final_accuracy = accuracy_score(y_final, y_final_pred)
final_f1 = f1_score(y_final, y_final_pred, average='weighted')

print("Final Model Performance:")
print(f"Accuracy: {final_accuracy:.4f}, F1 Score: {final_f1:.4f}")
print(classification_report(y_final, y_final_pred))

# Feature Importance
feature_importance = pd.DataFrame({'feature': X.columns, 'importance': rf_model.feature_importances_})
feature_importance = feature_importance.sort_values('importance', ascending=False)
print(feature_importance)

# Select data for a specific person_id
specific_person_id = 102  # Replace with the actual ID you want to predict
specific_data = final_test_df[final_test_df['person_id'] == specific_person_id]

# Drop non-feature columns (e.g., 'person_id' and target column)
X_specific = specific_data.drop(columns=['person_id', 'product'])

# Ensure preprocessing steps are applied (e.g., one-hot encoding, imputation)
X_specific_prepared = prepare_onehot(X_specific)
imputer = SimpleImputer(strategy='mean')
X_specific_prepared = pd.DataFrame(imputer.fit_transform(X_specific_prepared), columns=X_specific_prepared.columns)

# Run prediction
y_specific_pred = rf_model.predict(X_specific_prepared)

# Output prediction
print(f"Predictions for person_id {specific_person_id}: {y_specific_pred}")
