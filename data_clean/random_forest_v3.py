import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import glob

files = glob.glob('../data/supervised/*.csv')
print(files)
dataframes_dict = {}
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
for file in files:
    key = file.split('/')[-1]
    dataframes_dict[key] = pd.read_csv(file)

# Initialize dictionaries to store models, encoders, scalers, feature names, and person rows
models_dict = {}
label_encoders_dict = {}
scalers_dict = {}
feature_names_dict = {}
person_rows_dict = {}

# Preprocess each dataframe in the dictionary
for key, df in dataframes_dict.items():
    # Print column names for debugging purposes
    print(f"Columns in {key}: {df.columns.tolist()}")

    # Check if 'product' column exists
    if 'product' not in df.columns:
        print(f"Error: 'product' column not found in {key}. Skipping this dataframe.")
        continue

    # Check unique values in 'product' before encoding
    print(f"Unique product before encoding in {key}: {df['product'].unique()}")

    # Encode categorical variables for the target column
    label_encoder = LabelEncoder()
    df['product'] = label_encoder.fit_transform(df['product'])

    # Check unique values in 'product' after encoding
    print(f"Unique product after encoding in {key}: {df['product'].unique()}")

    # Store the label encoder for future use
    label_encoders_dict[key] = label_encoder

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

    # Ensure y is of integer type
    y = y.astype(int)

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train Random Forest model
    model = RandomForestClassifier(random_state=42)

    try:
        model.fit(X_train, y_train)
        print(f"Model trained successfully for {key}.")

        # Store the trained model
        models_dict[key] = model

        # Evaluate the model
        y_pred = model.predict(X_test)

        print("Classification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        print("Accuracy Score:", accuracy_score(y_test, y_pred))

        # Plot confusion matrix
        plt.figure(figsize=(10, 7))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix for {key}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()

    except ValueError as e:
        print(f"Error during model training for {key}: {e}")

# Aggregate predictions for all rows with person_id 102 from each dataframe's test set using stored person rows
aggregated_predictions = []

for key, df in dataframes_dict.items():
    if key not in models_dict:
        continue  # Skip if no model was trained for this dataframe

    person_rows = df[df['person_id'] == 102]

    if not person_rows.empty:
        for _, person_row in person_rows.iterrows():
            person_row_df = pd.DataFrame(
                [person_row.drop(labels=['person_id', 'household_id', 'product'], errors='ignore')])

            # Align features with those used during training by adding missing columns with default values (e.g., 0)
            missing_features = set(feature_names_dict[key]) - set(person_row_df.columns)

            for feature in missing_features:
                person_row_df[feature] = 0

            # Reorder columns to match training order
            person_row_df = person_row_df[feature_names_dict[key]]

            if scalers_dict[key] is not None:
                existing_numerical_cols_in_person_row_df = [col for col in numerical_cols if
                                                            col in person_row_df.columns]
                person_row_df[existing_numerical_cols_in_person_row_df] = scalers_dict[key].transform(
                    person_row_df[existing_numerical_cols_in_person_row_df])

            # Make prediction with the corresponding model
            prediction = models_dict[key].predict(person_row_df)

            # Decode the prediction back to original labels and store it
            aggregated_predictions.append(label_encoders_dict[key].inverse_transform(prediction)[0])

# Aggregate recommendations (e.g., by majority voting or frequency)
recommendation_counts = Counter(aggregated_predictions)
top_5_recommendations = recommendation_counts.most_common(5)

print("Top 5 Product Recommendations for person_id 102:")
for product, count in top_5_recommendations:
    print(f"Product: {product}, Count: {count}")
