## this is the file used
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate
from sklearn.model_selection import train_test_split as sk_train_test_split
from surprise import accuracy
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from mlxtend.frequent_patterns import apriori, association_rules
import numpy as np


def dcg_at_k(r, k):
    """Calculate Discounted Cumulative Gain at K."""
    r = np.asfarray(r)[:k]
    if r.size:
        return np.sum(r / np.log2(np.arange(2, r.size + 2)))
    return 0.


def ndcg_at_k(r, k):
    """Calculate Normalized Discounted Cumulative Gain at K."""
    dcg_max = dcg_at_k(sorted(r, reverse=True), k)
    if not dcg_max:
        return 0.
    return dcg_at_k(r, k) / dcg_max


def average_precision(r):
    """Calculate Average Precision."""
    r = np.asarray(r) != 0
    out = [precision_at_k(r, k + 1) for k in range(r.size) if r[k]]
    if not out:
        return 0.
    return np.mean(out)


def mean_average_precision(rs):
    """Calculate Mean Average Precision."""
    return np.mean([average_precision(r) for r in rs])


def precision_at_k(r, k):
    """Calculate Precision at K."""
    assert k >= 1
    r = np.asarray(r)[:k] != 0
    return np.mean(r)


print('Loading data...')
# Load data from CSV
df = pd.read_csv('../data/merakezHaim.csv')
print("Data loaded.")
# Melt the DataFrame to convert from wide to long format
binary_columns = [
    'life_insurance',
    'disability_from_an_accident',
    'accidental_death',
    'incapacity',
    'occupational_disability_peaceful_completion',
    'nursing',
    'critical_Illness',
    'operations',
    'transplants',
    'medicaments',
    'surgical_replacement',
    'consulting_tests',
    'car_insurance',
    'business_insurance'
]

# Convert 'יש' to 1 and 'אין' to 0
df[binary_columns] = df[binary_columns].replace({'יש': 1, 'אין': 0})

# Convert numerical binary columns to binary (threshold > 0)
for col in binary_columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col] = df[col].apply(lambda x: 1 if x > 0 else 0)

# Melt the DataFrame to convert from wide to long format
long_df = df.melt(id_vars=['person_id'], value_vars=binary_columns, var_name='item_id', value_name='interaction')

# Filter out rows where interaction is 0
long_df = long_df[long_df['interaction'] == 1]

# Rename columns for clarity
long_df.rename(columns={'person_id': 'user_id'}, inplace=True)

# Prepare data for Surprise library
reader = Reader(rating_scale=(0, 1))
data = Dataset.load_from_df(long_df[['user_id', 'item_id', 'interaction']], reader)

# Perform cross-validation
algo = SVD()
cv_results = cross_validate(algo, data, measures=['RMSE', 'MAE'], cv=5, verbose=True)

# Plot RMSE from cross-validation
plt.figure(figsize=(8, 6))
plt.bar(range(1, 6), cv_results['test_rmse'], color='skyblue')
plt.xlabel('Fold')
plt.ylabel('RMSE')
plt.title('Cross-Validation RMSE')
plt.xticks(range(1, 6))
plt.show()

# Calculate average RMSE and MAE
avg_rmse = cv_results['test_rmse'].mean()
avg_mae = cv_results['test_mae'].mean()
print(f"Average RMSE: {avg_rmse}")
print(f"Average MAE: {avg_mae}")

# Split data into train (70%) and test (30%) for additional metrics
train_df, test_df = sk_train_test_split(long_df, test_size=0.3, random_state=42)

# Prepare trainset and testset for Surprise
train_data = Dataset.load_from_df(train_df[['user_id', 'item_id', 'interaction']], reader)
trainset = train_data.build_full_trainset()
testset = Dataset.load_from_df(test_df[['user_id', 'item_id', 'interaction']],
                               reader).build_full_trainset().build_testset()

# Train the model and test on the test set
algo.fit(trainset)
test_predictions = algo.test(testset)

# Extract true and predicted interactions
y_true = [pred.r_ui for pred in test_predictions]
y_pred = [pred.est > 0.5 for pred in test_predictions]  # Convert predicted scores to binary

# Calculate precision, recall, and F1-score
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')

# Calculate NDCG and MAP
k = 5  # You can change this to the desired number of top recommendations
user_est_true = {}
for pred in test_predictions:
    user_est_true.setdefault(pred.uid, []).append((pred.est, pred.r_ui))

ndcg_scores = []
map_scores = []
for uid, user_ratings in user_est_true.items():
    user_ratings.sort(key=lambda x: x[0], reverse=True)
    r = np.array([true_r for (_, true_r) in user_ratings])
    ndcg_scores.append(ndcg_at_k(r, k))
    map_scores.append(r)

mean_ndcg = np.mean(ndcg_scores)
mean_map = mean_average_precision(map_scores)

# Print metrics
print(f"Test RMSE: {accuracy.rmse(test_predictions, verbose=False)}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1 Score: {f1}")
print(f"NDCG: {mean_ndcg}")
print(f"MAP: {mean_map}")

# Association Rule Mining
# Use the original binary columns for association rule mining
frequent_itemsets = apriori(df[binary_columns], min_support=0.1, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)

# Print association rules
print("\nAssociation Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence']])


# Hybrid Recommendation Function
def hybrid_recommend(user_id, top_n=5):
    # Collaborative Filtering Recommendations
    cf_recommendations = []
    for item in long_df['item_id'].unique():
        pred = algo.predict(user_id, item)
        cf_recommendations.append((item, pred.est))
    cf_recommendations.sort(key=lambda x: x[1], reverse=True)

    # Select top N collaborative filtering recommendations
    top_cf_recommendations = [item for item, _ in cf_recommendations[:top_n]]

    # Association Rules Recommendations
    ar_recommendations = set()
    user_items = set(long_df[long_df['user_id'] == user_id]['item_id'])
    for _, row in rules.iterrows():
        if row['antecedents'].issubset(user_items):
            ar_recommendations.update(row['consequents'])

    # Combine recommendations
    hybrid_recommendations = list(top_cf_recommendations)
    for item in ar_recommendations:
        if len(hybrid_recommendations) >= top_n:
            break
        if item not in hybrid_recommendations:
            hybrid_recommendations.append(item)

    return hybrid_recommendations[:top_n]

# Example hybrid recommendation for a specific user
print("Example hybrid recommendation for a specific user")
user_id = 123  # Change this to a valid user_id from your dataset
print(f"\nHybrid Recommendations for user {user_id}: {hybrid_recommend(user_id)}")
