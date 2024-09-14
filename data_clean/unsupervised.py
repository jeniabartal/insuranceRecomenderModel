import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from mlxtend.frequent_patterns import apriori, association_rules
import matplotlib.pyplot as plt

print('Loading data...')
# Load data from CSV
df = pd.read_csv('../data/merakezHaim.csv')
print("Data loaded.")

# Define binary columns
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

# Ensure that only binary columns are used for association rule mining
binary_df = df[binary_columns]

# Create long_df for user-item interactions
# Assuming 'person_id' is the user identifier
long_df = pd.melt(df, id_vars=['person_id'], value_vars=binary_columns,
                  var_name='item_id', value_name='value')

# Filter long_df to only include interactions where value is 1
long_df = long_df[long_df['value'] == 1]

# Prepare data for K-Means clustering
# Scale the data
scaler = StandardScaler()
scaled_df = scaler.fit_transform(df)

# Determine the optimal number of clusters using the Elbow method
inertia = []
range_n_clusters = range(2, 11)
for n_clusters in range_n_clusters:
    kmeans = KMeans(n_clusters=n_clusters, random_state=1146)
    kmeans.fit(scaled_df)
    inertia.append(kmeans.inertia_)

# Plot the Elbow method
plt.figure(figsize=(8, 6))
plt.plot(range_n_clusters, inertia, marker='o')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal Number of Clusters')
plt.show()

# Apply K-Means clustering with the optimal number of clusters (e.g., 5)
optimal_clusters = 6
kmeans = KMeans(n_clusters=optimal_clusters, random_state=1146)
df['cluster'] = kmeans.fit_predict(scaled_df)

# Calculate the Silhouette Score
silhouette_avg = silhouette_score(scaled_df, df['cluster'])
print(f"Silhouette Score: {silhouette_avg}")

# Association Rule Mining
# Use the binary_df for association rule mining
frequent_itemsets = apriori(binary_df, min_support=0.1, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)

# Print association rules
print("\nAssociation Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence']])

# Hybrid Recommendation Function
def hybrid_recommend(user_id, top_n=5):
    # Find the cluster for the given user
    user_cluster = df.loc[df['person_id'] == user_id, 'cluster'].values[0]

    # Get items from the same cluster
    cluster_items = df[df['cluster'] == user_cluster][binary_columns].sum().sort_values(ascending=False)
    top_recommendations = cluster_items.index[:top_n].tolist()

    # Association Rules Recommendations
    ar_recommendations = set()
    user_items = set(long_df[long_df['person_id'] == user_id]['item_id'])
    for _, row in rules.iterrows():
        if row['antecedents'].issubset(user_items):
            ar_recommendations.update(row['consequents'])

    # Combine recommendations
    hybrid_recommendations = set(top_recommendations) | ar_recommendations
    return hybrid_recommendations

# Example hybrid recommendation for a specific user
user_id = 102  # Change this to a valid person_id from your dataset
print(f"\nHybrid Recommendations for user {user_id}: {hybrid_recommend(user_id)}")
