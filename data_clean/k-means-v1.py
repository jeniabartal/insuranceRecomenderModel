import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv('../data/merakezHaim.csv')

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

# Remove identifier columns
df.drop(columns=['person_id', 'household_id'], inplace=True)

# Handle NaN values: fill NaNs with a default value (e.g., 0 for numeric columns)
df['total_premia_person'] = df['total_premia_person'].fillna(df['total_premia_person'].median())
df['accumulation'] = df['accumulation'].fillna(df['accumulation'].median())
df['total_family_premia'] = df['total_family_premia'].fillna(df['total_family_premia'].median())

# Convert binary columns to 0 and 1
df[binary_columns] = df[binary_columns].applymap(lambda x: 1 if x == 'יש' else 0)
for col in binary_columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col] = df[col].apply(lambda x: 1 if x > 0 else 0)
# Select numeric columns for normalization
numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns
all_columns = numeric_columns + binary_columns
# Normalize numeric columns
scaler = StandardScaler()
df[numeric_columns] = scaler.fit_transform(df[all_columns])

# Define the parameter grid for GridSearchCV
param_grid = {
    'n_clusters': [3, 4, 5, 6],
    'init': ['k-means++', 'random'],
    'n_init': [10, 20],
    'max_iter': [300, 500]
}

# Initialize KMeans model
kmeans = KMeans(random_state=1146)

# Perform GridSearchCV to find the best parameters
grid_search = GridSearchCV(kmeans, param_grid, cv=3, scoring='neg_mean_squared_error')
grid_search.fit(df[numeric_columns])

# Retrieve the best model and parameters
best_kmeans = grid_search.best_estimator_
print(f"Best Parameters: {grid_search.best_params_}")

# Assign clusters using the best model
df['cluster'] = best_kmeans.predict(df[numeric_columns])

# Calculate silhouette score
silhouette_avg = silhouette_score(df[numeric_columns], df['cluster'])
print(f'Silhouette Score: {silhouette_avg}')

# Calculate Davies-Bouldin Index
davies_bouldin_avg = davies_bouldin_score(df[numeric_columns], df['cluster'])
print(f'Davies-Bouldin Index: {davies_bouldin_avg}')

# Calculate Calinski-Harabasz Index
calinski_harabasz_avg = calinski_harabasz_score(df[numeric_columns], df['cluster'])
print(f'Calinski-Harabasz Index: {calinski_harabasz_avg}')

# Plot the clusters
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='age', y='total_premia_person', hue='cluster', palette='viridis')
plt.title('Clusters by Age and Total Premia Person')
plt.show()

# Recommendation function for top 5 products
def recommend_top_products(index, num_recommendations=5):
    cluster_label = df.loc[index, 'cluster']
    cluster_data = df[df['cluster'] == cluster_label]
    # Sum up the number of products in each category for the cluster
    product_counts = cluster_data[binary_columns].sum().sort_values(ascending=False)
    # Recommend the top 5 most common products
    recommended_products = product_counts.head(num_recommendations).index.tolist()
    return recommended_products

# Example of using the recommendation function
example_index = 16  # Change this to the index of the data point you want recommendations for
recommended_products = recommend_top_products(example_index)
print(f"Top 5 recommended products for index {example_index}: {recommended_products}")
print(df.head())
