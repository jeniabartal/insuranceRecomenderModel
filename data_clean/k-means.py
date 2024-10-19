import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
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

# Select numeric columns for normalization
numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns

# Normalize numeric columns
scaler = StandardScaler()
df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

# Run KMeans clustering
kmeans = KMeans(n_clusters=4, random_state=1146)  # Adjust the number of clusters as needed
df['cluster'] = kmeans.fit_predict(df[numeric_columns])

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

# Elbow method to determine the optimal number of clusters
sse = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(df[numeric_columns])
    sse.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), sse, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('SSE')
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
