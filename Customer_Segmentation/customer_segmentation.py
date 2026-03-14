import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os

# Create plots directory if it doesn't exist
os.makedirs('plots', exist_ok=True)

# ==========================================
# Step 1: Data Loading
# ==========================================
print("--- Step 1: Data Loading ---")
df = pd.read_csv('Mall_Customers.csv')
print("\nDataset Head:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nDataset Info:")
df.info()
print("\nDataset Describe:")
print(df.describe())

# ==========================================
# Step 2: Exploratory Data Analysis (EDA)
# ==========================================
print("\n--- Step 2: Data Exploration (EDA) ---")

# Distribution of Age
plt.figure()
sns.histplot(df['Age'], kde=True, bins=20, color='blue')
plt.title('Distribution of Age')
plt.savefig('plots/age_distribution.png')
plt.close()

# Distribution of Income
plt.figure()
sns.histplot(df['Annual Income (k$)'], kde=True, bins=20, color='green')
plt.title('Distribution of Annual Income (k$)')
plt.savefig('plots/income_distribution.png')
plt.close()

# Distribution of Spending Score
plt.figure()
sns.histplot(df['Spending Score (1-100)'], kde=True, bins=20, color='orange')
plt.title('Distribution of Spending Score (1-100)')
plt.savefig('plots/spending_distribution.png')
plt.close()

# Correlation Heatmap
plt.figure()
# Select only numeric columns for correlation (drop CustomerID as it has no analytical value)
numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['CustomerID'], errors='ignore')
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.savefig('plots/correlation_heatmap.png')
plt.close()

# Pair plot
# Highlight gender to see if it plays a big role in distribution visually
sns.pairplot(df.drop(columns=['CustomerID'], errors='ignore'), hue='Gender', diag_kind='kde')
plt.savefig('plots/pair_plot.png')
plt.close()

print("EDA plots successfully saved in the 'plots/' directory.")

# ==========================================
# Step 3: Data Preprocessing
# ==========================================
print("\n--- Step 3: Data Preprocessing ---")
# Check missing values
print("Missing values in dataset:")
print(df.isnull().sum())

# Select relevant features for clustering
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# Normalize the data using StandardScaler
# EXPLANATION: Scaling is necessary because K-Means uses distance-based metrics (like Euclidean distance). 
# If features have different numeric scales (e.g., Income in thousands vs Age in tens), 
# K-Means will be unfairly biased towards the feature with the larger variance (Income).
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Data scaling complete. Selected Features:", features)

# ==========================================
# Step 4: Finding Optimal Number of Clusters
# ==========================================
print("\n--- Step 4: Finding the Optimal Number of Clusters (Elbow Method) ---")
wcss = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(K_range, wcss, marker='o', linestyle='--', color='teal')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Within-Cluster Sum of Squares)')
plt.title('Elbow Method For Optimal K')
plt.xticks(K_range)
plt.grid(True)
plt.savefig('plots/elbow_method.png')
plt.close()
print("Elbow curve saved in 'plots/elbow_method.png'.")
print("From the plot, the 'elbow' point indicates optimal K is around 5 or 6.")

# ==========================================
# Step 5: Apply K-Means Clustering
# ==========================================
optimal_k = 5
print(f"\n--- Step 5: Apply K-Means Clustering (K={optimal_k}) ---")

kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# Add cluster labels to the original dataframe
df['Cluster'] = cluster_labels
print("K-Means training completed. Cluster centers (scaled):")
print(kmeans.cluster_centers_)

# Output Silhouette Score (Bonus)
sil_score = silhouette_score(X_scaled, cluster_labels)
print(f"Silhouette Score for K={optimal_k}: {sil_score:.4f} (Closer to 1 means better clustering)")

# ==========================================
# Step 6: Dimensionality Reduction with PCA
# ==========================================
print("\n--- Step 6: Dimensionality Reduction with PCA ---")
# EXPLANATION: PCA (Principal Component Analysis) is useful for visualization because 
# it reduces the 3D data (Age, Income, Spending) down to 2 dimensions (Principal Components) 
# while preserving as much data variance as possible. This allows us to plot the 
# high-dimensional clusters on a traditional 2D scatter plot.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Add PCA components to the DataFrame for plotting
df['PC1'] = X_pca[:, 0]
df['PC2'] = X_pca[:, 1]
print(f"Explained Variance Ratio by the 2 Principal Components: {pca.explained_variance_ratio_}")
print(f"Total Variance Explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")

# Transform centroids using PCA
centroids_pca = pca.transform(kmeans.cluster_centers_)

# ==========================================
# Step 7: Visualization of Clusters
# ==========================================
print("\n--- Step 7: Visualization of Clusters ---")
plt.figure(figsize=(10, 8))
colors = ['red', 'blue', 'green', 'purple', 'orange']
labels = ['Cluster 0', 'Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4']

for i in range(optimal_k):
    # Scatter plot for each distinct cluster
    cluster_points = df[df['Cluster'] == i]
    plt.scatter(cluster_points['PC1'], cluster_points['PC2'], 
                s=50, c=colors[i], label=labels[i], alpha=0.7)

# Plot the computed cluster centroids
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
            s=250, c='black', marker='X', label='Centroids')

plt.title('Customer Segments using K-Means and PCA', fontsize=14)
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)', fontsize=12)
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)', fontsize=12)
plt.legend()
plt.grid(True)
plt.savefig('plots/pca_clusters.png', bbox_inches='tight')
plt.close()
print("Cluster visualization successfully saved in 'plots/pca_clusters.png'.")

# ==========================================
# Step 8: Interpretation of Clusters
# ==========================================
print("\n--- Step 8: Interpretation of Clusters ---")
# To analyze, compute the mean of original unscaled features grouped by cluster
cluster_means = df.groupby('Cluster')[features].mean()
print("Mean feature values per cluster:")
print(cluster_means)
print("\nBased on typical customer clustering results for this dataset, we can interpret:")
print("- Fast spenders / Target (High Income, High Spending Score)")
print("- Careful spenders (High Income, Low Spending Score)")
print("- Sensible / Average spenders (Moderate Income, Moderate Spending Score)")
print("- Careless spenders (Low Income, High Spending Score)")
print("- Frugal spenders (Low Income, Low Spending Score)")
