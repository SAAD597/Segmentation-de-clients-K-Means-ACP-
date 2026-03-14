import nbformat as nbf

nb = nbf.v4.new_notebook()

# Title
text_0 = """# Customer Segmentation Machine Learning Project
## Goal
The ultimate goal of this project is to segment customers into distinct groups based on their purchasing behavior using their Age, Annual Income, and Spending Score. 
We will use **K-Means Clustering** to segment the customers and **Principal Component Analysis (PCA)** to visualize these multi-dimensional segments on a 2D plane.

## Technologies Used
- `pandas` and `numpy`: Data manipulation
- `matplotlib` and `seaborn`: Data visualization (EDA and Clustering outputs)
- `scikit-learn`: Machine Learning (StandardScaler, KMeans, PCA, silhouette_score)"""

code_import = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings('ignore')
%matplotlib inline"""

# Step 1
text_1 = """## Step 1: Data Loading
Load the dataset using pandas and inspect its structure to understand the variables.

**Dataset Variables:**
- `CustomerID`: Unique ID assigned to the customer
- `Gender`: Gender of the customer
- `Age`: Age of the customer
- `Annual Income (k$)`: Annual Income of the customer in thousands of dollars
- `Spending Score (1-100)`: Score assigned by the mall based on customer behavior and spending nature"""

code_1 = """df = pd.read_csv('Mall_Customers.csv')
display(df.head())
print("Shape:", df.shape)
print("\\nInfo:")
df.info()
print("\\nDescribe:")
display(df.describe())"""

# Step 2
text_2 = """## Step 2: Exploratory Data Analysis (EDA)
Explore the data distributions and relationships between features."""

code_2 = """plt.figure(figsize=(15, 5))

# Age Distribution
plt.subplot(1, 3, 1)
sns.histplot(df['Age'], kde=True, color='blue')
plt.title('Distribution of Age')

# Income Distribution
plt.subplot(1, 3, 2)
sns.histplot(df['Annual Income (k$)'], kde=True, color='green')
plt.title('Distribution of Income')

# Spending Score Distribution
plt.subplot(1, 3, 3)
sns.histplot(df['Spending Score (1-100)'], kde=True, color='orange')
plt.title('Distribution of Spending')

plt.tight_layout()
plt.show()

# Heatmap
plt.figure(figsize=(6, 4))
numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['CustomerID'], errors='ignore')
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# Pairplot
sns.pairplot(df.drop(columns=['CustomerID'], errors='ignore'), hue='Gender', diag_kind='kde')
plt.show()"""

# Step 3
text_3 = """## Step 3: Data Preprocessing
Prepare the dataset for clustering.

**Why Scaling?**
K-Means is a distance-based algorithm (it calculates the Euclidean distance between points and centroids). If one feature has a much larger range of values (e.g., Income in thousands) compared to another (e.g., Age in tens), the distance metric will be unfairly dominated by the high-value feature. We use `StandardScaler` to ensure all features contribute equally to the distance calculation."""

code_3 = """# Check missing values
print("Missing values:\\n", df.isnull().sum())

# Select relevant features
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

# Normalize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Data successfully scaled.")"""

# Step 4
text_4 = """## Step 4: Finding the Optimal Number of Clusters
We use the **Elbow Method**. It calculates the Within-Cluster Sum of Squares (WCSS) for multiple values of K. The "elbow" point, where the WCSS drops less significantly, indicates the optimal number of clusters."""

code_4 = """wcss = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, wcss, marker='o', linestyle='--', color='teal')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS')
plt.title('Elbow Method For Optimal K')
plt.xticks(K_range)
plt.grid(True)
plt.show()"""

text_4b = """Based on the elbow curve, the curve bends significantly at K=5 or K=6. We will proceed with K=5, which is a common and meaningful segmentation for this dataset."""

# Step 5
text_5 = """## Step 5: Apply K-Means Clustering
Train the K-Means algorithm using K=5 and add the resulting cluster labels back to our dataset."""

code_5 = """optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

df['Cluster'] = cluster_labels
print("Cluster Centers (scaled):\\n", kmeans.cluster_centers_)

# Bonus: Silhouette Score
sil_score = silhouette_score(X_scaled, cluster_labels)
print(f"\\nSilhouette Score for K={optimal_k}: {sil_score:.4f}")"""

# Step 6
text_6 = """## Step 6: Dimensionality Reduction with PCA
**Why PCA?**
Our clustering was performed on 3 dimensions (Age, Income, Spending). Humans can only visualize up to 3 dimensions, but a 3D plot can be hard to read. PCA reduces our data into 2 Principal Components that capture the maximum variance. This allows us to plot a clean 2D scatter plot while still preserving the underlying distances from the 3D space."""

code_6 = """pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df['PC1'] = X_pca[:, 0]
df['PC2'] = X_pca[:, 1]

print(f"Explained Variance Ratio by the 2 PCs: {pca.explained_variance_ratio_}")
print(f"Total Variance Explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")

centroids_pca = pca.transform(kmeans.cluster_centers_)"""

# Step 7
text_7 = """## Step 7: Visualization of Clusters
Using our PCA components, we plot our 5 distinct clusters and their respective centroids."""

code_7 = """plt.figure(figsize=(10, 8))
colors = ['red', 'blue', 'green', 'purple', 'orange']

for i in range(optimal_k):
    cluster_points = df[df['Cluster'] == i]
    plt.scatter(cluster_points['PC1'], cluster_points['PC2'], 
                s=50, c=colors[i], label=f'Cluster {i}', alpha=0.7)

plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
            s=250, c='black', marker='X', label='Centroids')

plt.title('Customer Segments using K-Means and PCA', fontsize=14)
plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% Variance)')
plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% Variance)')
plt.legend()
plt.grid(True)
plt.show()"""

# Step 8
text_8 = """## Step 8: Interpretation of Clusters
We compute the mean of the original features for each cluster to understand the customer profiles."""

code_8 = """cluster_means = df.groupby('Cluster')[features].mean()
display(cluster_means)"""

text_8b = """### Business Interpretation and Marketing Strategies

By looking at the mean values, we can profile each cluster (Note: Cluster IDs may vary on each run, but the groups remain similar):

1. **High Income, High Spending (Target Customers)**
   - **Profile**: These customers earn a lot and spend a lot. They are the most profitable group.
   - **Marketing Strategy**: Offer premium, VIP, or luxury services. Send personalized notifications for new high-end arrivals. Establish loyalty programs to retain them.

2. **Low Income, High Spending (Careless/Impulse Spenders)**
   - **Profile**: Younger customers who don't earn much but love spending. 
   - **Marketing Strategy**: Provide discounts, flash sales, and targeted ads for trendy/affordable items. Avoid pushing extremely expensive items.

3. **High Income, Low Spending (Careful Spenders)**
   - **Profile**: Customers who have high purchasing power but choose not to spend much.
   - **Marketing Strategy**: They value quality and necessity. Offer highly targeted, value-driven promotions or high-return investment-like purchases.

4. **Low Income, Low Spending (Sensible/Frugal Spenders)**
   - **Profile**: Older demographic who earn less and spend cautiously. 
   - **Marketing Strategy**: Focus on essential items, bundle deals, and heavy discounts. They are price-sensitive.

5. **Moderate Income, Moderate Spending (Average Customers)**
   - **Profile**: The general public. They represent steady, predictable revenue.
   - **Marketing Strategy**: Send regular promotional emails, seasonal offers, and standard marketing campaigns to keep them engaged without overwhelming them."""

# Assemble notebook
nb['cells'] = [
    nbf.v4.new_markdown_cell(text_0),
    nbf.v4.new_code_cell(code_import),
    nbf.v4.new_markdown_cell(text_1),
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_markdown_cell(text_2),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_markdown_cell(text_3),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_markdown_cell(text_4),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_markdown_cell(text_4b),
    nbf.v4.new_markdown_cell(text_5),
    nbf.v4.new_code_cell(code_5),
    nbf.v4.new_markdown_cell(text_6),
    nbf.v4.new_code_cell(code_6),
    nbf.v4.new_markdown_cell(text_7),
    nbf.v4.new_code_cell(code_7),
    nbf.v4.new_markdown_cell(text_8),
    nbf.v4.new_code_cell(code_8),
    nbf.v4.new_markdown_cell(text_8b)
]

with open('Customer_Segmentation.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Customer_Segmentation.ipynb generated successfully!")
