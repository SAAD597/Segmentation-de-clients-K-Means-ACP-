# Customer Segmentation Machine Learning Project Report

## 1. Project Overview
This project applies Unsupervised Machine Learning techniques to segment customers of a mall based on their purchasing behavior. By identifying distinct customer groups, the mall can tailor its marketing strategies, optimize its services, and ultimately increase revenue and customer satisfaction.

**Dataset Used:** Mall Customer Segmentation Dataset
**Key Features:** `Age`, `Annual Income (k$)`, `Spending Score (1-100)`

## 2. Methodology

### 2.1. Exploratory Data Analysis (EDA)
- **Age, Income, and Spending Score** distributions were analyzed to understand the central tendencies of the customers.
- **Correlation Heatmap & Pair Plots** were used to identify any apparent linear relationships between variables. No highly correlated variables were found, confirming the need for clustering to find non-linear groupings.

### 2.2. Preprocessing
Standardization was applied using `StandardScaler`. This is a critical step because K-Means computes the Euclidean distance between data points. Different scales in `Income` (thousands) vs `Age` (tens) would cause K-Means to be inappropriately dominated by Income variance.

### 2.3. Finding the Optimal K (Elbow Method)
The **Elbow Method** consists of running K-Means for various values of K (e.g., 1 to 10) and evaluating the Within-Cluster Sum of Squares (WCSS).
The resulting plot demonstrated a significant "elbow" (bend) at **K = 5**. Consequently, 5 was selected as the optimal number of clusters for this dataset.

### 2.4. K-Means Clustering and PCA (Dimensionality Reduction)
A K-Means model was trained with `n_clusters=5`. A **Silhouette Score** of `0.4166` confirmed a reasonable degree of separation between the clusters.
Because the features lie in 3 dimensions, **Principal Component Analysis (PCA)** was utilized to reduce the data to 2 principal components. These two components retained **77.57%** of the original variance, allowing for a highly informative 2D scatter plot visualization.

## 3. Cluster Interpretation & Business Strategies

Based on the algorithm output, we identified the following 5 customer profiles:

### Cluster 1: Target Customers (High Income, High Spending Score)
- **Profile:** These customers have high purchasing power and continuously spend a lot at the mall. They are the most profitable segment.
- **Marketing Strategy:** Offer premium, VIP, or luxury services and subscriptions. Send personalized notifications for exclusive new high-end arrivals. Create specialized loyalty tiers for them.

### Cluster 2: Careful Spenders (High Income, Low Spending Score)
- **Profile:** These customers have high purchasing power but choose to spend very little.
- **Marketing Strategy:** Since they are likely very selective, they value high quality and necessity. Offer highly targeted, compelling promotions, quality-guaranteed products, or investment-like purchases.

### Cluster 3: Sensible / Average Customers (Moderate Income, Moderate Spending Score)
- **Profile:** This group represents the average customer with moderate income and steady spending behavior. They are the largest and most consistent segment.
- **Marketing Strategy:** Maintain engagement through regular promotional emails, seasonal offers, and standard marketing campaigns without overwhelming them.

### Cluster 4: Careless / Impulse Spenders (Low Income, High Spending Score)
- **Profile:** Typically younger customers who don't earn much but love spending (perhaps trend-followers).
- **Marketing Strategy:** Provide discounts, flash sales, and targeted ads for trendy, affordable items. Capitalize on impulse buying habits but avoid pushing extremely expensive items.

### Cluster 5: Frugal Spenders (Low Income, Low Spending Score)
- **Profile:** Customers who earn less and are highly cautious about spending money.
- **Marketing Strategy:** Focus on essential items, bundle deals, and heavy discounts. They are highly price-sensitive, so budget-friendly marketing works best here.

## 4. Conclusion
Using K-Means Clustering and PCA, we successfully segmented the mall's customer base into 5 actionable groups. The insights derived from these profiles allow for highly targeted, data-driven marketing decisions that can improve resource allocation and maximize the returns of promotional campaigns.
