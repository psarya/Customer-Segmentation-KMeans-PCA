## Customer Cluster Interpretation

The K-Means clustering algorithm was applied to the Wholesale Customers dataset using six standardized spending features.

The elbow method and silhouette analysis were used to evaluate different numbers of clusters. Among the tested configurations, K = 3 achieved the highest silhouette score of approximately 0.5483.

The final model divided the 440 customers into three groups.

### Cluster 0: Grocery and Dairy-Focused Customers

**Number of customers: 45**

Customers in this cluster demonstrated relatively high average spending on groceries (28,656.09), milk products (19,386.42), and detergents and paper products (13,327.80).

These spending patterns suggest a customer segment with substantial purchasing activity in grocery, dairy, and cleaning-product categories.

### Cluster 1: Moderate-Spending Customers

**Number of customers: 393**

This was the largest customer segment, representing approximately 89.3% of the dataset.

Customers in this cluster demonstrated comparatively moderate spending across most product categories.

Fresh products recorded the highest average spending (12,062.91), followed by groceries (5,534.97) and milk products (4,115.10).

This segment represents the majority of customers with comparatively modest purchasing patterns.

### Cluster 2: Extreme High-Spending Customers

**Number of customers: 2**

The third cluster contained only two customers with unusually high spending in several categories.

Their average spending was particularly high for frozen products (48,701.50), fresh products (34,782.00), milk products (30,367.00), and delicatessen products (26,776.00).

These observations suggest that the cluster may represent extreme spending patterns rather than a broad customer segment.

### Cluster Distribution Analysis

Although K = 3 achieved the highest silhouette score among the tested configurations, the resulting clusters were highly imbalanced.

Cluster 1 contained most customers, while Cluster 2 contained only two observations.

This indicates that unusually high-spending customers may have influenced the clustering process.

Further experimentation with outlier handling, alternative scaling methods, and different cluster counts could help determine whether a more balanced and meaningful segmentation is possible.

### Principal Component Analysis

PCA was applied to reduce the original six standardized spending features into two and three principal components for visualization.

The first two principal components explained approximately 72.46% of the total variance.

The first three components explained approximately 84.79%.

These results demonstrate that PCA retained a substantial proportion of the dataset's variance while reducing its dimensionality.

The original six-dimensional standardized data was used for K-Means clustering, while PCA was used to visualize the resulting customer groups.


## Results and Visualizations

### 1. Elbow Method

The elbow method shows how inertia changes as the number of clusters increases.

![Elbow Method](results/elbow_method.png)

### 2. Silhouette Score Analysis

The silhouette analysis identified K = 3 as the best-performing configuration among those tested, with a score of 0.5483.

![Silhouette Scores](results/silhouette_scores.png)

### 3. 2D PCA Cluster Visualization

The first two principal components explain 72.46% of the total variance.

![2D PCA Clusters](results/pca_2d_clusters.png)

### 4. 3D PCA Cluster Visualization

The first three principal components explain 84.79% of the total variance.

![3D PCA Clusters](results/pca_3d_clusters.png)


### Conclusion

The experiment demonstrated how K-Means clustering can identify differences in customer purchasing behaviour without predefined class labels.

Three clusters were identified, representing grocery and dairy-focused customers, moderate-spending customers, and two unusually high-spending observations.

The analysis also highlighted the importance of examining cluster sizes and interpreting results beyond numerical evaluation metrics.

Although the silhouette score favoured three clusters, additional investigation would be useful before treating these groups as reliable customer segments for business decisions.


## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/psarya/Customer-Segmentation-KMeans-PCA.git
```

### 2. Open the Project Folder

```bash
cd Customer-Segmentation-KMeans-PCA
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python main.py
```