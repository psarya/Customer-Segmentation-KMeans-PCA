# ML Task 3: Unsupervised Learning
# Customer Segmentation Using K-Means and PCA

import pandas as pd

# Load dataset
df = pd.read_csv("data/customers.csv")

print("Dataset loaded successfully!")

# Display first five rows
print("\nFirst 5 Rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Display statistical summary
print("\nStatistical Summary:")
print(df.describe())

# ============================================
# Step 6: Feature Selection and Standardization
# ============================================

import numpy as np
from sklearn.preprocessing import StandardScaler

# Select the six numerical spending features
feature_columns = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen"
]

# Create feature dataset
X = df[feature_columns].copy()

print("\n========== SELECTED FEATURES ==========")

print("\nFeature Names:")
print(X.columns.tolist())

print("\nFeature Dataset Shape:")
print(X.shape)

print("\nMissing Values in Selected Features:")
print(X.isnull().sum())

# Handle missing values if any exist
X = X.fillna(X.median())

print("\nMissing Values After Cleaning:")
print(X.isnull().sum())

# Create StandardScaler
scaler = StandardScaler()

# Standardize selected features
X_scaled = scaler.fit_transform(X)

print("\n========== FEATURE STANDARDIZATION ==========")

print("\nFirst 5 Original Samples:")
print(X.head())

print("\nFirst 5 Standardized Samples:")
print(X_scaled[:5])

print("\nMean of Standardized Features:")
print(np.mean(X_scaled, axis=0))

print("\nStandard Deviation of Standardized Features:")
print(np.std(X_scaled, axis=0))

print("\nFeature preprocessing completed successfully!")

# ============================================
# Step 7: K-Means Elbow Method
# ============================================

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import os

# Create results folder if necessary
os.makedirs("results", exist_ok=True)

# Test different numbers of clusters
k_values = range(2, 11)

# Store inertia values
inertia_values = []

for k in k_values:

    # Create K-Means model
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Train the model
    kmeans.fit(X_scaled)

    # Store inertia
    inertia_values.append(kmeans.inertia_)

    print(f"K = {k}, Inertia = {kmeans.inertia_:.2f}")

# Plot elbow method
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save graph
plt.savefig("results/elbow_method.png", dpi=300)

plt.close()

print("\nElbow method graph saved successfully!")

# ============================================
# Step 8: Silhouette Score Analysis
# ============================================

from sklearn.metrics import silhouette_score

silhouette_scores = []

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        cluster_labels
    )

    silhouette_scores.append(score)

    print(f"K = {k}, Silhouette Score = {score:.4f}")

# Plot silhouette scores
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    silhouette_scores,
    marker="o"
)

plt.title("Silhouette Scores for Different K Values")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/silhouette_scores.png",
    dpi=300
)

plt.close()

print("\nSilhouette score graph saved successfully!")

# ============================================
# Step 9: Select Optimal K
# ============================================

best_index = np.argmax(silhouette_scores)

optimal_k = list(k_values)[best_index]

best_score = silhouette_scores[best_index]

print("\n========== OPTIMAL CLUSTER SELECTION ==========")

print("Best K based on Silhouette Score:", optimal_k)

print(f"Highest Silhouette Score: {best_score:.4f}")

print("===============================================")

# ============================================
# Step 12: Train Final K-Means Model
# ============================================

# Create final K-Means model using optimal K
final_kmeans = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

# Train model and assign clusters
cluster_labels = final_kmeans.fit_predict(X_scaled)

# Add cluster labels to original dataset
df["Cluster"] = cluster_labels

print("\n========== FINAL K-MEANS CLUSTERING ==========")

print("\nNumber of Clusters:", optimal_k)

print("\nFirst 10 Customer Cluster Labels:")
print(cluster_labels[:10])

print("\nNumber of Customers in Each Cluster:")
print(df["Cluster"].value_counts().sort_index())

# Save clustered dataset
df.to_csv(
    "results/customer_clusters.csv",
    index=False
)

print("\nCustomer clusters saved successfully!")

# ============================================
# Step 13: Customer Cluster Interpretation
# ============================================

# Calculate average spending for each cluster
cluster_summary = df.groupby("Cluster")[feature_columns].mean()

# Count customers in each cluster
cluster_summary.insert(
    0,
    "Customer_Count",
    df.groupby("Cluster").size()
)

print("\n========== CUSTOMER CLUSTER SUMMARY ==========")
print(cluster_summary.round(2))

# Save cluster summary
cluster_summary.to_csv(
    "results/cluster_summary.csv"
)

print("\nCluster summary saved successfully!")

# ============================================
# Step 14: Principal Component Analysis
# ============================================

from sklearn.decomposition import PCA

# Create PCA model with 3 components
pca = PCA(n_components=3)

# Transform standardized data
X_pca = pca.fit_transform(X_scaled)

print("\n========== PCA RESULTS ==========")

print("\nOriginal Dataset Shape:")
print(X_scaled.shape)

print("\nPCA Dataset Shape:")
print(X_pca.shape)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nCumulative Explained Variance:")
print(np.cumsum(pca.explained_variance_ratio_))

print("\nTotal Variance Explained by 2 Components:")
print(f"{sum(pca.explained_variance_ratio_[:2]) * 100:.2f}%")

print("\nTotal Variance Explained by 3 Components:")
print(f"{sum(pca.explained_variance_ratio_) * 100:.2f}%")

# ============================================
# Step 15: 2D PCA Cluster Visualization
# ============================================

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 7))

# Plot each cluster separately
for cluster in range(optimal_k):

    # Select customers belonging to this cluster
    mask = cluster_labels == cluster

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        label=f"Cluster {cluster}",
        alpha=0.7,
        s=45
    )

plt.title("Customer Segmentation Using K-Means and PCA (2D)")

plt.xlabel(
    f"Principal Component 1 "
    f"({pca.explained_variance_ratio_[0] * 100:.2f}% variance)"
)

plt.ylabel(
    f"Principal Component 2 "
    f"({pca.explained_variance_ratio_[1] * 100:.2f}% variance)"
)

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save the visualization
plt.savefig(
    "results/pca_2d_clusters.png",
    dpi=300
)

plt.close()

print("\n2D PCA cluster visualization saved successfully!")

# ============================================
# Step 16: 3D PCA Cluster Visualization
# ============================================

fig = plt.figure(figsize=(11, 8))

ax = fig.add_subplot(111, projection="3d")

# Plot each cluster separately
for cluster in range(optimal_k):

    mask = cluster_labels == cluster

    ax.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        X_pca[mask, 2],
        label=f"Cluster {cluster}",
        alpha=0.7,
        s=40
    )

ax.set_title(
    "Customer Segmentation Using K-Means and PCA (3D)"
)

ax.set_xlabel(
    f"PC1 ({pca.explained_variance_ratio_[0] * 100:.2f}%)"
)

ax.set_ylabel(
    f"PC2 ({pca.explained_variance_ratio_[1] * 100:.2f}%)"
)

ax.set_zlabel(
    f"PC3 ({pca.explained_variance_ratio_[2] * 100:.2f}%)"
)

ax.legend()

plt.tight_layout()

# Save 3D visualization
plt.savefig(
    "results/pca_3d_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("3D PCA cluster visualization saved successfully!")