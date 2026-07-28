# ==========================================================
# Customer Segmentation using Unsupervised Learning
# ==========================================================

import os
import joblib
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# ==========================================================
# Create folders
# ==========================================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Clean Dataset...")
print("=" * 60)

data = pd.read_csv("dataset/cleaned_online_shoppers.csv")

print(data.head())

# ==========================================================
# Remove Revenue Column
# ==========================================================

X = data.drop("Revenue", axis=1)

print("\nNumber of Features :", X.shape[1])

# ==========================================================
# Feature Scaling
# ==========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nDataset Scaled Successfully!")

# ==========================================================
# Elbow Method
# ==========================================================

print("\nCalculating Elbow Method...")

wcss = []

for i in range(1, 11):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(X_scaled)

    wcss.append(model.inertia_)

plt.figure(figsize=(8,5))

plt.plot(
    range(1,11),
    wcss,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.grid(True)

plt.savefig(
    "outputs/elbow_method.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Elbow Plot Saved!")

# ==========================================================
# KMeans Clustering
# ==========================================================

print("\nTraining KMeans...")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

print("KMeans Completed!")

# ==========================================================
# Save Model
# ==========================================================

joblib.dump(
    kmeans,
    "models/kmeans.pkl"
)

print("KMeans Model Saved!")

# ==========================================================
# KMeans Evaluation
# ==========================================================

kmeans_silhouette = silhouette_score(
    X_scaled,
    kmeans_labels
)

kmeans_davies = davies_bouldin_score(
    X_scaled,
    kmeans_labels
)

kmeans_calinski = calinski_harabasz_score(
    X_scaled,
    kmeans_labels
)

print("\nKMeans Results")

print("Silhouette Score :", round(kmeans_silhouette,4))
print("Davies Bouldin   :", round(kmeans_davies,4))
print("Calinski Score   :", round(kmeans_calinski,4))
# ==========================================================
# DBSCAN Clustering
# ==========================================================

print("\n")
print("=" * 60)
print("Training DBSCAN...")
print("=" * 60)

dbscan = DBSCAN(
    eps=2.5,
    min_samples=10
)

dbscan_labels = dbscan.fit_predict(X_scaled)

joblib.dump(
    dbscan,
    "models/dbscan.pkl"
)

print("DBSCAN Model Saved!")

# ==========================================================
# Evaluate DBSCAN
# ==========================================================

# Ignore noise points (-1)

unique_clusters = set(dbscan_labels)

if len(unique_clusters - {-1}) > 1:

    mask = dbscan_labels != -1

    dbscan_silhouette = silhouette_score(
        X_scaled[mask],
        dbscan_labels[mask]
    )

    dbscan_davies = davies_bouldin_score(
        X_scaled[mask],
        dbscan_labels[mask]
    )

    dbscan_calinski = calinski_harabasz_score(
        X_scaled[mask],
        dbscan_labels[mask]
    )

else:

    dbscan_silhouette = np.nan
    dbscan_davies = np.nan
    dbscan_calinski = np.nan

print("\nDBSCAN Results")

print("Silhouette Score :", dbscan_silhouette)
print("Davies Bouldin   :", dbscan_davies)
print("Calinski Score   :", dbscan_calinski)

# ==========================================================
# Hierarchical Clustering
# ==========================================================

print("\n")
print("=" * 60)
print("Training Hierarchical Clustering...")
print("=" * 60)

hierarchical = AgglomerativeClustering(
    n_clusters=3
)

hierarchical_labels = hierarchical.fit_predict(
    X_scaled
)

print("Hierarchical Clustering Completed!")

# ==========================================================
# Save Hierarchical Model
# ==========================================================

joblib.dump(
    hierarchical,
    "models/hierarchical.pkl"
)

print("Hierarchical Model Saved!")

# ==========================================================
# Evaluate Hierarchical
# ==========================================================

hierarchical_silhouette = silhouette_score(
    X_scaled,
    hierarchical_labels
)

hierarchical_davies = davies_bouldin_score(
    X_scaled,
    hierarchical_labels
)

hierarchical_calinski = calinski_harabasz_score(
    X_scaled,
    hierarchical_labels
)

print("\nHierarchical Results")

print("Silhouette Score :", round(hierarchical_silhouette,4))
print("Davies Bouldin   :", round(hierarchical_davies,4))
print("Calinski Score   :", round(hierarchical_calinski,4))

# ==========================================================
# Store Results
# ==========================================================

results = pd.DataFrame({

    "Algorithm":[
        "KMeans",
        "DBSCAN",
        "Hierarchical"
    ],

    "Silhouette Score":[
        kmeans_silhouette,
        dbscan_silhouette,
        hierarchical_silhouette
    ],

    "Davies Bouldin":[
        kmeans_davies,
        dbscan_davies,
        hierarchical_davies
    ],

    "Calinski Harabasz":[
        kmeans_calinski,
        dbscan_calinski,
        hierarchical_calinski
    ]

})

print("\n")
print("="*60)
print("UNSUPERVISED RESULTS")
print("="*60)

print(results)
# ==========================================================
# PCA Visualization
# ==========================================================

print("\n")
print("=" * 60)
print("Generating PCA Visualizations...")
print("=" * 60)

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# ==========================================================
# KMeans Plot
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=kmeans_labels,
    cmap="viridis",
    s=20
)

plt.title("KMeans Customer Segmentation")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig(
    "outputs/kmeans_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("KMeans Plot Saved!")

# ==========================================================
# DBSCAN Plot
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=dbscan_labels,
    cmap="rainbow",
    s=20
)

plt.title("DBSCAN Customer Segmentation")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig(
    "outputs/dbscan_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("DBSCAN Plot Saved!")

# ==========================================================
# Hierarchical Plot
# ==========================================================

plt.figure(figsize=(8,6))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=hierarchical_labels,
    cmap="plasma",
    s=20
)

plt.title("Hierarchical Customer Segmentation")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig(
    "outputs/hierarchical_clusters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Hierarchical Plot Saved!")

# ==========================================================
# Save Results CSV
# ==========================================================

results.to_csv(
    "outputs/unsupervised_results.csv",
    index=False
)

print("\nResults CSV Saved!")

# ==========================================================
# Best Algorithm
# ==========================================================

best_algorithm = results.sort_values(
    by="Silhouette Score",
    ascending=False
)

print("\n")
print("=" * 60)
print("BEST CLUSTERING ALGORITHM")
print("=" * 60)

print(best_algorithm)

# ==========================================================
# Save Cluster Labels
# ==========================================================

data["KMeans_Cluster"] = kmeans_labels
data["DBSCAN_Cluster"] = dbscan_labels
data["Hierarchical_Cluster"] = hierarchical_labels

data.to_csv(
    "outputs/customer_segments.csv",
    index=False
)

print("\nCustomer Segments Saved!")

# ==========================================================
# Final Message
# ==========================================================

print("\n")
print("=" * 60)
print("UNSUPERVISED LEARNING COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated Files:")

print("✔ elbow_method.png")
print("✔ kmeans_clusters.png")
print("✔ dbscan_clusters.png")
print("✔ hierarchical_clusters.png")
print("✔ customer_segments.csv")
print("✔ unsupervised_results.csv")

print("\nSaved Models:")

print("✔ kmeans.pkl")
print("✔ dbscan.pkl")
print("✔ hierarchical.pkl")

print("\nProject Ready for Streamlit Dashboard!")