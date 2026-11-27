import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

# 1. Generate synthetic 2D data with 4 natural clusters
X, y_true = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=0.75,
    random_state=42
)

# 2. Fit the K-Means clustering model
n_clusters = 4
kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=42)
clusters = kmeans.fit_predict(X)

# 3. Evaluate clustering quality (Silhouette Score ranges from -1 to 1; higher is better)
score = silhouette_score(X, clusters)
print(f"Inertia (within-cluster sum of squares): {kmeans.inertia_:.2f}")
print(f"Silhouette Score: {score:.3f}")

# 4. Visualize the clusters and centroids
plt.figure(figsize=(8, 5))
plt.scatter(X[:, 0], X[:, 1], c=clusters, cmap="viridis", s=40, alpha=0.8, label="Data points")
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    c="red",
    marker="X",
    s=180,
    edgecolors="black",
    label="Centroids"
)
plt.title(f"K-Means Clustering (k={n_clusters})")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.tight_layout()
plt.show()
