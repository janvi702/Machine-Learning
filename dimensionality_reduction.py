import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. Load dataset with 4 features (sepal/petal length and width)
iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

# 2. Standardize features (critical before PCA so large scales don't dominate)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Reduce from 4D down to 2D using PCA
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# 4. Inspect explained variance ratio
variance_ratio = pca.explained_variance_ratio_
print(f"Original shape: {X.shape}")
print(f"Reduced shape:  {X_pca.shape}")
print(f"Explained variance per component: {variance_ratio.round(3)}")
print(f"Total variance retained: {variance_ratio.sum():.1%}")

# 5. Visualize the 2D projection
plt.figure(figsize=(8, 5))
for class_idx, label in enumerate(target_names):
    plt.scatter(
        X_pca[y == class_idx, 0],
        X_pca[y == class_idx, 1],
        label=label,
        alpha=0.8,
        s=50,
    )

plt.title("PCA Dimensionality Reduction (4D → 2D)")
plt.xlabel(f"PC1 ({variance_ratio[0]:.1%} variance)")
plt.ylabel(f"PC2 ({variance_ratio[1]:.1%} variance)")
plt.legend()
plt.tight_layout()
plt.show()
