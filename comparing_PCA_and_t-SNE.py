import time
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# 1. Load the digits dataset (64 features -> 8x8 grayscale digit images)
digits = load_digits()
X, y = digits.data, digits.target

# 2. Standardize features so all pixel dimensions share the same scale
X_scaled = StandardScaler().fit_transform(X)

# 3. Run PCA (linear projection maximizing global variance)
t0 = time.perf_counter()
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
pca_time = time.perf_counter() - t0

# 4. Run t-SNE (non-linear projection preserving local neighborhoods)
t0 = time.perf_counter()
tsne = TSNE(
    n_components=2,
    perplexity=30,
    init="pca",
    learning_rate="auto",
    random_state=42,
)
X_tsne = tsne.fit_transform(X_scaled)
tsne_time = time.perf_counter() - t0

print(f"PCA runtime:   {pca_time:.4f}s | Variance retained (2D): {pca.explained_variance_ratio_.sum():.1%}")
print(f"t-SNE runtime: {tsne_time:.4f}s | Final KL divergence:     {tsne.kl_divergence_:.3f}")

# 5. Plot side-by-side comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

scatter_pca = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="tab10", s=16, alpha=0.8)
axes[0].set_title(f"PCA (2D) - {pca.explained_variance_ratio_.sum():.1%} Variance")
axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")

axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap="tab10", s=16, alpha=0.8)
axes[1].set_title("t-SNE (2D, perplexity=30)")
axes[1].set_xlabel("t-SNE Dimension 1")
axes[1].set_ylabel("t-SNE Dimension 2")

cbar = fig.colorbar(scatter_pca, ax=axes, ticks=range(10), fraction=0.025, pad=0.02)
cbar.set_label("Digit Class (0-9)")

plt.suptitle("PCA vs. t-SNE on scikit-learn Digits Dataset", fontsize=13)
plt.tight_layout(rect=[0, 0, 0.94, 0.95])
plt.show()
