import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
import umap

# === Load dataset ===
df = pd.read_csv("combined_labelled_train.csv")
df = df.fillna(0)

# === Feature selection ===
selected_features = [
    'Time delta from previous displayed frame', 'numDatSetEntries', 'boolean_num',
    'booleanFalse_num', 'booleanTrue_num', 'timeAllowedtoLive', 'bit-string_num',
    'Length', 'bit-string', 'allData'
]

# Ensure all selected columns exist
selected_features = [f for f in selected_features if f in df.columns]
X = df[selected_features]

# === Optional: label encoding if available ===
if "attack" in df.columns:
    y = df["attack"]
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
else:
    y = None
    y_encoded = None

# === Standardize data ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === Helper for plotting ===
def plot_2d(ax, result, title, labels=None):
    if labels is not None:
        scatter = ax.scatter(result[:, 0], result[:, 1], c=labels, cmap='tab10', alpha=0.7)
        if y is not None:
            legend_labels = list(le.classes_)
            legend_handles = scatter.legend_elements()[0]
            ax.legend(legend_handles, legend_labels, title="Attack", fontsize=8)
    else:
        ax.scatter(result[:, 0], result[:, 1], alpha=0.7)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Component 1", fontsize=8)
    ax.set_ylabel("Component 2", fontsize=8)

# -----------------------------------------------------------------
# 1️⃣ PCA Visualization
# -----------------------------------------------------------------
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

# -----------------------------------------------------------------
# 2️⃣ t-SNE Visualization
# -----------------------------------------------------------------
tsne = TSNE(n_components=2, perplexity=30, learning_rate=200, max_iter=1000, random_state=42)
tsne_result = tsne.fit_transform(X_scaled)

# -----------------------------------------------------------------
# 3️⃣ UMAP Visualization
# -----------------------------------------------------------------
reducer = umap.UMAP(n_components=2, random_state=42)
umap_result = reducer.fit_transform(X_scaled)

# -----------------------------------------------------------------
# 4️⃣ K-Means Clustering
# -----------------------------------------------------------------
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

# -----------------------------------------------------------------
# 5️⃣ DBSCAN Clustering
# -----------------------------------------------------------------
dbscan = DBSCAN(eps=2, min_samples=10)
dbscan_labels = dbscan.fit_predict(X_scaled)

# -----------------------------------------------------------------
# 6️⃣ Agglomerative Clustering
# -----------------------------------------------------------------
agg = AgglomerativeClustering(n_clusters=5)
agg_labels = agg.fit_predict(X_scaled)

# -----------------------------------------------------------------
# Combine all plots into one figure
# -----------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

plot_2d(axes[0], pca_result, "PCA (2D Projection)", y_encoded)
plot_2d(axes[1], tsne_result, "t-SNE (2D Projection)", y_encoded)
plot_2d(axes[2], umap_result, "UMAP (2D Projection)", y_encoded)
plot_2d(axes[3], pca_result, "K-Means (on PCA Projection)", kmeans_labels)
plot_2d(axes[4], pca_result, "DBSCAN (on PCA Projection)", dbscan_labels)
plot_2d(axes[5], pca_result, "Agglomerative Clustering (on PCA Projection)", agg_labels)

plt.tight_layout()
plt.savefig("all_clustering_plots.png")
plt.show()

# -----------------------------------------------------------------
# Save results summary
# -----------------------------------------------------------------
results_df = pd.DataFrame({
    "Index": range(len(X)),
    "KMeans_Label": kmeans_labels,
    "DBSCAN_Label": dbscan_labels,
    "Agglomerative_Label": agg_labels
})
if y is not None:
    results_df["Attack_Label"] = y

results_df.to_csv("clustering_results.csv", index=False)

print("2D clustering visualizations generated in one figure:")
print("  - all_clustering_plots.png")
print("\nClustering results saved to clustering_results.csv")
