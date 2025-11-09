# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import umap.umap_ as umap
import glob
import os

# ---------------------------
# GPU setup
# ---------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

# ---------------------------
# Parameters
# ---------------------------
window_size = 10
attack_info = {
    0: ('Normal', 'blue'),
    2: ('Injection', 'red'),
    3: ('Poisoning', 'orange'),
    4: ('Masquerade', 'magenta'),
    5: ('Replay', 'yellow')
}

# ---------------------------
# Prepare output metrics storage
# ---------------------------
metrics_list = []

# ---------------------------
# Process CSV files
# ---------------------------
csv_files = [f for f in glob.glob("*.csv") if "_contingency" not in f and "_kmeans_model" not in f and "_lstm_model" not in f and "_latent_model" not in f]

for file_name in csv_files:
    print(f"Processing {file_name} ...")

    # ---------------------------
    # Load CSV
    df = pd.read_csv(file_name)
    if "New_time" in df.columns:
        df = df.sort_values("New_time").reset_index(drop=True)

    # Scale features
    cols_to_scale = ['booleanTrue_num','booleanFalse_num','Length',
                     'stNum','sqNum','delta_sq_Num','delta_stNum',
                     'delta_t','timeAllowedtoLive']
    scaler = MinMaxScaler()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    # Prepare sliding windows
    X_windows = []
    for i in range(len(df)-window_size):
        window = df.iloc[i:i+window_size]
        X_windows.append(window[['booleanTrue_num','booleanFalse_num','Length',
                                 'stNum','sqNum','delta_sq_Num','delta_stNum']].values)
    X_windows = np.array(X_windows, dtype=np.float32)

    # ---------------------------
    # Load latent model
    latent_model_folder = os.path.splitext(file_name)[0] + "_latent_model"
    latent_model = load_model(latent_model_folder, compile=False)
    latent_vectors = latent_model.predict(X_windows, batch_size=1024)
    print(f"Loaded latent model from: {latent_model_folder}")

    # ---------------------------
    # Load K-Means model
    kmeans_model_file = os.path.splitext(file_name)[0] + "_kmeans_model.pkl"
    kmeans = joblib.load(kmeans_model_file)
    cluster_labels = kmeans.predict(latent_vectors)
    print(f"Loaded K-Means model from: {kmeans_model_file}")

    # ---------------------------
    # UMAP 2D projection
    reducer = umap.UMAP(n_components=2, random_state=42)
    latent_2d = reducer.fit_transform(latent_vectors)

    plt.figure(figsize=(12,6))
    for atk_val, (name, color) in attack_info.items():
        idx = np.where(df['attack'].values[window_size:] == atk_val)[0]
        if len(idx) > 0:
            plt.scatter(latent_2d[idx,0], latent_2d[idx,1], c=color, s=20, label=name, alpha=0.7)
    plt.title(f"{file_name} — Latent + K-Means + UMAP 2D")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.splitext(file_name)[0]+"_umap_loaded.png")
    plt.close()
    print(f"Saved UMAP plot: {os.path.splitext(file_name)[0]}_umap_loaded.png")

    # ---------------------------
    # Load contingency table
    contingency_file = os.path.splitext(file_name)[0] + "_contingency.csv"
    contingency = pd.read_csv(contingency_file, index_col=0)

    # ---------------------------
    # Compute metrics
    y_true = []
    y_pred = []
    for attack_label in contingency.index:
        for cluster_label in contingency.columns:
            count = contingency.loc[attack_label, cluster_label]
            y_true.extend([int(attack_label)]*count)
            y_pred.extend([int(cluster_label)]*count)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    metrics_list.append({
        "CSV_file": file_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_score": f1
    })

# ---------------------------
# Save all metrics to CSV
metrics_df = pd.DataFrame(metrics_list)
metrics_df.to_csv("clustering_metrics_summary.csv", index=False)
print("Saved all metrics to clustering_metrics_summary.csv")
