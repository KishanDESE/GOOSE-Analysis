# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import umap.umap_ as umap
import joblib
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
latent_layer_name = 'latent_embedding'
k_clusters = 5

attack_info = {
    0: ('Normal', 'blue'),
    2: ('Injection', 'red'),
    3: ('Poisoning', 'orange'),
    4: ('Masquerade', 'magenta'),
    5: ('Replay', 'yellow')
}

# ---------------------------
# Process only raw CSV files (ignore generated models/plots)
# ---------------------------
csv_files = [f for f in glob.glob("*.csv") if not any(suffix in f for suffix in ["_lstm_model", "_kmeans_model", "_latent_model", "_contingency"])]

# ---------------------------
# Process each CSV
# ---------------------------
for file_name in csv_files:
    print(f"Processing {file_name} ...")
    
    df = pd.read_csv(file_name)
    
    # Sort by time if column exists
    if "New_time" in df.columns:
        df = df.sort_values("New_time").reset_index(drop=True)

    # Scaling
    cols_to_scale = ['booleanTrue_num','booleanFalse_num','Length',
                     'stNum','sqNum','delta_sq_Num','delta_stNum',
                     'delta_t','timeAllowedtoLive']
    scaler = MinMaxScaler()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])

    # ---------------------------
    # Prepare sliding windows
    X_windows = []
    for i in range(len(df)-window_size):
        window = df.iloc[i:i+window_size]
        X_windows.append(window[['booleanTrue_num','booleanFalse_num','Length',
                                 'stNum','sqNum','delta_sq_Num','delta_stNum']].values)
    X_windows = np.array(X_windows, dtype=np.float32)

    # ---------------------------
    # Load saved LSTM model
    model_folder = os.path.splitext(file_name)[0] + "_lstm_model"
    model = load_model(model_folder, compile=False)
    print(f"Loaded LSTM model from: {model_folder}")

    # ---------------------------
    # Detect actual LSTM layer name
    lstm_layer_name = [layer.name for layer in model.layers if 'lstm' in layer.name][0]
    lstm_output = model.get_layer(lstm_layer_name).output

    # ---------------------------
    # Add 4-layer latent embedding
    x = Dense(128, activation='relu')(lstm_output)
    x = Dense(64, activation='relu')(x)
    x = Dense(32, activation='relu')(x)
    latent_output = Dense(16, activation='relu', name=latent_layer_name)(x)

    latent_model = Model(inputs=model.input, outputs=latent_output)
    latent_vectors = latent_model.predict(X_windows, batch_size=1024)

    # ---------------------------
    # Save latent model
    latent_model_name = os.path.splitext(file_name)[0] + "_latent_model"
    latent_model.save(latent_model_name)
    print(f"Saved latent model: {latent_model_name}")

    # ---------------------------
    # Fit and save K-Means clustering
    kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(latent_vectors)
    kmeans_model_name = os.path.splitext(file_name)[0] + "_kmeans_model.pkl"
    joblib.dump(kmeans, kmeans_model_name)
    print(f"Saved K-Means model: {kmeans_model_name}")

    # ---------------------------
    # UMAP 2D visualization
    reducer = umap.UMAP(n_components=2, random_state=42)
    latent_2d = reducer.fit_transform(latent_vectors)

    plt.figure(figsize=(12,6))
    for atk_val, (name, color) in attack_info.items():
        idx = np.where(df['attack'].values[window_size:] == atk_val)[0]
        if len(idx) > 0:
            plt.scatter(latent_2d[idx,0], latent_2d[idx,1], c=color, s=20, label=name, alpha=0.7)
    plt.title(f"{file_name} — LSTM + 4-layer latent + UMAP 2D")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.splitext(file_name)[0]+"_umap.png")
    plt.close()
    print(f"Saved UMAP 2D plot: {os.path.splitext(file_name)[0]}_umap.png")

    # ---------------------------
    # Contingency table: attack vs cluster
    contingency = pd.crosstab(df['attack'].values[window_size:], cluster_labels)
    contingency_file = os.path.splitext(file_name)[0]+"_contingency.csv"
    contingency.to_csv(contingency_file)
    print(f"Saved contingency table: {contingency_file}")
