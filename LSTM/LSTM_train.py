# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
import os
import glob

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
batch_size = 1024
epochs = 500  # adjust as needed

attack_info = {
    0: ('Normal', 'blue'),
    2: ('Injection', 'red'),
    3: ('Poisoning', 'orange'),
    4: ('Masquerade', 'magenta'),
    5: ('Replay', 'yellow')
}

# ---------------------------
# LSTM model function
# ---------------------------
def create_lstm_model(input_shape):
    input_layer = Input(shape=input_shape)
    lstm_layer = LSTM(128, activation='tanh')(input_layer)

    # delta_t prediction head
    x_delta = Dense(64, activation='relu')(lstm_layer)
    x_delta = Dense(32, activation='relu')(x_delta)
    x_delta = Dense(16, activation='relu')(x_delta)
    delta_t_output = Dense(2, name='delta_t_output')(x_delta)

    # data prediction head
    x_data = Dense(64, activation='relu')(lstm_layer)
    x_data = Dense(32, activation='relu')(x_data)
    x_data = Dense(16, activation='relu')(x_data)
    data_output = Dense(3, name='data_output')(x_data)

    model = Model(inputs=input_layer, outputs=[delta_t_output, data_output])
    return model

def combined_loss(y_true, y_pred):
    return tf.reduce_mean(tf.abs(y_true - y_pred))  # L1 loss

# ---------------------------
# Get CSV files
# ---------------------------
csv_files = glob.glob("*.csv")
num_csv = len(csv_files)

fig, axes = plt.subplots(num_csv, 1, figsize=(16, 6*num_csv), sharex=True)
if num_csv == 1:
    axes = [axes]

for ax, file_name in zip(axes, csv_files):
    print(f"Processing {file_name} ...")
    
    df = pd.read_csv(file_name, delimiter=",")
    df = df.sort_values("New_time").reset_index(drop=True)
    
    # MinMax scaling
    cols_to_scale = ['booleanTrue_num', 'booleanFalse_num', 'Length', 
                     'stNum', 'sqNum', 'delta_sq_Num', 'delta_stNum',
                     'delta_t', 'timeAllowedtoLive']
    scaler = MinMaxScaler()
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    
    # ---------------------------
    # Prepare training windows (normal only)
    normal_df = df[df['attack'] == 0].reset_index(drop=True)
    X_windows, y_delta_t, y_data = [], [], []
    
    for i in range(len(normal_df) - window_size):
        window = normal_df.iloc[i:i+window_size]
        X_windows.append(window[['booleanTrue_num','booleanFalse_num','Length',
                                 'stNum','sqNum','delta_sq_Num','delta_stNum']].values)
        y_delta_t.append(window[['delta_t','timeAllowedtoLive']].values[-1])
        y_data.append(window[['booleanTrue_num','booleanFalse_num','Length']].values[-1])
    
    X_windows = np.array(X_windows, dtype=np.float32)
    y_delta_t = np.array(y_delta_t, dtype=np.float32)
    y_data = np.array(y_data, dtype=np.float32)
    
    # 5-folds
    kf = KFold(n_splits=5, shuffle=False)
    folds = list(kf.split(X_windows))
    
    # ---------------------------
    # Train LSTM on training folds
    X_train = np.concatenate([X_windows[folds[j][0]] for j in range(4)], axis=0)
    y_delta_train = np.concatenate([y_delta_t[folds[j][0]] for j in range(4)], axis=0)
    y_data_train = np.concatenate([y_data[folds[j][0]] for j in range(4)], axis=0)
    
    X_val = X_windows[folds[4][1]]
    y_delta_val = y_delta_t[folds[4][1]]
    y_data_val = y_data[folds[4][1]]
    
    model = create_lstm_model(input_shape=(window_size, X_windows.shape[2]))
    model.compile(optimizer='adam', loss={'delta_t_output': combined_loss, 'data_output': combined_loss})
    
    model.fit(X_train, {'delta_t_output': y_delta_train, 'data_output': y_data_train},
              validation_data=(X_val, {'delta_t_output': y_delta_val, 'data_output': y_data_val}),
              batch_size=batch_size, epochs=epochs, verbose=1)
    
    # ---------------------------
    # Save full model
    model_save_name = os.path.splitext(file_name)[0] + "_lstm_model"
    model.save(model_save_name)
    print(f"Saved trained model: {model_save_name}")
    
    # ---------------------------
    # Prepare test data (all windows, step=1)
    X_test_windows, y_delta_test, y_data_test, test_labels = [], [], [], []
    for i in range(len(df)-window_size):
        window = df.iloc[i:i+window_size]
        X_test_windows.append(window[['booleanTrue_num','booleanFalse_num','Length',
                                     'stNum','sqNum','delta_sq_Num','delta_stNum']].values)
        y_delta_test.append(window[['delta_t','timeAllowedtoLive']].values[-1])
        y_data_test.append(window[['booleanTrue_num','booleanFalse_num','Length']].values[-1])
        
        atk_window = window['attack'].values
        first_attack = next((x for x in atk_window if x !=0),0)
        test_labels.append(first_attack)
    
    X_test_windows = np.array(X_test_windows, dtype=np.float32)
    y_delta_test = np.array(y_delta_test, dtype=np.float32)
    y_data_test = np.array(y_data_test, dtype=np.float32)
    test_labels = np.array(test_labels)
    
    # ---------------------------
    # Predict
    delta_pred, data_pred = model.predict(X_test_windows)
    delta_loss = np.abs(delta_pred - y_delta_test).sum(axis=1)
    data_loss = np.abs(data_pred - y_data_test).sum(axis=1)
    
    # ---------------------------
    # Plot
    for atk_val, (name, base_color) in attack_info.items():
        idx = np.where(test_labels == atk_val)[0]
        if idx.size > 0:
            ax.scatter(idx, delta_loss[idx], c=base_color, s=25, alpha=0.9, label=f"{name} delta")
            ax.scatter(idx, data_loss[idx], c=base_color, s=10, alpha=0.3, label=f"{name} data")
    
    ax.set_title(f"{file_name} — LSTM Prediction Loss")
    ax.set_ylabel("Loss (L1 delta + data)")
    ax.legend(loc='upper right', fontsize=7, ncol=2)

axes[-1].set_xlabel("Window Index (sliding by 1)")
plt.tight_layout()
plt.savefig("all_csv_lstm_loss_subplot.png")
plt.close()
print("Saved figure: all_csv_lstm_loss_subplot.png")
