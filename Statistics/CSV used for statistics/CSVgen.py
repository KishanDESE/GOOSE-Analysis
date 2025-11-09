import pandas as pd
import os

# === CSV files and their corresponding attack labels ===
files = {
    "injection_labelled_train.csv": "injection",
    "poisioning_labelled_train.csv": "poisoning",
    "masquerade_labelled_train.csv": "masquerade",
    "replay_labelled_train.csv": "replay"
}

# === Column definitions ===
numeric_features = [
    "Time", "Length", "allData", "bit-string", "confRev", "Time shift for this packet",
    "Time delta from previous captured frame", "Time delta from previous displayed frame",
    "Time since reference or first frame", "Frame Number", "Frame length on the wire",
    "timeAllowedtoLive", "numDatSetEntries"
]

text_features_onehot = ["Source", "Destination", "APPID"]
text_features_len = ["gocbRef", "goID", "datSet"]
bool_like_features = ["Simulated", "ndsCom", "simulation"]

# === Helper functions ===
def count_bools(cell):
    text = str(cell)
    trues = text.lower().count('true')
    falses = text.lower().count('false')
    return trues, falses

def count_data_types(cell):
    text = str(cell)
    bools = text.lower().count('boolean')
    bits = text.lower().count('bit-string')
    return bools, bits

def process_file(file_path, attack_label):
    # --- Read CSV ---
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()  # clean up spaces in column names
    
    # --- One-hot encode Source, Destination, APPID ---
    onehot_df = pd.get_dummies(df[text_features_onehot], columns=text_features_onehot, prefix=text_features_onehot)
    
    # --- Create _len columns for text features ---
    for col in text_features_len:
        df[col + "_len"] = df[col].astype(str).apply(len)
    
    # --- Convert boolean-like string columns to 1/0 ---
    for col in bool_like_features:
        df[col] = df[col].astype(str).str.lower().map({'true': 1, 'false': 0}).fillna(0)
    
    # --- Process 'boolean' column into True/False counts ---
    df["booleanTrue_num"], df["booleanFalse_num"] = zip(*df["boolean"].map(count_bools))
    
    # --- Process 'Data' column into boolean/bit-string counts ---
    df["boolean_num"], df["bit-string_num"] = zip(*df["Data"].map(count_data_types))
    
    # --- Replace attack label values ---
    df["attack"] = df["attack"].replace({0: "Normal", 1: attack_label})
    
    # --- Combine processed numeric, boolean, and one-hot columns ---
    combined_df = pd.concat(
        [
            df[
                numeric_features +
                [col + "_len" for col in text_features_len] +
                bool_like_features +
                ["booleanTrue_num", "booleanFalse_num", "boolean_num", "bit-string_num", "attack"]
            ],
            onehot_df
        ],
        axis=1
    )

    # --- Replace all NaN with 0 ---
    combined_df = combined_df.fillna(0)
    
    return combined_df

# === Process and combine all files ===
all_dfs = []
for file_name, attack_label in files.items():
    if os.path.exists(file_name):
        print(f"Processing: {file_name}")
        processed = process_file(file_name, attack_label)
        all_dfs.append(processed)
    else:
        print(f"Missing file: {file_name}")

# === Concatenate all processed dataframes ===
if all_dfs:
    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df = final_df.fillna(0)  # ensure no missing values remain
    final_df.to_csv("combined_labelled_train.csv", index=False)
    print("combined_labelled_train.csv generated successfully.")
    print(f"Rows: {len(final_df)}, Columns: {len(final_df.columns)}")
else:
    print("No valid CSVs found. Please check file paths.")
