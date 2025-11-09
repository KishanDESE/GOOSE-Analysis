import pandas as pd

# ---------------------------
# List of CSV files
# ---------------------------
csv_files = [
    "Train_CSVs/01_0c_cd_01_00_10,00_50_c2_4f_9d_cd.csv",
    "Train_CSVs/01_0c_cd_01_00_11,00_50_c2_4f_9d_cd.csv",
    "Train_CSVs/01_0c_cd_01_00_12,00_50_c2_4f_9d_cd.csv",
    "Train_CSVs/01_0c_cd_01_00_13,00_50_c2_4f_9d_cd.csv",
    "Train_CSVs/01_0c_cd_01_00_14,00_30_a7_29_1f_5a.csv",
    "Train_CSVs/01_0c_cd_01_00_15,00_30_a7_29_1f_5a.csv"
]

# ---------------------------
# Names for one-hot columns
# ---------------------------
one_hot_cols = [
    "dataset_10", "dataset_11", "dataset_12",
    "dataset_13", "dataset_14", "dataset_15"
]

# ---------------------------
# Merge all CSVs
# ---------------------------
merged_df = pd.DataFrame()

for idx, file_name in enumerate(csv_files):
    df = pd.read_csv(file_name)
    
    # ---------------------------
    # Create one-hot columns
    # ---------------------------
    for col_idx, col_name in enumerate(one_hot_cols):
        df[col_name] = 1 if col_idx == idx else 0
    
    # ---------------------------
    # Append to merged DataFrame
    # ---------------------------
    merged_df = pd.concat([merged_df, df], axis=0, ignore_index=True)

# ---------------------------
# Save merged CSV
# ---------------------------
merged_df.to_csv("merged_dataset_multi_class.csv", index=False)
print("Merged CSV saved as 'merged_dataset_multi_class.csv'")



# ---------------------------
# Merge all CSVs for binary classification
# ---------------------------
merged_df = pd.DataFrame()

for idx, file_name in enumerate(csv_files):
    df = pd.read_csv(file_name)
    
    # ---------------------------
    # Modify attack column
    # ---------------------------
    df['attack'] = df['attack'].apply(lambda x: 0 if x == 0 else 1)
    
    # ---------------------------
    # Create one-hot columns
    # ---------------------------
    for col_idx, col_name in enumerate(one_hot_cols):
        df[col_name] = 1 if col_idx == idx else 0
    
    # ---------------------------
    # Append to merged DataFrame
    # ---------------------------
    merged_df = pd.concat([merged_df, df], axis=0, ignore_index=True)

# ---------------------------
# Save merged CSV
# ---------------------------
merged_df.to_csv("merged_dataset_binary_class.csv", index=False)
print("Merged CSV saved as 'merged_dataset_binary_class.csv'")
