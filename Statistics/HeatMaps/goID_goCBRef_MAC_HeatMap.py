import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import combinations
import numpy as np
import os

# Files
files = {
    "injection_labelled_train.csv": "injection",
    "poisioning_labelled_train.csv": "poisoning",
    "masquerade_labelled_train.csv": "masquerade",
    "replay_labelled_train.csv": "replay"
}

# Text features only
text_features = ["gocbRef", "goID", "datSet", "Address"]

# Combine all data into one DataFrame
dfs = []
for file in files.keys():
    if os.path.exists(file):
        df = pd.read_csv(file)
        dfs.append(df)
    else:
        print(f"⚠️ File not found: {file}")

if not dfs:
    raise ValueError("No valid CSV files found.")

# Merge all files
df_all = pd.concat(dfs, ignore_index=True)

# Ensure attack column exists
if 'attack' not in df_all.columns:
    raise ValueError("'attack' column missing in input files")

# Filter for normal data only
df_all = df_all[df_all["attack"] == 0]

# Replace NaN with 'NaN' string to consider as unique value
df_all = df_all[text_features].fillna("NaN")

# Combine all text feature values
all_feature_values = pd.Series(dtype=str)
for col in text_features:
    all_feature_values = pd.concat([all_feature_values, df_all[col].astype(str)])

unique_values = all_feature_values.unique()
print(f"Total unique feature values: {len(unique_values)}")

# Frequency of each unique value
freq = all_feature_values.value_counts().to_dict()

# Build co-occurrence matrix
co_mat = pd.DataFrame(0.0, index=unique_values, columns=unique_values)

# For each row, find all text feature pairs and update co-occurrence
for _, row in df_all.iterrows():
    values = [str(row[c]) for c in text_features]
    for a, b in combinations(values, 2):
        co_mat.loc[a, b] += 1
        co_mat.loc[b, a] += 1

# Normalize by max(freq[x], freq[y])
for x in co_mat.index:
    for y in co_mat.columns:
        max_f = max(freq.get(x, 1), freq.get(y, 1))
        if max_f > 0:
            co_mat.loc[x, y] = co_mat.loc[x, y] / max_f

# Plot single yellow heatmap with numeric ratio values
plt.figure(figsize=(14, 12))
sns.heatmap(
    co_mat,
    cmap="YlOrBr",
    square=True,
    annot=True,
    fmt=".2f",
    cbar_kws={'label': 'Normalized Co-occurrence'}
)
plt.title("Co-occurrence Heatmap (All files combined, attack==0)", fontsize=14)
plt.tight_layout()
plt.savefig("heatmap_goID_goCBRef_MAC.png", dpi=300)
plt.close()

print("Heatmap saved: heatmap_goID_goCBRef_MAC.png")
