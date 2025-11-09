import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === Load dataset ===
df = pd.read_csv('combined_labelled_train.csv')

# === Boolean one-hot columns (MAC + APPID) ===
bool_cols = [
    'Destination_01:0c:cd:01:00:10',
    'Destination_01:0c:cd:01:00:11',
    'Destination_01:0c:cd:01:00:12',
    'Destination_01:0c:cd:01:00:13',
    'Destination_01:0c:cd:01:00:14',
    'Destination_01:0c:cd:01:00:15',
    'APPID_0x1010 (4112)',
    'APPID_0x1011 (4113)',
    'APPID_0x1012 (4114)',
    'APPID_0x1013 (4115)',
    'APPID_0x1014 (4116)',
    'APPID_0x1015 (4117)'
]

# === Ensure binary (0/1) format ===
df[bool_cols] = df[bool_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)

# === Compute frequencies ===
freq = df[bool_cols].sum()

# === Compute co-occurrence matrix ===
co_occ = df[bool_cols].T.dot(df[bool_cols])

# === Compute normalized co-occurrence values ===
norm_matrix = pd.DataFrame(index=bool_cols, columns=bool_cols, dtype=float)
for x in bool_cols:
    for y in bool_cols:
        if max(freq[x], freq[y]) == 0:
            norm_matrix.loc[x, y] = 0
        else:
            norm_matrix.loc[x, y] = co_occ.loc[x, y] / max(freq[x], freq[y])

# === Plot heatmap ===
plt.figure(figsize=(10, 8))
sns.heatmap(norm_matrix.astype(float), annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("APPID-Destination MAC address heatmap\nvalue(x, y) = co-occur(x, y) / max(freq(x), freq(y))", fontsize=12)
plt.tight_layout()
plt.savefig("APPID_MAC_heatmap.png", dpi=300)
plt.show()

print("Heatmap saved as: APPID_MAC_heatmap_heatmap.png")
