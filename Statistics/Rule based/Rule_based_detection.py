import pandas as pd
import matplotlib.pyplot as plt

# === Define CSV files, labels, and vertical offsets ===
files = {
    "injection_labelled_train.csv":   ("injection", 1),
    "poisioning_labelled_train.csv":  ("poisoning", 2),
    "masquerade_labelled_train.csv":  ("masquerade", 3),
    "replay_labelled_train.csv":      ("replay", 4)
}

# === Load reference addresses from first CSV ===
ref_file = list(files.keys())[0]
ref_df = pd.read_csv(ref_file)
addresses = ref_df["Address"].dropna().unique().tolist()

# === Read all CSVs ===
data_by_file = {}
for file_name, (label, height) in files.items():
    df = pd.read_csv(file_name)
    required_cols = ["Address", "sqNum", "stNum", "Time since reference or first frame", "attack"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"Missing required columns in {file_name}: {required_cols}")
    df["attack"] = pd.to_numeric(df["attack"], errors="coerce").fillna(0).astype(int)
    data_by_file[file_name] = df

# === Plot setup (compressed vertically) ===
num_addrs = len(addresses)
fig, axes = plt.subplots(num_addrs, 1, figsize=(15, 1.8 * num_addrs), sharex=True)
if num_addrs == 1:
    axes = [axes]

print("\n=== Mask Counts per CSV ===")

# === Plot for each Address ===
for ax, addr in zip(axes, addresses):
    for file_name, (label, y_offset) in files.items():
        df = data_by_file[file_name]
        g = df[df["Address"] == addr].sort_values(by="Time since reference or first frame").reset_index(drop=True)
        if g.empty:
            continue

        # Compute next values for delta comparison
        g["sq_next"] = g["sqNum"].shift(-1)
        g["st_next"] = g["stNum"].shift(-1)
        t = g["Time since reference or first frame"]

        # Define masks
        red_mask = (g["sq_next"] <= g["sqNum"]) & (g["st_next"] != g["stNum"] + 1)
        black_mask = g["attack"] == 1

        # Print summary counts
        print(f"{label:12} | Address: {addr:20} | red_mask: {red_mask.sum():4} | black_mask: {black_mask.sum():4}")

        # Plot black attack markers
        ax.scatter(
            t[black_mask],
            [y_offset] * black_mask.sum(),
            color='black',
            marker='o',
            s=30,
            label=f'{label} (attack)'
        )

        # Plot red reset markers
        ax.scatter(
            t[red_mask],
            [y_offset] * red_mask.sum(),
            color='red',
            marker='x',
            s=25,
            label=f'{label} (reset)'
        )

    # Configure each subplot
    ax.set_title(f"Address: {addr}", fontsize=10)
    ax.set_ylabel("Attack Type\n(Offset)", fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_yticks([v for _, v in files.values()])
    ax.set_yticklabels([lbl for lbl, _ in files.values()], fontsize=8)

# === Shared labels and legend ===
axes[-1].set_xlabel("Time since reference or first frame", fontsize=10)
fig.suptitle("Combined Attack Visualization (Black = Attack, Red = Rule based detection)", fontsize=14, fontweight='bold')

# # Create unique legend
# handles, labels = plt.gca().get_legend_handles_labels()
# unique = dict(zip(labels, handles))
# fig.legend(unique.values(), unique.keys(), loc='upper right', fontsize=9, frameon=True)

plt.tight_layout(rect=[0, 0, 0.98, 0.94])
output_file = "Rule_based_detection.png"
plt.savefig(output_file, dpi=300, bbox_inches='tight')
plt.close()

print(f"\nCombined plot saved as: {output_file}")
