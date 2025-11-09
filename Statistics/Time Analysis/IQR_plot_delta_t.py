import pandas as pd
import matplotlib.pyplot as plt
import os

# File dictionary
files = {
    "injection_labelled_train.csv": "Injection",
    "poisioning_labelled_train.csv": "Poisoning",
    "masquerade_labelled_train.csv": "Masquerade",
    "replay_labelled_train.csv": "Replay"
}

output_file = "IQR_plot_delta_t.png"

# Store dataframes
dfs = {}

for file, label in files.items():
    try:
        df = pd.read_csv(file)
    except Exception as e:
        print(f"Error reading {file}: {e}")
        continue

    # Ensure columns exist
    if "Time since reference or first frame" not in df.columns or "attack" not in df.columns:
        print(f"Skipping {file}: Missing required columns.")
        continue

    # Sort by time
    df = df.sort_values(by="Time since reference or first frame").reset_index(drop=True)

    # Split by attack column
    df_attack = df[df["attack"] == 1].copy()
    df_normal = df[df["attack"] == 0].copy()

    # Compute delta_t
    for d in [df_attack, df_normal]:
        d["delta_t"] = d["Time since reference or first frame"].diff().fillna(0)

    dfs[label] = {"Attack": df_attack, "Normal": df_normal}

# ---- Plotting ----
fig, axes = plt.subplots(2, 4, figsize=(22, 10))
fig.suptitle("Δt IQR DISTRIBUTIONS FOR ALL ATTACK TYPES", fontsize=18, fontweight='bold', y=1.05)

# Flatten axes for easy indexing
axes = axes.flatten()

plot_index = 0

for name, df_parts in dfs.items():
    for subset_name, data in df_parts.items():
        ax = axes[plot_index]
        plot_index += 1

        if data.empty:
            ax.set_title(f"{name} - {subset_name}\n(No Data)", fontsize=12)
            ax.axis('off')
            continue

        # Plot boxplot
        ax.boxplot(data["delta_t"], vert=True, patch_artist=True)
        ax.set_title(f"{name} - {subset_name}", fontsize=13, pad=18)
        ax.set_xlabel("Records", fontsize=10)
        ax.set_ylabel("Δt (Time Difference)", fontsize=10)

        # Calculate statistics
        stats = data["delta_t"].describe(percentiles=[.25, .5, .75])
        text = (
            f"Mean = {stats['mean']:.6f}\n"
            f"Median = {stats['50%']:.6f}\n"
            f"Min = {stats['min']:.6f}\n"
            f"Max = {stats['max']:.6f}\n"
            f"Q3 = {stats['75%']:.6f}"
        )

        # Place yellow box with spacing
        ax.text(
            1.15, stats['max'] * 0.9, text,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(facecolor='yellow', alpha=0.3, edgecolor='black')
        )

# Adjust layout for clear spacing
plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3, w_pad=2)

# Save figure
plt.savefig(output_file, bbox_inches='tight', dpi=300)
plt.close()

print(f"Combined plot saved as: {output_file}")
