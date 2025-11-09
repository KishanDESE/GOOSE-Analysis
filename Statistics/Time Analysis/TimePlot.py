import pandas as pd
import matplotlib.pyplot as plt

# Files dictionary
files = {
    "injection_labelled_train.csv": "injection",
    "poisioning_labelled_train.csv": "poisoning",
    "masquerade_labelled_train.csv": "masquerade",
    "replay_labelled_train.csv": "replay"
}

# Create a figure with 4 subplots (2x2)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
axes = axes.flatten()  # Flatten to easily iterate

for i, (file_name, attack_type) in enumerate(files.items()):
    try:
        # Read the CSV
        df = pd.read_csv(file_name)
        
        # Check required columns
        if "Time since reference or first frame" not in df.columns or "attack" not in df.columns:
            print(f"Skipping {file_name}: required columns not found.")
            continue
        
        # Sort by time
        df_sorted = df.sort_values(by="Time since reference or first frame")
        
        # Plot on corresponding subplot
        ax = axes[i]
        ax.plot(df_sorted["Time since reference or first frame"], df_sorted["attack"],
                linestyle='-', marker='', linewidth=1)
        ax.set_title(f'{attack_type.capitalize()} Attack vs Time')
        ax.set_xlabel("Time since reference or first frame")
        ax.set_ylabel("Attack")
        ax.grid(True, linestyle='--', alpha=0.6)
        
    except Exception as e:
        print(f"Error processing {file_name}: {e}")

plt.tight_layout()
plt.savefig("all_attacks_vs_time.png", dpi=300, bbox_inches='tight')
plt.show()
