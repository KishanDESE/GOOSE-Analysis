import pandas as pd
import os

# Input files and their labels
files = {
    "injection_labelled_train.csv": "Injection",
    "poisioning_labelled_train.csv": "Poisoning",
    "masquerade_labelled_train.csv": "Masquerade",
    "replay_labelled_train.csv": "Replay"
}

# --- Helper functions ---

def count_bools(cell):
    """Count 'true' and 'false' occurrences."""
    text = str(cell).lower()
    trues = text.count('true')
    falses = text.count('false')
    return trues, falses


def count_data_types(cell):
    """Count 'boolean' and 'bit-string' occurrences."""
    text = str(cell).lower()
    bools = text.count('boolean')
    bits = text.count('bit-string')
    return bools, bits


def process_file(file_path):
    """Read, clean, and compute delta_t for normal data."""
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return None

    df = pd.read_csv(file_path)

    # Ensure required columns exist
    required = [
        "Time since reference or first frame",
        "attack",
        "Address",
        "boolean",
        "Data",
        "goID",
        "Length",
        "allData",
        "bit-string",
        "stNum",
        "sqNum"
    ]
    for col in required:
        if col not in df.columns:
            print(f"Missing column '{col}' in {file_path}")
            return None

    # Sort by time
    df = df.sort_values(by="Time since reference or first frame").reset_index(drop=True)

    # Keep only normal rows
    df_norm = df[df["attack"] == 0].copy()

    # Compute delta_t
    if not df_norm.empty:
        # For normal rows, compute delta_t based on normal times
        df.loc[df["attack"] == 0, "delta_t"] = df_norm["Time since reference or first frame"].diff().fillna(0)
    else:
        # If no normal rows exist, set delta_t to 0
        df["delta_t"] = df["Time since reference or first frame"].diff().fillna(0)


    # Initialize new columns
    df["delta_sq_Num"] = 0
    df["delta_stNum"] = 0
    df["Rule_attack"] = False

    # Compute deltas and Rule_attack per Address
    for addr, g in df.groupby("Address"):
        g = g.copy()
        g["sq_next"] = g["sqNum"].shift(-1)
        g["st_next"] = g["stNum"].shift(-1)

        g["delta_sq_Num"] = g["sq_next"] - g["sqNum"]
        g["delta_stNum"] = g["st_next"] - g["stNum"]

        g["Rule_attack"] = (g["sq_next"] <= g["sqNum"]) & (g["st_next"] != g["stNum"] + 1)

        # Assign back to main df
        df.loc[g.index, "delta_sq_Num"] = g["delta_sq_Num"]
        df.loc[g.index, "delta_stNum"] = g["delta_stNum"]
        df.loc[g.index, "Rule_attack"] = g["Rule_attack"]

    # Rename time column
    df = df.rename(columns={"Time since reference or first frame": "New_time"})

    return df


# --- Step 1: Process each file individually ---
dfs = {}
for file, label in files.items():
    df = process_file(file)
    if df is not None:
        # Update attack column based on label
        if label == "Injection":
            df.loc[df["attack"] == 1, "attack"] = 2
        elif label == "Poisoning":
            df.loc[df["attack"] == 1, "attack"] = 3
        elif label == "Masquerade":
            df.loc[df["attack"] == 1, "attack"] = 4
        elif label == "Replay":
            df.loc[df["attack"] == 1, "attack"] = 5
        
        dfs[label] = df
        print(f"Processed {label}: {len(df)} rows")

# --- Step 2: Adjust and merge timelines sequentially ---
merged_df = pd.DataFrame()
offset = 0

for label in ["Injection", "Poisoning", "Masquerade", "Replay"]:
    if label not in dfs:
        continue

    df = dfs[label].copy()

    # Ensure numeric t
    print("Columns available:", df.columns.tolist())  # Debug: list columns

    if "New_time" in df.columns:
        df["New_time"] = pd.to_numeric(df["New_time"], errors="coerce").fillna(0)
    else:
        print("Column 't' not found in file, skipping conversion.")


    # Add offset
    df["New_time"] = df["New_time"] + offset

    # Update offset for next dataset
    offset = float(df["New_time"].max())

    merged_df = pd.concat([merged_df, df], ignore_index=True)



print(f"\nMerged DataFrame shape: {merged_df.shape}")
print(f"Total unique Addresses: {merged_df['Address'].nunique()}")

# --- Step 3: Compute new derived columns ---

# 1. Boolean true/false counts
merged_df["booleanTrue_num"], merged_df["booleanFalse_num"] = zip(
    *merged_df["boolean"].map(count_bools)
)

# 2. Data type counts
merged_df["boolean_num"], merged_df["bit-string_num"] = zip(
    *merged_df["Data"].map(count_data_types)
)

# 3. RTDS goID binary flag
merged_df["rtds_goID"] = merged_df["goID"].apply(lambda x: 1 if str(x).lower() == "rtds" else 0)

# 4. Handle bit-string column (replace NA with 0)
merged_df["bit-string"] = merged_df["bit-string"].fillna(0)


# Replace NaN in delta_sq_Num with 1
merged_df["delta_sq_Num"] = merged_df["delta_sq_Num"].fillna(1)

# Replace NaN in delta_stNum with 0
merged_df["delta_stNum"] = merged_df["delta_stNum"].fillna(0)

merged_df["delta_t"] = merged_df["delta_t"].fillna(0)

# Count remaining missing/NaN/blank cells in the DataFrame
na_count = merged_df.isna().sum().sum()  # Total NaN cells
# Identify columns with any NaN values
cols_with_nan = merged_df.columns[merged_df.isna().any()].tolist()

print(f"Total remaining NaN cells before: {na_count}")
print(f"Columns still having NaN: {cols_with_nan}")

# --- Step 4: Create per-Address CSVs ---
output_dir = "Train_CSVs"
os.makedirs(output_dir, exist_ok=True)

columns_to_keep = [
    #"allData", "bit-string",
    #"boolean_num", "bit-string_num",
    #"rtds_goID",
    #"New_time", 
    "booleanTrue_num", "booleanFalse_num",
    "delta_t",
    "Length",
    #"stNum", "sqNum", 
    "delta_sq_Num", "delta_stNum", 
    #"Rule_attack",
    "timeAllowedtoLive",
    "attack"
]

for addr, addr_df in merged_df.groupby("Address"):
    # Clean filename
    safe_name = str(addr).replace("/", "_").replace(":", "_").replace(" ", "_")
    out_path = os.path.join(output_dir, f"{safe_name}.csv")

    addr_df[columns_to_keep].to_csv(out_path, index=False)
    print(f"Saved: {out_path} ({len(addr_df)} rows)")

print(f"\nDone All {len(os.listdir(output_dir))} per-address CSVs created in '{output_dir}/'.")
