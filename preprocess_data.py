import numpy as np
import os
import json

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"

SEQUENCE_LENGTH = 30
FEATURE_SIZE = 126

X = []
y = []

label_map = {}
label_index = 0

# -----------------------------
# LOAD RAW DATA
# -----------------------------
for sign in os.listdir(RAW_DIR):
    sign_path = os.path.join(RAW_DIR, sign)

    if not os.path.isdir(sign_path):
        continue

    label_map[label_index] = sign
    print(f"📂 Processing sign: {sign} → label {label_index}")

    for file in os.listdir(sign_path):
        file_path = os.path.join(sign_path, file)

        sequence = np.load(file_path)

        if sequence.shape != (SEQUENCE_LENGTH, FEATURE_SIZE):
            print(f"⚠ Skipped {file_path} (wrong shape)")
            continue

        X.append(sequence)
        y.append(label_index)

    label_index += 1

X = np.array(X)
y = np.array(y)

# -----------------------------
# SAVE PROCESSED DATA
# -----------------------------
os.makedirs(PROCESSED_DIR, exist_ok=True)

np.save(f"{PROCESSED_DIR}/X.npy", X)
np.save(f"{PROCESSED_DIR}/y.npy", y)

with open(f"{PROCESSED_DIR}/label_map.json", "w") as f:
    json.dump(label_map, f, indent=4)

print("\n✅ Preprocessing completed")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Labels:", label_map)
