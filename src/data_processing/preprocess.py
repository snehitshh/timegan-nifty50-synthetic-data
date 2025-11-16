from pathlib import Path
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
import joblib

# ---------- Paths (independent of where you run from) ----------
ROOT = Path(__file__).resolve().parents[2]  # project root
RAW_DATA_FILE = ROOT / "data" / "raw" / "nifty_50_raw.csv"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "nifty_50_processed.pt"
SCALER_FILE = MODELS_DIR / "nifty_50_scaler.pkl"

SEQUENCE_LENGTH = 24

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ---------- Load ----------
print(f"Loading raw data from: {RAW_DATA_FILE}")
df = pd.read_csv(RAW_DATA_FILE, index_col="Date", parse_dates=True)

# ---------- Validate & select columns ----------
cols = ["Open", "High", "Low", "Close", "Volume"]
missing = [c for c in cols if c not in df.columns]
if missing:
    raise KeyError(f"Missing columns in CSV: {missing}. Expected columns: {cols}")

df_features = df[cols].copy()

# ---------- Clean numeric columns ----------
# 1) Convert everything to string so replace works consistently
df_features = df_features.astype(str)

# 2) Remove common junk: commas, spaces, non-numeric tokens (keep digits, dot, minus)
#    This will turn values like "1,234.50", "—", "NSEI", "3.4 Cr", "1 234" into clean numerics
df_features = df_features.replace(r"[^\d\.\-]", "", regex=True)

# 3) Coerce to numeric; invalid parses become NaN
for c in cols:
    df_features[c] = pd.to_numeric(df_features[c], errors="coerce")

# 4) Fill gaps (forward-fill, then drop any remaining NaN rows)
df_features = df_features.ffill().dropna()

print(f"Loaded and cleaned data. Shape: {df_features.shape}")

# ---------- Scale ----------
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df_features.values.astype(np.float32))
joblib.dump(scaler, SCALER_FILE)
print(f"Scaler saved to {SCALER_FILE}")

# ---------- Build sequences ----------
N = len(scaled_data)
if N < SEQUENCE_LENGTH:
    raise ValueError(
        f"Not enough rows ({N}) to build sequences of length {SEQUENCE_LENGTH}. "
        f"Add more data or reduce SEQUENCE_LENGTH."
    )

sequences = []
for i in range(N - SEQUENCE_LENGTH + 1):  # inclusive last window
    sequences.append(scaled_data[i : i + SEQUENCE_LENGTH])

sequences = np.asarray(sequences, dtype=np.float32)
print(f"Created sequences. Shape: {sequences.shape}")  # (num_samples, seq_len, 5)

# ---------- Save ----------
data_tensor = torch.from_numpy(sequences)
torch.save(data_tensor, PROCESSED_DATA_FILE)
print(f"Processed data saved to: {PROCESSED_DATA_FILE}")
