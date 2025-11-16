import pandas as pd
import os

# Input/output paths
IN = "data/processed/nifty50_synth_from_returns.csv"
OUT = "data/processed/nifty50_synth_returns.csv"

if not os.path.exists(IN):
    raise SystemExit(f"❌ ERROR: File not found: {IN}")

# Load data
df = pd.read_csv(IN, parse_dates=["Date"], index_col="Date")

# Columns to convert
cols = ['Open', 'High', 'Low', 'Close', 'Volume']
cols = [c for c in cols if c in df.columns]

# Convert to percentage returns
df_ret = df[cols].pct_change().dropna()

# Save converted data
os.makedirs(os.path.dirname(OUT), exist_ok=True)
df_ret.to_csv(OUT, index=False)

print(f"✅ Converted synthetic prices → returns and saved to: {OUT}")
print(df_ret.describe().T[['min','max','mean','std']])
