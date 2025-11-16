from pathlib import Path
import pandas as pd
import numpy as np
import torch
import joblib
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "nifty_50_raw.csv"
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
SEQ_LEN = 24

PROC_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def _pick(df, candidates):
    cols_norm = {c.strip().lower(): c for c in df.columns}
    for cand in candidates:
        k = cand.lower()
        if k in cols_norm:
            return cols_norm[k]
    for c in df.columns:
        cl = c.strip().lower()
        if any(cand.lower() in cl for cand in candidates):
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")

def _coerce_numeric(s):
    s = s.astype(str).replace(r"[^\d\.\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

df_raw = pd.read_csv(RAW, parse_dates=["Date"], dayfirst=True, infer_datetime_format=True)
df_raw = df_raw.sort_values("Date")

open_c  = _pick(df_raw, ["Open"])
high_c  = _pick(df_raw, ["High"])
low_c   = _pick(df_raw, ["Low"])
close_c = _pick(df_raw, ["Close", "Adj Close"])
vol_c   = _pick(df_raw, ["Volume", "Vol"])

df = pd.DataFrame({
    "Open":   _coerce_numeric(df_raw[open_c]),
    "High":   _coerce_numeric(df_raw[high_c]),
    "Low":    _coerce_numeric(df_raw[low_c]),
    "Close":  _coerce_numeric(df_raw[close_c]),
    "Volume": _coerce_numeric(df_raw[vol_c]),
}).dropna().reset_index(drop=True)

ref_price = float(df["Close"].iloc[0])

rets = pd.DataFrame({
    "Open":   np.log(df["Open"]).diff(),
    "High":   np.log(df["High"]).diff(),
    "Low":    np.log(df["Low"]).diff(),
    "Close":  np.log(df["Close"]).diff(),
    "Volume": np.log1p(df["Volume"]).diff(),
}).dropna().reset_index(drop=True)

q_lo = rets.quantile(0.01)
q_hi = rets.quantile(0.99)
rets = rets.clip(lower=q_lo, upper=q_hi, axis=1)

scaler = RobustScaler()
scaled = scaler.fit_transform(rets.values.astype(np.float32))

joblib.dump({"scaler": scaler, "ref_price": ref_price}, MODELS_DIR / "nifty50_returns_scaler.pkl")

seqs = []
for i in range(len(scaled) - SEQ_LEN):
    seqs.append(scaled[i:i + SEQ_LEN])
arr = np.asarray(seqs, dtype=np.float32)

torch.save(torch.from_numpy(arr), PROC_DIR / "nifty50_returns.pt")

print("Cleaned rows:", len(df))
print("Return rows:", len(rets))
print("Tensor shape:", arr.shape)
print("Saved:", PROC_DIR / "nifty50_returns.pt")
print("Saved:", MODELS_DIR / "nifty50_returns_scaler.pkl")
