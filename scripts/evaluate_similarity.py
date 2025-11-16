import pandas as pd
from scipy.stats import ks_2samp

real = pd.read_csv("data/processed/nifty50_returns.csv").dropna()
synth = pd.read_csv("data/processed/nifty50_synth_from_returns.csv").dropna()

print("🔹 KS-Test Results (lower = more similar):")
for col in real.select_dtypes("number").columns:
    stat, p = ks_2samp(real[col], synth[col])
    print(f"{col:10s} | KS statistic = {stat:.4f} | p = {p:.4f}")
