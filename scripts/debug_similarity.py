import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

real_path = "data/processed/nifty50_returns.csv"
synth_path = "data/processed/nifty50_synth_returns.csv"

print(f"Loading real -> {real_path}")
print(f"Loading synth -> {synth_path}")

real = pd.read_csv(real_path)
synth = pd.read_csv(synth_path)

print("\nSHAPES:", real.shape, synth.shape)
print("\nDTYPES (real):")
print(real.dtypes)
print("\nDTYPES (synth):")
print(synth.dtypes)

cols = [c for c in ["Open", "High", "Low", "Close"] if c in real.columns and c in synth.columns]
print("\nComparing columns:", cols)

for c in cols:
    r = pd.to_numeric(real[c], errors="coerce").dropna()
    s = pd.to_numeric(synth[c], errors="coerce").dropna()

    print(f"\n--- {c} ---")
    print("real count, min, max, mean, std ->", len(r), r.min(), r.max(), r.mean(), r.std())
    print("synth count, min, max, mean, std ->", len(s), s.min(), s.max(), s.mean(), s.std())
    print("identical arrays?", np.array_equal(r.values, s.values))

    if len(r) == 0 or len(s) == 0:
        print("-> ONE OF THE ARRAYS IS EMPTY, STOP")
        continue

    ks = ks_2samp(r, s)
    print("KS statistic =", round(ks.statistic, 6), "| p =", round(ks.pvalue, 6))
