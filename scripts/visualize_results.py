import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, probplot
from pathlib import Path

# --- CONFIG ---
REAL_CSV = Path("data/processed/nifty50_returns.csv")      # real returns (or real prices if you have)
SYNTH_CSV = Path("data/processed/nifty50_synth_returns.csv")  # synthetic returns (or synthetic prices)
OUT_DIR = Path("reports/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
cols = ["Open", "High", "Low", "Close", "Volume"]

# --- LOAD ---
real = pd.read_csv(REAL_CSV)
synth = pd.read_csv(SYNTH_CSV)

# if your files contain price series but you want returns, convert:
def ensure_returns(df):
    # If there is a 'Close' column and values look like prices (mean > 10), convert to returns
    if "Close" in df.columns and df["Close"].abs().mean() > 50:
        r = df[["Open","High","Low","Close","Volume"]].pct_change().fillna(0)
        return r
    return df[cols].copy()

r_real = ensure_returns(real).reset_index(drop=True)
r_synth = ensure_returns(synth).reset_index(drop=True)

# --- KS tests (print) ---
print("KS-Tests (lower = more similar):")
for c in ["Open","High","Low","Close","Volume"]:
    a = pd.to_numeric(r_real[c], errors="coerce").dropna()
    b = pd.to_numeric(r_synth[c], errors="coerce").dropna()
    if len(a)==0 or len(b)==0:
        print(f"{c:6} | SKIP (empty)")
        continue
    ks = ks_2samp(a, b)
    print(f"{c:6} | KS stat = {ks.statistic:.4f} | p = {ks.pvalue:.4g}")

# --- 1) Equity curve (cumulative) overlay ---
def equity_from_returns(df, col="Close"):
    # start at 1.0, multiply (1+returns)
    arr = (1 + df[col]).cumprod()
    return arr

plt.figure(figsize=(10,5))
if "Close" in r_real.columns:
    plt.plot(equity_from_returns(r_real), label="Real")
if "Close" in r_synth.columns:
    plt.plot(equity_from_returns(r_synth), label="Synthetic")
plt.title("Equity Curve (Close returns cumulative)")
plt.ylabel("Normalized equity")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "equity_curve.png")
plt.close()

# --- 2) Distribution overlays (hist + KDE) ---
for c in ["Open","High","Low","Close","Volume"]:
    plt.figure(figsize=(8,4))
    a = pd.to_numeric(r_real[c], errors="coerce").dropna()
    b = pd.to_numeric(r_synth[c], errors="coerce").dropna()
    sns.histplot(a, stat="density", bins=80, label="Real", alpha=0.6)
    sns.histplot(b, stat="density", bins=80, label="Synth", alpha=0.4)
    try:
        sns.kdeplot(a, bw_adjust=1, label=None)
        sns.kdeplot(b, bw_adjust=1, label=None)
    except Exception:
        pass
    plt.title(f"Distribution: {c}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"dist_{c}.png")
    plt.close()

# --- 3) Correlation heatmaps side-by-side ---
real_corr = r_real[["Open","High","Low","Close","Volume"]].corr()
synth_corr = r_synth[["Open","High","Low","Close","Volume"]].corr()

fig, axes = plt.subplots(1,2,figsize=(12,5))
sns.heatmap(real_corr, annot=True, fmt=".2f", ax=axes[0], vmin=-1, vmax=1, cmap="coolwarm")
axes[0].set_title("Real Correlation")
sns.heatmap(synth_corr, annot=True, fmt=".2f", ax=axes[1], vmin=-1, vmax=1, cmap="coolwarm")
axes[1].set_title("Synthetic Correlation")
plt.tight_layout()
plt.savefig(OUT_DIR / "corr_comparison.png")
plt.close()

# --- 4) QQ-plots (real vs synth) for each column ---
import scipy.stats as stats
for c in ["Open","High","Low","Close"]:
    a = pd.to_numeric(r_real[c], errors="coerce").dropna()
    b = pd.to_numeric(r_synth[c], errors="coerce").dropna()
    plt.figure(figsize=(6,6))
    # sort and sample to equal length for plotting if sizes differ
    n = min(len(a), len(b), 2000)
    aa = np.sort(a.sample(n, random_state=1)) if len(a)>n else np.sort(a)
    bb = np.sort(b.sample(n, random_state=1)) if len(b)>n else np.sort(b)
    plt.scatter(aa, bb, s=4, alpha=0.6)
    mx = max(np.nanmax(aa), np.nanmax(bb))
    mn = min(np.nanmin(aa), np.nanmin(bb))
    plt.plot([mn,mx],[mn,mx], color="r", lw=1)
    plt.xlabel("Real quantiles")
    plt.ylabel("Synth quantiles")
    plt.title(f"QQ plot: {c}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"qq_{c}.png")
    plt.close()

# --- 5) Rolling mean/std comparison for Close ---
window = 50
plt.figure(figsize=(10,5))
r_real_close = r_real["Close"].rolling(window).mean()
r_synth_close = r_synth["Close"].rolling(window).mean()
plt.plot(r_real_close.values, label="Real rolling mean (Close)")
plt.plot(r_synth_close.values, label="Synth rolling mean (Close)")
plt.legend()
plt.title(f"Rolling mean (window={window}) for Close")
plt.tight_layout()
plt.savefig(OUT_DIR / "rolling_close_mean.png")
plt.close()

# --- Finish ---
print(f"Saved figures to {OUT_DIR.resolve()}")
