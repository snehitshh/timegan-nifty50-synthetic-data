from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports" / "backtest_baseline"
REP.mkdir(parents=True, exist_ok=True)

real_csv = REP / "equity_real.csv"
synth_csv = REP / "equity_synth.csv"

real = pd.read_csv(real_csv, parse_dates=["Date"])
synth = pd.read_csv(synth_csv, parse_dates=["Date"])

# 1) Equity curves
plt.figure()
plt.plot(real["Date"], real["Equity"], label="Real")
plt.plot(synth["Date"], synth["Equity"], label="Synthetic")
plt.title("Equity Curve: SMA(10/20)")
plt.xlabel("Date"); plt.ylabel("Equity")
plt.legend()
plt.tight_layout()
out1 = REP / "equity_curves.png"
plt.savefig(out1, dpi=160)
plt.close()

# 2) Equity returns histogram
real_ret = real["Equity"].pct_change().dropna()
synth_ret = synth["Equity"].pct_change().dropna()

plt.figure()
plt.hist(real_ret, bins=50, alpha=0.6, label="Real", density=True)
plt.hist(synth_ret, bins=50, alpha=0.6, label="Synthetic", density=True)
plt.title("Equity Returns Distribution")
plt.xlabel("Return"); plt.ylabel("Density")
plt.legend()
plt.tight_layout()
out2 = REP / "equity_returns_hist.png"
plt.savefig(out2, dpi=160)
plt.close()

print("Saved:", out1)
print("Saved:", out2)
