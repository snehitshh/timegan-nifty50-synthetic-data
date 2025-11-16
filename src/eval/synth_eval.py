import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def clean_numeric(df):
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna()

def load_real(path_csv):
    df = pd.read_csv(path_csv, parse_dates=["Date"], dayfirst=True)
    df = df.sort_values("Date")
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = clean_numeric(df)
    return df

def load_synth(path_csv):
    df = pd.read_csv(path_csv)
    if "Date" not in df.columns:
        df["Date"] = pd.date_range("2000-01-01", periods=len(df), freq="D")
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = clean_numeric(df)
    return df

def returns(df):
    r = df["Close"].pct_change().dropna()
    return r

def summary_stats(r):
    return {
        "count": int(r.shape[0]),
        "mean": float(r.mean()),
        "std": float(r.std()),
        "skew": float(r.skew()),
        "kurt": float(r.kurt())
    }

def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--real", type=str, default=str(root/"data/raw/nifty_50_raw.csv"))
    ap.add_argument("--synth", type=str, default=str(root/"data/processed/nifty50_synth.csv"))
    args = ap.parse_args()

    real = load_real(args.real)
    synth = load_synth(args.synth)

    r_real = returns(real)
    r_synth = returns(synth)

    ks = ks_2samp(r_real.values, r_synth.values)

    stats = {
        "real": summary_stats(r_real),
        "synth": summary_stats(r_synth),
        "ks_stat": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue)
    }

    out = Path(args.synth).with_name("synth_eval.json")
    pd.Series(stats).to_json(out, indent=2)
    print(f"✅ Evaluation complete. Saved {out}")

if __name__ == "__main__":
    main()
