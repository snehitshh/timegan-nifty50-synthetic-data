import argparse
from pathlib import Path
import pandas as pd
import numpy as np

def normalize_columns(df):
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    return df

def find_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    for c in df.columns:  # fuzzy match, e.g., "Adj Close"
        if any(cand.lower() in c.lower() for cand in candidates):
            return c
    raise KeyError(f"None of {candidates} found in columns: {list(df.columns)}")

def coerce_numeric_series(s):
    s = s.astype(str).replace(r"[^\d\.\-]", "", regex=True)
    return pd.to_numeric(s, errors="coerce")

def load_prices(path: Path, has_date: bool, debug: bool=False):
    df = pd.read_csv(path)
    df = normalize_columns(df)

    # If synth (no date expected), create one BEFORE any lookups
    if not has_date:
        if "Date" not in df.columns:
            df["Date"] = pd.date_range("2000-01-01", periods=len(df), freq="D")
        date_col = "Date"
    else:
        date_col = find_col(df, ["Date"])

    close_col = find_col(df, ["Close", "Adj Close", "Close*"])

    if has_date:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    close = coerce_numeric_series(df[close_col])

    out = (
        pd.DataFrame({"Date": df[date_col], "Close": close})
        .dropna()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if debug:
        print(f"Loaded {path}")
        print("Dtypes:", out.dtypes.to_dict())
        print("Head Close values:", out["Close"].head(5).tolist())

    if out["Close"].dtype.kind not in "fc":
        raise TypeError(f"Close column not numeric after cleaning. dtype={out['Close'].dtype}")

    return out

def sma_strategy(df: pd.DataFrame, fast=10, slow=20, fee_bps=1, debug: bool=False):
    px = pd.to_numeric(df["Close"], errors="coerce").astype(float)
    if debug:
        print("px dtype:", px.dtype, "sample:", px.head(5).tolist())

    sma_f = px.rolling(fast, min_periods=fast).mean()
    sma_s = px.rolling(slow, min_periods=slow).mean()
    sig = (sma_f > sma_s).astype(int).shift(1).fillna(0)

    ret = px.pct_change().fillna(0)
    gross = sig * ret
    fees = (sig.diff().abs().fillna(0)) * (fee_bps / 10000.0)
    strat = gross - fees

    eq = (1 + strat).cumprod()
    cagr = eq.iloc[-1] ** (252 / max(1, len(eq))) - 1 if len(eq) else np.nan
    dd = (eq / eq.cummax() - 1).min() if len(eq) else np.nan
    sharpe = (np.sqrt(252) * strat.mean() / strat.std()) if strat.std() > 0 else np.nan
    return {"CAGR": float(cagr), "MaxDD": float(dd), "Sharpe": float(sharpe)}, eq

def run(real_csv: Path, synth_csv: Path, outdir: Path, debug: bool=False):
    outdir.mkdir(parents=True, exist_ok=True)
    real = load_prices(real_csv, has_date=True,  debug=debug)
    synth = load_prices(synth_csv, has_date=False, debug=debug)

    m_real, eq_real = sma_strategy(real, debug=debug)
    m_synth, eq_synth = sma_strategy(synth, debug=debug)

    pd.Series(m_real).to_json(outdir / "metrics_real.json", indent=2)
    pd.Series(m_synth).to_json(outdir / "metrics_synth.json", indent=2)
    pd.DataFrame({"Date": real["Date"], "Equity": eq_real}).to_csv(outdir / "equity_real.csv", index=False)
    pd.DataFrame({"Date": synth["Date"], "Equity": eq_synth}).to_csv(outdir / "equity_synth.csv", index=False)

    print(f"✅ Backtest complete. Saved results to {outdir}")

def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--real", type=str, default=str(root / "data/raw/nifty_50_raw.csv"))
    ap.add_argument("--synth", type=str, default=str(root / "data/processed/nifty50_synth.csv"))
    ap.add_argument("--out", type=str, default=str(root / "reports/backtest_baseline"))
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    run(Path(args.real), Path(args.synth), Path(args.out), debug=args.debug)

if __name__ == "__main__":
    main()
