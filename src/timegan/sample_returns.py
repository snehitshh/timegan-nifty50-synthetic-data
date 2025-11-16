import argparse
from pathlib import Path
import torch
import numpy as np
import pandas as pd
import joblib
from .model import TimeGAN

def load_checkpoint(path, device):
    ck = torch.load(str(path), map_location=device)
    if isinstance(ck, dict) and "state_dict" in ck:
        return ck
    # fallback: saved model object or state dict directly
    if isinstance(ck, dict):
        return ck
    return {"state_dict": ck}

def build_model_from_ck(ck, device):
    x_dim = ck.get("x_dim", 5)
    z_dim = ck.get("z_dim", 32)
    h_dim = ck.get("h_dim", 128)
    seq_len = ck.get("seq_len", 24)
    model = TimeGAN(x_dim=x_dim, z_dim=z_dim, h_dim=h_dim).to(device)
    state = ck.get("state_dict", ck)
    model.load_state_dict(state)
    model.eval()
    return model, seq_len, z_dim

def safe_inverse_transform(scaler, arr):
    if hasattr(scaler, "inverse_transform"):
        flat = arr.reshape(-1, arr.shape[-1])
        inv = scaler.inverse_transform(flat)
        return inv.reshape(arr.shape)
    # fallback (no scaler)
    return arr

def reconstruct_prices_from_returns(df_returns, price_start=100.0):
    df = df_returns.copy()
    eps = 1e-8
    cols = ["Open", "High", "Low", "Close"]
    for c in cols:
        r = df[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        r = np.clip(r, -0.99, 0.99)
        log_ret = np.log1p(r)
        price = price_start * np.exp(np.cumsum(log_ret))
        df[c] = price
    df["Volume"] = (df["Volume"] - df["Volume"].min()) + 1.0
    return df

def main():
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--num", type=int, default=10)
    parser.add_argument("--model", type=str, default=str(root / "models" / "timegan_nifty50.pt"))
    parser.add_argument("--scaler", type=str, default=str(root / "models" / "nifty_50_scaler.pkl"))
    parser.add_argument("--out", type=str, default=str(root / "data" / "processed" / "nifty50_synth_from_returns.csv"))
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    ck = load_checkpoint(args.model, device)
    model, seq_len, z_dim = build_model_from_ck(ck, device)

    try:
        scaler = joblib.load(args.scaler)
    except Exception:
        scaler = None

    all_seqs = []
    print(f"Generating {args.num} synthetic sequences...")
    for i in range(args.num):
        z = torch.randn(1, seq_len, z_dim, device=device) * np.random.uniform(0.8, 1.6)
        with torch.no_grad():
            h = model.gen(z)
            h_sup = model.sup(h)
            x_hat = model.recover(h_sup).cpu().numpy()
        x_hat = safe_inverse_transform(scaler, x_hat) if scaler is not None else x_hat
        vol_scale = np.random.uniform(0.8, 1.25)
        x_hat = x_hat * vol_scale
        all_seqs.append(x_hat[0])

    data = np.concatenate(all_seqs, axis=0)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if data.ndim == 2 and data.shape[1] == len(cols):
        df = pd.DataFrame(data, columns=cols)
    elif data.ndim == 3:
        df = pd.DataFrame(data.reshape(-1, data.shape[-1]), columns=cols[:data.shape[-1]])
    else:
        df = pd.DataFrame(data, columns=[f"f{i}" for i in range(data.shape[-1])])

    for c in ["Open", "High", "Low", "Close"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)

    df_returns = df.copy()
    for c in ["Open", "High", "Low", "Close"]:
        if c in df_returns.columns:
            df_returns[c] = df_returns[c].pct_change().fillna(0.0)

    df_prices = reconstruct_prices_from_returns(df_returns, price_start=100.0)
    df_prices["Date"] = pd.date_range(start="2000-01-01", periods=len(df_prices), freq="B")
    df_out = df_prices[["Date", "Open", "High", "Low", "Close", "Volume"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)
    print("✅ Saved long synthetic CSV to", args.out)
    print("Length:", len(df_out))

if __name__ == "__main__":
    main()
