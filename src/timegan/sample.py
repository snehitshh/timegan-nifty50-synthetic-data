import argparse
from pathlib import Path
import torch, numpy as np, pandas as pd, joblib
from .model import TimeGAN

def load_model(ckpt, device):
    c=torch.load(ckpt, map_location=device)
    m=TimeGAN(x_dim=c["x_dim"], z_dim=c["z_dim"], h_dim=c["h_dim"]).to(device)
    m.load_state_dict(c["state_dict"]); m.eval()
    return m, c["seq_len"], c["x_dim"], c["z_dim"]

def main():
    ap=argparse.ArgumentParser()
    root=Path(__file__).resolve().parents[2]
    ap.add_argument("--ckpt", type=str, default=str(root/"models/timegan_nifty50.pt"))
    ap.add_argument("--num", type=int, default=256)
    ap.add_argument("--out_npy", type=str, default=str(root/"data/processed/nifty50_synth.npy"))
    ap.add_argument("--out_csv", type=str, default=str(root/"data/processed/nifty50_synth.csv"))
    ap.add_argument("--scaler", type=str, default=str(root/"models/nifty_50_scaler.pkl"))
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--clip_low", type=float, default=0.02)
    ap.add_argument("--clip_high", type=float, default=0.98)
    args=ap.parse_args()

    device=torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    m, seq_len, x_dim, z_dim=load_model(args.ckpt, device)

    z=torch.randn(args.num, seq_len, z_dim, device=device)
    with torch.no_grad():
        h=m.gen(z); h=m.sup(h); x=m.recover(h)
        x=x.clamp(0,1)
        x=x.cpu().numpy()
    x=np.clip(x, args.clip_low, args.clip_high)
    Path(args.out_npy).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out_npy, x)

    scaler=joblib.load(args.scaler)
    inv=scaler.inverse_transform(x.reshape(-1, x_dim)).reshape(x.shape)
    cols=["Open","High","Low","Close","Volume"]
    pd.DataFrame(inv.reshape(args.num*seq_len, x_dim), columns=cols).to_csv(args.out_csv, index=False)
    print(f"Saved {args.num} sequences to {args.out_npy} and {args.out_csv}")

if __name__=="__main__": main()
