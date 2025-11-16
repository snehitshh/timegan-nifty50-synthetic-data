# src/timegan/train.py
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.utils.data as D
from torch.cuda.amp import autocast, GradScaler
from .model import TimeGAN


# ----------------------------
# Data
# ----------------------------
def get_data(path, batch, device):
    X = torch.load(path).float()  # shape: (N, T, x_dim)
    ds = D.TensorDataset(X)
    loader = D.DataLoader(
        ds,
        batch_size=batch,
        shuffle=True,
        drop_last=True,
        num_workers=(2 if device.type == "cuda" else 0),
        pin_memory=(device.type == "cuda"),
    )
    return loader, X.shape[1], X.shape[2]


# ----------------------------
# Loss helpers
# ----------------------------
def gradient_penalty(disc, real, fake):
    # real, fake: (B, T, Z)
    B = real.size(0)
    eps = torch.rand(B, 1, 1, device=real.device)
    inter = eps * real + (1 - eps) * fake
    inter.requires_grad_(True)

    # Disable cuDNN only for this operation which requires double backward
    with torch.backends.cudnn.flags(enabled=False):
        out = disc(inter)  # expected shape (B, 1) or (B,)
        if out.ndim > 1:
            out = out.view(out.size(0), -1).mean(dim=1, keepdim=True)
        grads = torch.autograd.grad(
            outputs=out.sum(), inputs=inter, create_graph=True, retain_graph=True, only_inputs=True
        )[0]

    grads = grads.reshape(B, -1)
    gp = ((grads.norm(2, dim=1) - 1.0) ** 2).mean()
    return gp



def rz(b, s, z, device):
    return torch.randn(b, s, z, device=device)


# ----------------------------
# Training stages
# ----------------------------
def pretrain_embedder(model, loader, epochs, lr, device, clip, scaler: GradScaler):
    opt = torch.optim.Adam(
        list(model.embedder.parameters()) + list(model.recovery.parameters()), lr=lr
    )
    l1 = nn.L1Loss()

    for e in range(epochs):
        total = 0.0
        n = 0
        for (x,) in loader:
            x = x.to(device, non_blocking=True)
            with autocast(enabled=(device.type == "cuda")):
                h = model.embed(x)
                x_t = model.recover(h)
                loss = l1(x_t, x)

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()

            total += loss.item() * x.size(0)
            n += x.size(0)
        print(f"[E-pre] {e+1}/{epochs} recon={total / max(1, n):.6f}")


def train_supervisor(model, loader, epochs, lr, device, clip, scaler: GradScaler):
    opt = torch.optim.Adam(model.supervisor.parameters(), lr=lr)
    mse = nn.MSELoss()

    for e in range(epochs):
        total = 0.0
        n = 0
        for (x,) in loader:
            x = x.to(device, non_blocking=True)
            with autocast(enabled=(device.type == "cuda")):
                h = model.embed(x).detach()
                h_hat = model.sup(h)
                loss = mse(h_hat[:, :-1, :], h[:, 1:, :])

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()

            total += loss.item() * x.size(0)
            n += x.size(0)
        print(f"[Sup]   {e+1}/{epochs} sup={total / max(1, n):.6f}")


def adversarial_train(
    model,
    loader,
    epochs,
    lr_g,
    lr_d,
    device,
    z_dim,
    clip,
    gp_lambda,
    smooth,
    scaler_g: GradScaler,
    scaler_d: GradScaler,
):
    g_params = (
        list(model.generator.parameters())
        + list(model.supervisor.parameters())
        + list(model.embedder.parameters())
        + list(model.recovery.parameters())
    )
    opt_g = torch.optim.Adam(g_params, lr=lr_g, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=lr_d, betas=(0.5, 0.9))

    bce = nn.BCEWithLogitsLoss()
    mse = nn.MSELoss()
    l1 = nn.L1Loss()

    for e in range(epochs):
        Gtot = 0.0
        Dtot = 0.0
        N = 0

        for (x,) in loader:
            x = x.to(device, non_blocking=True)

            # ---- forward shared
            h = model.embed(x)  # (B,T,Z)
            h_sup = model.sup(h)
            z = rz(x.size(0), x.size(1), z_dim, device)
            h_hat = model.gen(z)
            h_hat_sup = model.sup(h_hat)

            # ---- Discriminator step
            with autocast(enabled=(device.type == "cuda")):
                y_real = torch.full((x.size(0), 1), smooth, device=device)
                y_fake = torch.zeros(x.size(0), 1, device=device)

                d_real = model.disc(h.detach())
                d_fake = model.disc(h_hat_sup.detach())
                gp = gradient_penalty(model.disc, h.detach(), h_hat_sup.detach())
                d_loss = bce(d_real, y_real) + bce(d_fake, y_fake) + gp_lambda * gp

            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(d_loss).backward()
            nn.utils.clip_grad_norm_(model.discriminator.parameters(), clip)
            scaler_d.step(opt_d)
            scaler_d.update()

            # ---- Generator + Supervisor + Embedder/Recovery step
            with autocast(enabled=(device.type == "cuda")):
                d_fake = model.disc(h_hat_sup)
                g_adv = bce(d_fake, y_real)
                g_sup = mse(h_sup[:, :-1, :], h[:, 1:, :])  # next-step supervision
                x_t = model.recover(h_sup)
                g_rec = l1(x_t, x)
                g_loss = g_adv + 50.0 * g_sup + 10.0 * g_rec

            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(g_loss).backward()
            nn.utils.clip_grad_norm_(g_params, clip)
            scaler_g.step(opt_g)
            scaler_g.update()

            Gtot += g_loss.item() * x.size(0)
            Dtot += d_loss.item() * x.size(0)
            N += x.size(0)

        print(f"[Adv]   {e+1}/{epochs} G={Gtot/max(1,N):.6f} D={Dtot/max(1,N):.6f}")


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--data", type=str, default=str(root / "data/processed/nifty50_returns.pt"))
    ap.add_argument("--out", type=str, default=str(root / "models/timegan_nifty50.pt"))
    ap.add_argument("--epochs_pre", type=int, default=30)
    ap.add_argument("--epochs_sup", type=int, default=40)
    ap.add_argument("--epochs_adv", type=int, default=600)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--h_dim", type=int, default=128)
    ap.add_argument("--z_dim", type=int, default=32)
    ap.add_argument("--lr_pre", type=float, default=1e-3)
    ap.add_argument("--lr_sup", type=float, default=1e-3)
    ap.add_argument("--lr_g", type=float, default=5e-4)
    ap.add_argument("--lr_d", type=float, default=5e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--gp_lambda", type=float, default=10.0)
    ap.add_argument("--smooth", type=float, default=0.9)
    ap.add_argument("--cuda", action="store_true", help="Use CUDA (fail if unavailable)")
    args = ap.parse_args()

    # ---- Device setup
    use_cuda = args.cuda
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "You passed --cuda but CUDA is not available. "
            "Install a CUDA-enabled PyTorch build and ensure NVIDIA drivers are up to date."
        )
    device = torch.device("cuda" if use_cuda else "cpu")
    if device.type == "cuda":
        print("Using CUDA:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    # ---- Data
    loader, seq_len, x_dim = get_data(args.data, args.batch, device)

    # ---- Model
    model = TimeGAN(x_dim=x_dim, z_dim=args.z_dim, h_dim=args.h_dim).to(device)

    # ---- AMP scalers
    scaler_e = GradScaler(enabled=(device.type == "cuda"))
    scaler_s = GradScaler(enabled=(device.type == "cuda"))
    scaler_g = GradScaler(enabled=(device.type == "cuda"))
    scaler_d = GradScaler(enabled=(device.type == "cuda"))

    # ---- Training phases
    pretrain_embedder(model, loader, args.epochs_pre, args.lr_pre, device, args.clip, scaler_e)
    train_supervisor(model, loader, args.epochs_sup, args.lr_sup, device, args.clip, scaler_s)
    adversarial_train(
        model,
        loader,
        args.epochs_adv,
        args.lr_g,
        args.lr_d,
        device,
        args.z_dim,
        args.clip,
        args.gp_lambda,
        args.smooth,
        scaler_g,
        scaler_d,
    )

    # ---- Save
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "x_dim": x_dim,
            "z_dim": args.z_dim,
            "h_dim": args.h_dim,
            "seq_len": seq_len,
        },
        args.out,
    )
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
