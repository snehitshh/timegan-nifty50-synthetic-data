import torch
import torch.nn as nn

def xavier_(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)

class GRUBlock(nn.Module):
    def __init__(self, in_dim, h_dim, out_dim, dropout=0.1, num_layers=2):
        super().__init__()
        # dropout only applies if num_layers > 1 (PyTorch behavior)
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=h_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(dropout if num_layers > 1 else 0.0),
        )
        self.ln = nn.LayerNorm(h_dim)
        self.fc = nn.Linear(h_dim, out_dim)
        self.apply(xavier_)

    def forward(self, x):
        # x: (B, T, in_dim)
        h, _ = self.gru(x)        # (B, T, h_dim)
        h = self.ln(h)
        y = self.fc(h)            # (B, T, out_dim)
        return y

class Embedder(nn.Module):
    def __init__(self, x_dim, h_dim, z_dim):
        super().__init__()
        self.net = GRUBlock(x_dim, h_dim, z_dim)
    def forward(self, x):
        return torch.tanh(self.net(x))

class Recovery(nn.Module):
    def __init__(self, z_dim, h_dim, x_dim):
        super().__init__()
        self.net = GRUBlock(z_dim, h_dim, x_dim)
    def forward(self, z):
        return torch.sigmoid(self.net(z))

class Generator(nn.Module):
    def __init__(self, z_dim, h_dim):
        super().__init__()
        self.net = GRUBlock(z_dim, h_dim, z_dim)
    def forward(self, z):
        return torch.tanh(self.net(z))

class Supervisor(nn.Module):
    def __init__(self, z_dim, h_dim):
        super().__init__()
        self.net = GRUBlock(z_dim, h_dim, z_dim)
    def forward(self, h):
        return torch.tanh(self.net(h))

class Discriminator(nn.Module):
    def __init__(self, z_dim, h_dim):
        super().__init__()
        self.net = GRUBlock(z_dim, h_dim, 1)
    def forward(self, h):
        # average across time for a single logit per sample
        return self.net(h).mean(dim=1)

class TimeGAN(nn.Module):
    def __init__(self, x_dim, z_dim=32, h_dim=128):
        super().__init__()
        self.embedder = Embedder(x_dim, h_dim, z_dim)
        self.recovery = Recovery(z_dim, h_dim, x_dim)
        self.generator = Generator(z_dim, h_dim)
        self.supervisor = Supervisor(z_dim, h_dim)
        self.discriminator = Discriminator(z_dim, h_dim)

    def embed(self, x): return self.embedder(x)
    def recover(self, h): return self.recovery(h)
    def gen(self, z): return self.generator(z)
    def sup(self, h): return self.supervisor(h)
    def disc(self, h): return self.discriminator(h)
