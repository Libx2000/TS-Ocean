"""Regional residual 3-D U-Net, conditioned on the requested discrete lead."""
import torch
from torch import nn
from torch.nn import functional as F


def group_norm(channels):
    groups = min(channels, 8)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class Block(nn.Module):
    def __init__(self, incoming, outgoing, embedding=64):
        super().__init__()
        self.conv1 = nn.Conv3d(incoming, outgoing, 3, padding=1)
        self.norm1 = group_norm(outgoing)
        self.conv2 = nn.Conv3d(outgoing, outgoing, 3, padding=1)
        self.norm2 = group_norm(outgoing)
        self.film = nn.Linear(embedding, 2 * outgoing)
        self.skip = nn.Conv3d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x, condition):
        h = F.silu(self.norm1(self.conv1(x)))
        scale, shift = self.film(condition).chunk(2, dim=1)
        h = h * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.norm2(self.conv2(F.silu(h)))
        return F.silu(h + self.skip(x))


class ForecastUNet(nn.Module):
    def __init__(self, in_channels, base=24):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.enc1, self.enc2, self.enc3 = Block(in_channels, base), Block(base, 2 * base), Block(2 * base, 4 * base)
        self.mid = Block(4 * base, 8 * base)
        self.dec3, self.dec2, self.dec1 = Block(12 * base, 4 * base), Block(6 * base, 2 * base), Block(3 * base, base)
        self.output = nn.Conv3d(base, 2, 1)
        nn.init.zeros_(self.output.weight); nn.init.zeros_(self.output.bias)

    def forward(self, x, lead):
        c = self.embedding(lead.reshape(-1, 1) / 10)
        a = self.enc1(x, c)
        b = self.enc2(F.avg_pool3d(a, (1, 2, 2), ceil_mode=True), c)
        d = self.enc3(F.avg_pool3d(b, (1, 2, 2), ceil_mode=True), c)
        h = self.mid(F.avg_pool3d(d, (2, 2, 2), ceil_mode=True), c)
        h = self.dec3(torch.cat([F.interpolate(h, size=d.shape[-3:], mode="trilinear", align_corners=False), d], 1), c)
        h = self.dec2(torch.cat([F.interpolate(h, size=b.shape[-3:], mode="trilinear", align_corners=False), b], 1), c)
        h = self.dec1(torch.cat([F.interpolate(h, size=a.shape[-3:], mode="trilinear", align_corners=False), a], 1), c)
        return self.output(h)


def channel_count(cfg):
    return cfg["history_days"] * (len(cfg["ocean_variables"]) +
        (len(cfg["atmosphere_variables"]) if cfg["use_atmosphere"] else 0)) + 8


def masked_loss(prediction, truth, mask, depth, latitude, scale):
    """Fixed normalized T/S loss; no added physical penalty in this baseline."""
    depth_weight = torch.exp(-depth / scale)[None, None, :, None, None]
    area = torch.cos(torch.deg2rad(latitude))[:, None, None, :, None]
    weight = depth_weight * area * mask
    denominator = weight.sum()
    if not torch.isfinite(denominator) or denominator <= 0:
        raise ValueError("No valid wet T/S values in this batch")
    error = torch.where(mask, prediction - truth, torch.zeros_like(prediction))
    return (weight * error.square()).sum() / denominator
