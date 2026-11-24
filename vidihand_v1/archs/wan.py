"""Wan2.1 building blocks used by ViDiHand. Adapted from https://github.com/Wan-Video/Wan2.1 (Apache-2.0)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_T = 2  # frames a causal layer keeps from its previous chunk


def sinusoidal_embedding_1d(dim, position):
    """Sinusoidal embeddings [n, dim] (cosines, then sines) of positions, in float64."""
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def rope_params(max_seq_len, dim):
    """Complex rotary factors [max_seq_len, dim / 2] of the positions 0..max_seq_len - 1."""
    freqs = torch.outer(torch.arange(max_seq_len, device="cpu"),
                        1.0 / torch.pow(10000, torch.arange(0, dim, 2, device="cpu").to(torch.float64).div(dim)))
    return torch.polar(torch.ones_like(freqs), freqs)


@torch.autocast("cuda", enabled=False)
def rope_apply(x, grid_sizes, freqs):
    """3-D rotary embedding (time, height, width channel groups) of video tokens x [1, f * h * w, heads, d]."""
    n, c = x.size(2), x.size(3) // 2
    f, h, w = grid_sizes[0].tolist()
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    xc = torch.view_as_complex(x[0].to(torch.float32).reshape(f * h * w, n, -1, 2))
    rot = torch.cat([freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1), freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                     freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)], dim=-1).reshape(f * h * w, 1, -1)
    return torch.view_as_real(xc * rot).flatten(2)[None].to(x.dtype)


def mlp(dim, hidden, out, norm=False):
    return nn.Sequential(*([nn.LayerNorm(dim)] if norm else []), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out))


def attention(q, k, v):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()


class WanRMSNorm(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6).to(x.dtype) * self.weight


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=1e-6)

    def forward(self, x):
        if self.weight is not None and x.dtype != self.weight.dtype:
            return super().forward(x.to(self.weight.dtype)).to(x.dtype)
        return super().forward(x)


class WanAttention(nn.Module):

    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.q, self.k, self.v, self.o = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm_q, self.norm_k = WanRMSNorm(dim), WanRMSNorm(dim)

    def cross(self, x, context, dtype, attend=attention):
        b, n, d = x.size(0), self.num_heads, self.head_dim
        q = self.norm_q(self.q(x.to(dtype))).view(b, -1, n, d)
        k = self.norm_k(self.k(context.to(dtype))).view(b, -1, n, d)
        v = self.v(context.to(dtype)).view(b, -1, n, d)
        return self.o(attend(q.to(dtype), k.to(dtype), v.to(dtype)).flatten(2).to(dtype))


class WanAttentionBlock(nn.Module):

    def __init__(self, dim, ffn_dim, num_heads):
        super().__init__()
        self.norm1, self.norm2 = WanLayerNorm(dim), WanLayerNorm(dim)
        self.norm3 = WanLayerNorm(dim, elementwise_affine=True)
        self.self_attn, self.cross_attn = WanAttention(dim, num_heads), WanAttention(dim, num_heads)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.empty(1, 6, dim))


def flat_time(x):
    """[b, c, t, h, w] -> [b * t, c, h, w]."""
    b, c, t, h, w = x.shape
    return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)


def unflat_time(x, t):
    """[b * t, c, h, w] -> [b, c, t, h, w]."""
    bt, c, h, w = x.shape
    return x.reshape(bt // t, t, c, h, w).permute(0, 2, 1, 3, 4)


class CausalConv3d(nn.Conv3d):
    """A 3-D convolution padded only towards the past in time; `prev` frames of the previous chunk replace that padding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 2 * self.padding[0], 0)
        self.padding = (0, 0, 0)

    def forward(self, x, prev=None):
        padding = list(self._padding)
        if prev is not None and self._padding[4] > 0:
            x = torch.cat([prev.to(x.device), x], dim=2)
            padding[4] -= prev.shape[2]
        return super().forward(F.pad(x, padding))


def causal(layer, x, state, idx):
    i = idx[0]
    prev = x[:, :, -STATE_T:].clone()
    if prev.shape[2] < 2 and state[i] is not None:
        prev = torch.cat([state[i][:, :, -1].unsqueeze(2).to(prev.device), prev], dim=2)
    x = layer(x, state[i])
    state[i] = prev
    idx[0] += 1
    return x


class RMS_norm(nn.Module):

    def __init__(self, dim, images=True):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones((dim, 1, 1) if images else (dim, 1, 1, 1)))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * self.gamma + 0.0


class ResidualBlock(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.residual = nn.Sequential(RMS_norm(in_dim, images=False), nn.SiLU(), CausalConv3d(in_dim, out_dim, 3, padding=1),
                                      RMS_norm(out_dim, images=False), nn.SiLU(), nn.Dropout(0.0), CausalConv3d(out_dim, out_dim, 3, padding=1))
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, state, idx):
        h = self.shortcut(x)
        for layer in self.residual:
            x = causal(layer, x, state, idx) if isinstance(layer, CausalConv3d) else layer(x)
        return x + h


class AttentionBlock(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = self.norm(flat_time(x))
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v).squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
        return unflat_time(self.proj(x), t) + identity


class Upsample(nn.Upsample):

    def forward(self, x):
        return super().forward(x.float()).type_as(x)


class Resample(nn.Module):
    """Spatial 2x up / downsampling of the Wan VAE, with a causal temporal 2x up / downsampling in the "3d" modes."""

    def __init__(self, dim, mode):
        super().__init__()
        self.mode = mode
        if mode.startswith("up"):
            self.resample = nn.Sequential(Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), nn.Conv2d(dim, dim, 3, padding=1))
        else:
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
        if mode == "upsample3d":
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode == "downsample3d":
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))

    def forward(self, x, state, idx):
        b, c, t, h, w = x.shape
        if self.mode == "upsample3d":
            i = idx[0]
            if state[i] is None:
                state[i] = "first"
            else:
                first = isinstance(state[i], str)
                prev = x[:, :, -STATE_T:].clone()
                if prev.shape[2] < 2:
                    pad = torch.zeros_like(prev) if first else state[i][:, :, -1].unsqueeze(2).to(prev.device)
                    prev = torch.cat([pad, prev], dim=2)
                x = self.time_conv(x) if first else self.time_conv(x, state[i])
                state[i] = prev
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
            idx[0] += 1
        t = x.shape[2]
        x = unflat_time(self.resample(flat_time(x)), t)
        if self.mode == "downsample3d":
            i = idx[0]
            if state[i] is None:
                state[i] = x.clone()
            else:
                prev = x[:, :, -1:].clone()
                x = self.time_conv(torch.cat([state[i][:, :, -1:], x], 2))
                state[i] = prev
            idx[0] += 1
        return x
